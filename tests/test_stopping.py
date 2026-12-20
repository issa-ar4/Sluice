"""Repetition penalty, stop tokens, stop strings, max tokens and the naive server."""

import json

import pytest
import torch
from conftest import TINY_CONFIG
from test_generate import PROMPT, models, reference_greedy
from tokenizers import Tokenizer as HFTokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers.generation.logits_process import RepetitionPenaltyLogitsProcessor

from sluice.baselines import NaiveServer, Request
from sluice.baselines.naive import throughput
from sluice.generate import complete, generate, greedy_generate
from sluice.sampling import SamplingParams, StopChecker, apply_repetition_penalty
from sluice.tokenizer import Tokenizer


@pytest.fixture(scope="module")
def model():
    ours, _ = models(TINY_CONFIG, seed=2, scale=3.0)
    return ours


@pytest.fixture(scope="module")
def pair():
    return models(TINY_CONFIG, seed=4)


# --- Repetition penalty ---


@pytest.mark.parametrize("penalty", [0.5, 1.0, 1.3, 2.0])
def test_repetition_penalty_matches_transformers(penalty):
    g = torch.Generator().manual_seed(1)
    for _ in range(10):
        logits = torch.randn(64, generator=g)
        previous = torch.randint(0, 64, (20,), generator=g)
        want = RepetitionPenaltyLogitsProcessor(penalty)(previous[None], logits[None].clone())[0]
        torch.testing.assert_close(apply_repetition_penalty(logits, previous, penalty), want)


def test_repetition_penalty_by_hand():
    logits = torch.tensor([2.0, -2.0, 1.0, 0.0])
    out = apply_repetition_penalty(logits, torch.tensor([0, 1, 1, 3]), 2.0)
    assert out.tolist() == [1.0, -4.0, 1.0, 0.0]  # each repeat counts once
    assert logits.tolist() == [2.0, -2.0, 1.0, 0.0]  # input untouched


def test_repetition_penalty_rejects_bad_ids():
    with pytest.raises(ValueError):
        apply_repetition_penalty(torch.zeros(4), torch.tensor([4]), 1.5)


@pytest.mark.parametrize("penalty", [1.2, 1.8])
def test_greedy_with_penalty_matches_reference(pair, penalty):
    ours, ref = pair
    ids = torch.tensor([PROMPT])
    with torch.no_grad():
        want = ref.generate(
            ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=30,
            do_sample=False,
            repetition_penalty=penalty,
            eos_token_id=None,
            pad_token_id=0,
        )[0, len(PROMPT) :].tolist()
    params = SamplingParams(temperature=0, repetition_penalty=penalty)
    assert generate(ours, PROMPT, 30, params) == want
    # And the penalty really changed something.
    assert want != reference_greedy(ref, PROMPT, 30, eos=None)


def test_penalty_reduces_repeats(model):
    plain = greedy_generate(model, PROMPT, 60)
    penalized = generate(model, PROMPT, 60, SamplingParams(temperature=0, repetition_penalty=3.0))
    assert len(set(penalized)) > len(set(plain))


# --- Stop tokens and max tokens ---


def test_stop_token_ids(model):
    free = greedy_generate(model, PROMPT, 40)
    stop = free[7]
    done = complete(
        model, PROMPT, SamplingParams(temperature=0, max_tokens=40, stop_token_ids=[stop])
    )
    assert done.tokens == free[: free.index(stop) + 1]
    assert (done.finish_reason, done.stopped_by) == ("stop", stop)


def test_eos_is_reported(model):
    free = greedy_generate(model, PROMPT, 40)
    eos = free[3]
    done = complete(model, PROMPT, SamplingParams(temperature=0, max_tokens=40), eos_token_id=eos)
    assert done.tokens[-1] == eos and done.finish_reason == "stop" and done.stopped_by == eos


@pytest.mark.parametrize("n", [0, 1, 5])
def test_max_tokens(model, n):
    done = complete(model, PROMPT, SamplingParams(temperature=0, max_tokens=n))
    assert len(done.tokens) == n
    assert done.finish_reason == "length" and done.stopped_by is None


def test_bad_stop_settings():
    with pytest.raises(ValueError):
        SamplingParams(stop=[""])
    with pytest.raises(ValueError):
        SamplingParams(stop_token_ids=[-1])
    with pytest.raises(ValueError):
        SamplingParams(repetition_penalty=0)
    with pytest.raises(ValueError):
        SamplingParams(max_tokens=-1)
    assert SamplingParams(stop=["a"]).stop == ("a",)  # lists become tuples


# --- Stop strings ---


def letters(ids: list[int]) -> str:
    """A toy decoder: token i is the i-th letter, wrapping around."""
    return "".join(chr(ord("a") + i % 26) for i in ids)


def test_stop_checker_finds_strings_across_tokens():
    checker = StopChecker(["cd", "xyz"], letters)
    assert checker.check([0]) is None and checker.text == "a"
    assert checker.check([0, 1]) is None
    assert checker.check([0, 1, 2]) is None
    assert checker.check([0, 1, 2, 3]) == "cd"
    assert checker.text == "ab"  # cut before the stop string


def test_stop_checker_picks_the_earliest_match():
    checker = StopChecker(["de", "bc"], letters)
    assert checker.check([0, 1, 2, 3, 4]) == "bc"
    assert checker.text == "a"


def test_stop_checker_without_strings_only_decodes():
    checker = StopChecker([], letters)
    assert checker.check([7, 8]) is None and checker.text == "hi"


def test_stop_string_ends_generation(model):
    free = greedy_generate(model, PROMPT, 40)
    text = letters(free)
    stop = text[10:12]
    done = complete(
        model, PROMPT, SamplingParams(temperature=0, max_tokens=40, stop=[stop]), decode=letters
    )
    cut = text.index(stop)
    assert done.text == text[:cut]
    assert done.tokens == free[: cut + len(stop)]
    assert (done.finish_reason, done.stopped_by) == ("stop", stop)


def test_stop_strings_need_a_decoder(model):
    with pytest.raises(ValueError, match="decoder"):
        complete(model, PROMPT, SamplingParams(stop=["x"]))
    with pytest.raises(ValueError, match="decoder"):
        generate(model, PROMPT, 5, SamplingParams(stop=["x"]))


def test_text_is_filled_in_without_stop_strings(model):
    done = complete(model, PROMPT, SamplingParams(temperature=0, max_tokens=6), decode=letters)
    assert done.text == letters(done.tokens)


# --- Tokenizer ---


@pytest.fixture
def tokenizer_dir(tmp_path):
    vocab = {"<s>": 0, "</s>": 1, "<unk>": 2, "the": 3, "cat": 4, "sat": 5, "on": 6, "mat": 7}
    inner = HFTokenizer(WordLevel(vocab, unk_token="<unk>"))
    inner.pre_tokenizer = Whitespace()
    inner.add_special_tokens(["<s>", "</s>"])
    from tokenizers.processors import TemplateProcessing

    inner.post_processor = TemplateProcessing(single="<s> $A", special_tokens=[("<s>", 0)])
    inner.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "config.json").write_text(json.dumps(TINY_CONFIG))
    return tmp_path


def test_tokenizer_round_trip(tokenizer_dir):
    tok = Tokenizer.from_pretrained(tokenizer_dir)
    ids = tok.encode("the cat sat")
    assert ids == [0, 3, 4, 5]  # beginning-of-sequence token added
    assert tok.encode("the cat", add_special_tokens=False) == [3, 4]
    assert tok.decode(ids + [1]) == "the cat sat"  # special tokens left out
    assert tok.encode("the dog") == [0, 3, 2]
    assert tok.vocab_size == 8


def test_tokenizer_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        Tokenizer.from_pretrained(tmp_path)


# --- The naive one-request server ---


class FakeClock:
    """Moves one second for every reading, so timings are exact."""

    def __init__(self):
        self.now = 0.0
        self.slept = []

    def __call__(self):
        self.now += 1.0
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


def test_naive_server_runs_one_at_a_time(model):
    clock = FakeClock()
    server = NaiveServer(model, clock=clock, sleep=clock.sleep)
    reqs = [
        Request(PROMPT, SamplingParams(temperature=0, max_tokens=3)),
        Request(PROMPT[:4], SamplingParams(temperature=0, max_tokens=2)),
    ]
    stats = server.run(reqs)
    assert [s.completion.tokens for s in stats] == [
        greedy_generate(model, PROMPT, 3),
        greedy_generate(model, PROMPT[:4], 2),
    ]
    first, second = stats
    # The fake clock reads 1 at the start (t0) and adds 1 per reading. The
    # server reads it twice before starting the first request (queued 2),
    # then once per token.
    assert first.queued == 2.0
    assert first.token_times == [3.0, 4.0, 5.0]
    assert first.inter_token == [1.0, 1.0]
    # The second request arrived at 0 but waited for the whole first one.
    assert second.queued == 7.0
    assert second.token_times == [8.0, 9.0]
    assert throughput(stats) == pytest.approx(5 / 9)


def test_naive_server_waits_for_arrivals_and_keeps_order(model):
    clock = FakeClock()
    server = NaiveServer(model, clock=clock, sleep=clock.sleep)
    reqs = [
        Request(PROMPT, SamplingParams(temperature=0, max_tokens=1), arrival=100.0),
        Request(PROMPT, SamplingParams(temperature=0, max_tokens=1), arrival=0.0),
    ]
    stats = server.run(reqs)
    assert [s.arrival for s in stats] == [100.0, 0.0]  # results in the order given
    assert len(clock.slept) == 1 and clock.slept[0] > 90  # idle until the late one arrives
    assert stats[0].queued == 1.0


def test_naive_server_streams_text(model):
    server = NaiveServer(model, decode=letters)
    (stat,) = server.run([Request(PROMPT, SamplingParams(temperature=0, max_tokens=5))])
    assert stat.completion.text == letters(stat.completion.tokens)
    assert stat.time_to_first_token > 0 and len(stat.token_times) == 5
