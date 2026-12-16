import math

import pytest
import torch

from sluice.model.layers import Rope, embed, mlp, rms_norm, rotate_half


def gen(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


# embed


def test_embed_looks_up_rows():
    w = torch.randn(10, 4, generator=gen())
    tokens = torch.tensor([3, 0, 9, 3])
    out = embed(tokens, w)
    assert out.shape == (4, 4)
    assert torch.equal(out[0], w[3])
    assert torch.equal(out[0], out[3])
    assert torch.equal(out[2], w[9])


def test_embed_keeps_extra_dims():
    w = torch.randn(10, 4, generator=gen())
    assert embed(torch.zeros(2, 3, dtype=torch.long), w).shape == (2, 3, 4)


@pytest.mark.parametrize("bad", [[-1], [10], [0, 11]])
def test_embed_rejects_out_of_range(bad):
    with pytest.raises(IndexError):
        embed(torch.tensor(bad), torch.zeros(10, 4))


def test_embed_rejects_float_ids():
    with pytest.raises(TypeError):
        embed(torch.tensor([1.0]), torch.zeros(10, 4))


# rms_norm


def test_rms_norm_matches_formula():
    x = torch.randn(5, 8, generator=gen())
    w = torch.randn(8, generator=gen(1))
    eps = 1e-6
    expected = x / torch.sqrt((x**2).mean(-1, keepdim=True) + eps) * w
    torch.testing.assert_close(rms_norm(x, w, eps), expected)


def test_rms_norm_output_has_unit_rms():
    x = torch.randn(3, 16, generator=gen()) * 50
    out = rms_norm(x, torch.ones(16), 1e-6)
    torch.testing.assert_close(out.pow(2).mean(-1).sqrt(), torch.ones(3))


def test_rms_norm_ignores_input_scale():
    x = torch.randn(3, 16, generator=gen())
    w = torch.ones(16)
    torch.testing.assert_close(rms_norm(x, w, 1e-8), rms_norm(1000 * x, w, 1e-8))


def test_rms_norm_handles_half_precision_without_overflow():
    # 300^2 overflows float16, so a naive float16 norm returns zeros or NaN.
    x = torch.full((2, 8), 300.0, dtype=torch.float16)
    out = rms_norm(x, torch.ones(8, dtype=torch.float16), 1e-5)
    assert out.dtype == torch.float16
    torch.testing.assert_close(out, torch.ones(2, 8, dtype=torch.float16))


# mlp


def test_mlp_matches_formula():
    h, i = 6, 10
    x = torch.randn(4, h, generator=gen())
    wg, wu, wd = (torch.randn(*s, generator=gen(k)) for k, s in enumerate([(i, h), (i, h), (h, i)]))
    gate = x @ wg.T
    expected = (gate * torch.sigmoid(gate) * (x @ wu.T)) @ wd.T
    out = mlp(x, wg, wu, wd)
    assert out.shape == (4, h)
    torch.testing.assert_close(out, expected)


def test_mlp_with_zero_gate_is_zero():
    x = torch.randn(2, 4, generator=gen())
    out = mlp(x, torch.zeros(8, 4), torch.randn(8, 4, generator=gen(1)), torch.ones(4, 8))
    assert torch.all(out == 0)


# rope


def test_rotate_half():
    x = torch.tensor([1.0, 2.0, 3.0, 4.0])
    assert torch.equal(rotate_half(x), torch.tensor([-3.0, -4.0, 1.0, 2.0]))


def test_rope_position_zero_is_identity():
    rope = Rope(head_dim=8, max_positions=16)
    x = torch.randn(3, 2, 8, generator=gen())
    torch.testing.assert_close(rope.apply(x, torch.zeros(3, dtype=torch.long)), x)


def test_rope_matches_complex_rotation():
    # Pair i is (x[i], x[i + d/2]); rotating it is multiplying by e^(j*angle).
    d, theta = 8, 10000.0
    rope = Rope(head_dim=d, max_positions=32, theta=theta)
    x = torch.randn(4, 1, d, generator=gen())
    pos = torch.tensor([0, 1, 7, 31])
    out = rope.apply(x, pos)
    for t, p in enumerate(pos.tolist()):
        for i in range(d // 2):
            angle = p * theta ** (-2 * i / d)
            z = complex(x[t, 0, i], x[t, 0, i + d // 2]) * complex(math.cos(angle), math.sin(angle))
            assert out[t, 0, i].item() == pytest.approx(z.real, abs=1e-5)
            assert out[t, 0, i + d // 2].item() == pytest.approx(z.imag, abs=1e-5)


def test_rope_preserves_length():
    rope = Rope(head_dim=16, max_positions=100)
    x = torch.randn(10, 4, 16, generator=gen())
    out = rope.apply(x, torch.arange(10) * 9)
    torch.testing.assert_close(out.norm(dim=-1), x.norm(dim=-1))


def test_rope_scores_depend_only_on_distance():
    # The point of RoPE: q.k after rotation depends on how far apart the two
    # tokens are, not where they sit in the sequence.
    rope = Rope(head_dim=16, max_positions=64)
    q = torch.randn(1, 1, 16, generator=gen())
    k = torch.randn(1, 1, 16, generator=gen(1))

    def score(qpos: int, kpos: int) -> float:
        rq = rope.apply(q, torch.tensor([qpos]))
        rk = rope.apply(k, torch.tensor([kpos]))
        return (rq * rk).sum().item()

    assert score(10, 7) == pytest.approx(score(40, 37), abs=1e-4)
    assert score(5, 5) == pytest.approx(score(50, 50), abs=1e-4)
    assert score(10, 7) != pytest.approx(score(10, 2), abs=1e-4)


def test_rope_positions_can_be_out_of_order():
    rope = Rope(head_dim=8, max_positions=16)
    x = torch.randn(3, 2, 8, generator=gen())
    together = rope.apply(x, torch.tensor([5, 0, 12]))
    for t, p in enumerate([5, 0, 12]):
        alone = rope.apply(x[t : t + 1], torch.tensor([p]))
        torch.testing.assert_close(together[t : t + 1], alone)


def test_rope_keeps_dtype():
    rope = Rope(head_dim=8, max_positions=16)
    x = torch.randn(2, 1, 8, generator=gen()).half()
    assert rope.apply(x, torch.tensor([1, 2])).dtype == torch.float16


def test_rope_rejects_bad_input():
    rope = Rope(head_dim=8, max_positions=16)
    with pytest.raises(IndexError):
        rope.apply(torch.zeros(1, 1, 8), torch.tensor([16]))
    with pytest.raises(ValueError):
        rope.apply(torch.zeros(1, 1, 6), torch.tensor([0]))
    with pytest.raises(ValueError):
        rope.apply(torch.zeros(2, 1, 8), torch.tensor([0]))
    with pytest.raises(ValueError):
        Rope(head_dim=7, max_positions=16)
