"""Stop strings: end generation once the text contains one of them.

The model produces tokens, but a stop string is text, and one stop string can
span several tokens or end in the middle of one. So after each token the
output so far is decoded and searched. Only the end of the text can hold a
new match, so the search starts just far enough back to catch a stop string
that the newest token completed.

As in the OpenAI API, the stop string and everything after it is cut from the
returned text. The token that completed it stays in the token list.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence


class StopChecker:
    """Watches one request's decoded output for its stop strings."""

    def __init__(self, stop: Sequence[str], decode: Callable[[list[int]], str]) -> None:
        if any(not s for s in stop):
            raise ValueError("stop strings must be non-empty")
        self.stop = tuple(stop)
        self.decode = decode
        self.longest = max((len(s) for s in self.stop), default=0)
        self.searched = 0  # text before this offset can't start a new match
        self.text = ""

    def check(self, tokens: list[int]) -> str | None:
        """Decode ``tokens`` and return the stop string they now contain, if any.

        On a match, ``self.text`` is cut just before it.
        """
        self.text = self.decode(tokens)
        if not self.stop:
            return None
        start = max(0, self.searched - self.longest + 1)
        best: tuple[int, str] | None = None
        for s in self.stop:
            at = self.text.find(s, start)
            if at >= 0 and (best is None or at < best[0]):
                best = (at, s)
        # Decoding more tokens can change the last few characters (a byte
        # sequence completing into one character), so keep a margin.
        self.searched = max(0, len(self.text) - 4)
        if best is None:
            return None
        self.text = self.text[: best[0]]
        return best[1]
