from dataclasses import dataclass

from .feedback import WIN, score


@dataclass(frozen=True)
class State:
    candidates: tuple[str, ...]
    history: tuple[tuple[str, int | None], ...] = ()

    @property
    def left(self):
        return 6 - len(self.history)

    @property
    def won(self):
        return bool(self.history) and self.history[-1][1] == WIN

    @property
    def done(self):
        return self.won or not self.left

    def probability(self, word):
        return int(word in self.candidates) / len(self.candidates)

    def observe(self, guess, code):
        history = self.history + ((guess, code),)
        words = self.candidates
        if code is not None:
            words = tuple(w for w in words if score(guess, w) == code)
        if not words:
            raise ValueError(f"Impossible history {history}")
        return State(words, history)
