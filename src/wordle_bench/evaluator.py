"""Only the evaluator receives the target. Immutable states allow cheap forks."""
from .belief import State
from .feedback import score


class Game:
    def __init__(self, opener, answer, answers, legal):
        if answer not in answers or opener not in legal:
            raise ValueError("Invalid manifest pair")
        self._answer = answer
        self._legal = legal
        self.start = self.play(State(answers), opener)

    def play(self, state, guess):
        if state.done:
            raise ValueError("Game already over")
        valid = guess in self._legal and all(g != guess for g, _ in state.history)
        code = score(guess, self._answer) if valid else None
        result = state.observe(guess, code)
        if self._answer not in result.candidates:
            raise RuntimeError(f"Lost target after {result.history}")
        return result

    def finish(self, state, policy):
        while not state.done:
            state = self.play(state, policy(state))
        return state
