import math
from collections import Counter

from .feedback import score

NAMES = ("left", "log_size", "fits", "candidate", "p", "entropy", "largest",
         "collision", "singleton", "occupied", "presence", "position")


def features(state, guess):
    words = state.candidates
    n = len(words)
    p = state.probability(guess)
    counts = Counter(score(guess, w) for w in words).values()
    masses = [k / n for k in counts]
    letters = sorted(set(guess))
    presence = sum(c in w for c in letters for w in words)
    position = sum(a == b for w in words for a, b in zip(w, guess))
    return (state.left, math.log1p(n), int(n <= state.left), int(p > 0), p,
            -sum(m * math.log2(m) for m in masses), max(masses),
            sum(m*m for m in masses), sum(k == 1 for k in counts) / n,
            len(masses) / n, presence / (n * len(letters)), position / (5*n))
