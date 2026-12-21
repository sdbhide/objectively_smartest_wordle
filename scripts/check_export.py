"""Check PyTorch predictions from the selected epoch in a NumPy-only process."""
import json
import sys
from itertools import islice
from pathlib import Path

import numpy as np

from wordle_bench.corpus import corpus, digest, games
from wordle_bench.evaluator import Game
from wordle_bench.scorer import Scorer, choose, shortlist


def verify(folder):
    report = json.loads((folder / "report.json").read_text())
    path = folder / "model.npz"
    if digest(path.read_bytes()) != report["model_sha256"]:
        raise ValueError("Export hash mismatch")
    model = Scorer.load(path)
    with np.load(folder / "reference.npz") as ref:
        x, expected = ref["x"], ref["q"]
    q = np.concatenate([model.predict(x[i:i+256]) for i in range(0, len(x), 256)])
    np.testing.assert_allclose(q, expected, atol=1e-5, rtol=1e-5, equal_nan=False)
    np.testing.assert_allclose(q.sum(1), 1, atol=1e-6)
    np.testing.assert_array_equal(q[:, :4][x[:, :1] <= np.arange(1, 5)], 0)
    error = float(abs(q - expected).max())
    print(f"{folder.name}: {len(x):,} predictions, maximum absolute error {error:.3g}")
    return error


if __name__ == "__main__":
    answers, guesses = corpus()
    legal = frozenset(guesses)
    for name in ("bayes", "point"):
        folder = Path(sys.argv[1]) / name
        verify(folder)
        report = json.loads((folder / "report.json").read_text())
        config = report["signature"]
        model = Scorer.load(folder / "model.npz")
        inputs = shortlist(guesses, config["seed"], config["probes"])
        wins = cost = 0
        count = config["games"]
        for opener, answer in islice(games("validation"), count):
            game = Game(opener, answer, answers, legal)
            end = game.finish(game.start, lambda state: choose(
                state, inputs, model.predict, config["penalty"]))
            wins += end.won
            cost += len(end.history) if end.won else 7
        best = report["best"]
        if (wins / count, cost / count) != (best["win_rate"], best["cost"]):
            raise ValueError("Validation replay differs from the selected epoch")
        print(f"{name} reproduced {wins}/{count} wins and mean cost {cost/count:.3f}")
