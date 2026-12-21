"""Independently check every stored branch against its assigned training game."""
import json
from pathlib import Path

import numpy as np

from wordle_bench.corpus import corpus, digest, games, prepare
from wordle_bench.feedback import WIN, score
from wordle_bench.rollouts import mask


def main():
    if not __debug__:
        raise RuntimeError("Run the audit with Python assertions enabled")
    root = Path("artifacts/train")
    report = json.loads((root / "report.json").read_text())
    assert prepare() == report["index_sha256"]
    pairs = list(games("train"))
    legal = set(corpus()[1])
    total = 0
    groups = {}
    for name, checksum in report["files"].items():
        path = root / name
        assert digest(path.read_bytes()) == checksum
        with np.load(path) as data:
            assert data["policy"] == report["policy"]
            rows = data["rows"]
        for row in rows:
            i, turn = int(row["game_id"]), int(row["turn"])
            opener, answer = pairs[i]
            words = tuple(w.decode() for w in row["words"] if w)
            assert words[0] == opener and turn <= len(words) <= 6
            assert len(set(words)) == len(words) and set(words) <= legal
            codes = [score(word, answer) for word in words]
            assert WIN not in codes[:-1]
            assert list(row["feedback"]) == codes + [-1] * (6 - len(words))
            won = codes[-1] == WIN
            assert won or len(words) == 6
            assert row["outcome"] == (len(words) - turn if won else 5)
            assert tuple(row["mask"]) == mask(7 - turn)
            key = (i, turn)
            history, actions = groups.setdefault(key, (words[:turn-1], set()))
            assert history == words[:turn-1]
            actions.add(words[turn-1])
            total += 1
    assert total == report["rows"] == 8 * len(groups)
    assert all(len(a) == 8 for _, a in groups.values())
    assert {i for i, _ in groups} == {i for i, (o, a) in enumerate(pairs) if o != a}
    print(f"Verified {total} branches from {len(groups)} positions.")


if __name__ == "__main__":
    main()
