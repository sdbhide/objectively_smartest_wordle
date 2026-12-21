"""Deterministic corpus and evaluator-only game lists. Run from the repo root."""
import hashlib
import json
import random
import re
import tomllib
from pathlib import Path

DATA = Path("data")
MANIFESTS = DATA / "manifests"


def config():
    return tomllib.loads(Path("configs/bayes_v1.toml").read_text())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def corpus():
    sources = json.loads((DATA / "sources.json").read_text())
    lists = []
    for filename in ("wordle-answers-alphabetical.txt", "wordle-allowed-guesses.txt"):
        raw = (DATA / "raw" / filename).read_bytes()
        meta = sources[filename]
        words = raw.decode("ascii").splitlines()
        if (digest(raw) != meta["sha256"] or len(words) != meta["count"]
                or len(set(words)) != len(words)
                or any(not re.fullmatch("[a-z]{5}", word) for word in words)):
            raise ValueError(f"Invalid corpus file {filename}")
        lists.append(set(words))
    answers, extra = lists
    if len(answers) != 2315 or len(extra) != 10657 or answers & extra:
        raise ValueError("Unexpected sizes or overlapping raw lists")
    return tuple(sorted(answers)), tuple(sorted(answers | extra))


def split(words, seed):
    shuffled = list(words)
    random.Random(seed).shuffle(shuffled)
    a, b = len(words) * 8 // 10, len(words) * 9 // 10
    return dict(train=shuffled[:a], validation=shuffled[a:b], test=shuffled[b:])


def freeze(path, data, writing):
    if writing:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    elif path.read_bytes() != data:
        raise ValueError(f"Frozen artifact mismatch at {path}")
    return digest(data)


def prepare(writing=False):
    cfg = config()
    answers, guesses = corpus()
    pools = {}
    index = dict(rng="Python random.Random MT19937, shuffle and choice",
                 rounding="floor cumulative boundaries at 80% and 90%",
                 sources=digest((DATA / "sources.json").read_bytes()), panels={})
    for axis, words, name in (("answer", answers, "answers"), ("opener", guesses, "guesses")):
        seed = cfg[axis + "_split"]
        pools[axis] = split(words, seed)
        index[axis] = dict(seed=seed, hashes={})
        for part, items in pools[axis].items():
            path = MANIFESTS / f"{axis}_{part}.txt"
            index[axis]["hashes"][part] = freeze(path, lines(items), writing)
        pools[axis]["all"] = words
        index[axis]["hashes"]["all"] = freeze(DATA / f"corpus/{name}.txt", lines(words), writing)

    for panel, (seed, count, x, y) in cfg["panels"].items():
        rng = random.Random(seed)
        if panel in ("train", "smoke") and (x, y) != ("train", "train"):
            raise ValueError("Training and smoke games require training identities")
        pairs = [f"{rng.choice(pools['opener'][x])},{rng.choice(pools['answer'][y])}"
                 for _ in range(count)]
        sha = freeze(MANIFESTS / f"{panel}.csv", lines(["opener,answer", *pairs]), writing)
        index["panels"][panel] = dict(seed=seed, count=count, opener=x, answer=y, sha256=sha)
    return freeze(MANIFESTS / "index.json", lines([json.dumps(index, indent=2)]), writing)


def lines(items):
    return ("\n".join(items) + "\n").encode("ascii")


def games(panel):
    for pair in (MANIFESTS / f"{panel}.csv").read_text().splitlines()[1:]:
        yield pair.split(",")
