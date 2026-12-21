import random
from collections import Counter

import numpy as np
import pytest

from wordle_bench.belief import State
from wordle_bench.cli import replay
from wordle_bench.corpus import MANIFESTS, config, corpus, games, prepare
from wordle_bench.evaluator import Game
from wordle_bench.features import features
from wordle_bench.feedback import WEIGHTS, decode, score
from wordle_bench.rollouts import actions, branch, mask, shard

ANSWERS, GUESSES = corpus()
LEGAL = frozenset(GUESSES)


def test_frozen_manifests():
    assert prepare() == prepare()
    for axis, words in [("opener", GUESSES), ("answer", ANSWERS)]:
        parts = [(MANIFESTS / f"{axis}_{part}.txt").read_text().splitlines()
                 for part in ("train", "validation", "test")]
        assert sorted(sum(parts, [])) == list(words)
        column = int(axis == "answer")
        assert {pair[column] for pair in games("train")} <= set(parts[0])
    assert len(list(games("headline"))) == 100000


def test_feedback():
    assert decode(score("alley", "apple")) == (2, 1, 0, 1, 0)
    assert decode(score("sassy", "glass")) == (1, 1, 0, 2, 0)
    assert decode(score("eerie", "serve")) == (0, 2, 2, 0, 2)
    for code in range(243):
        assert sum(x*y for x, y in zip(decode(code), WEIGHTS)) == code


def test_budget():
    assert Game("apple", "apple", ANSWERS, LEGAL).start.won
    game = Game("alley", "apple", ANSWERS, LEGAL)
    s = game.start
    for word in ["alley", "?", "zzzzz", ""]:
        s = game.play(s, word)
        assert s.candidates == game.start.candidates and s.history[-1][1] is None
    assert s.left == 1
    assert game.play(s, "apple").won
    loss = game.play(s, "alley")
    assert loss.done and not loss.won
    with pytest.raises(ValueError):
        game.play(loss, "apple")


def test_belief():
    rng = random.Random(42)
    for _ in range(20):
        answer = rng.choice(ANSWERS)
        game = Game(rng.choice(GUESSES), answer, ANSWERS, LEGAL)
        s = game.start
        while not s.done:
            assert answer in s.candidates
            assert sum(s.probability(w) for w in s.candidates) == pytest.approx(1)
            updated = game.play(s, rng.choice(s.candidates))
            assert set(updated.candidates) <= set(s.candidates)
            s = updated
    with pytest.raises(ValueError, match="Impossible history"):
        State(("apple",)).observe("alley", 242)


def test_public_actions_and_features():
    states = [Game("candy", w, ANSWERS, LEGAL).start for w in ("light", "might")]
    assert states[0] == states[1]
    a, b = [actions(s, GUESSES, random.Random(1)) for s in states]
    assert a == b and len(set(a)) == 8 and "candy" not in a
    assert features(states[0], a[0]) == features(states[1], b[0])
    s = State(("light", "might", "night", "right"))
    assert features(s, "lemon")[3:10] == (0, 0, 2, .25, .25, 1, 1)
    assert features(s, "light")[4] == .25


def test_forks():
    game = Game("candy", "light", ANSWERS, LEGAL)
    state = game.start
    assert branch(game, state, "light", None)[0] == 0
    assert branch(game, state, "lemon", lambda s: "light")[0] == 1
    assert len(state.history) == 1
    assert mask(1) == (False, False, False, False, True)


def test_shard(tmp_path):
    game = Game("popsy", "stilt", ANSWERS, LEGAL)
    path = tmp_path / "pilot.npz"
    shard(path, [(0, game)], GUESSES, config(), Counter())
    rows = np.load(path)["rows"]
    assert rows["x"].shape == (16, 12)
    for row in rows:
        s = game.start
        turn = int(row["turn"])
        for i, word in enumerate(row["words"][1:], 1):
            if not word:
                break
            if i == turn - 1:
                np.testing.assert_allclose(row["x"], features(s, word.decode()))
            s = game.play(s, word.decode())
            assert s.history[-1][1] == row["feedback"][i]
        assert s.done
        assert row["outcome"] == (len(s.history) - turn if s.won else 5)
        assert tuple(row["mask"]) == mask(7 - turn)


def test_seeded_replay(tmp_path):
    def run():
        episodes = enumerate(Game(o, a, ANSWERS, LEGAL) for o, a in list(games("smoke"))[:20])
        metrics = replay(episodes, 245, tmp_path)
        return metrics, (tmp_path / "trace.jsonl").read_bytes()
    assert run() == run()
