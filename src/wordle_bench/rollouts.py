"""Round zero. Outcome 0 is immediate, 1..4 are extra turns, 5 is loss."""
import random

import numpy as np

from .features import NAMES, features

VERSION = "random-v0"
LOSS = 5


def probes(state, guesses, rng, count):
    excluded = set(state.candidates).union(g for g, _ in state.history)
    available = len(guesses) - len(excluded)
    if available < 2 * count:
        pool = [w for w in guesses if w not in excluded]
        return rng.sample(pool, min(count, len(pool)))
    result = []
    while len(result) < count:
        word = rng.choice(guesses)
        if word not in excluded and word not in result:
            result.append(word)
    return result


def actions(state, guesses, rng):
    words = state.candidates
    other = probes(state, guesses, rng, max(4, 8 - len(words)))
    return rng.sample(words, min(len(words), 8 - len(other))) + other


def mask(left):
    return tuple(j < left for j in range(1, 5)) + (True,)


def branch(game, state, guess, policy):
    after = game.play(state, guess)
    end = game.finish(after, policy)
    label = after.left - end.left if end.won else LOSS
    if label and not mask(state.left)[label - 1]:
        raise RuntimeError(f"Outcome exceeds budget {end.history}")
    return label, end.history[len(state.history):]


def episode(game, guesses, seed, rate):
    def stream(role):
        return random.Random(f"{seed}/{role}")

    def policy(rng):
        def choose(state):
            if len(state.candidates) > 1 and state.left > 1 and rng.random() < rate:
                options = probes(state, guesses, rng, 1)
                if options:
                    return options[0]
            return rng.choice(state.candidates)
        return choose

    state = game.start
    visit = policy(stream("visit"))
    # Select the early and late turn before play to avoid conditioning on survival.
    turns = {2, stream("late").choice((3, 4, 5, 6))}
    while not state.done:
        turn = 7 - state.left
        if turn in turns:
            for guess in actions(state, guesses, stream(f"actions/{turn}")):
                x = features(state, guess)
                continuation = policy(stream(f"branch/{turn}/{guess}"))
                label, path = branch(game, state, guess, continuation)
                yield state, x, label, path
        state = game.play(state, visit(state))


def shard(path, games, guesses, cfg, counts):
    rows = []
    for game_id, game in games:
        seed = f"{cfg['rollout_policy']}/{game_id}"
        for state, x, label, path_taken in episode(game, guesses, seed, cfg["probe_rate"]):
            turn = 7 - state.left
            counts["rows"] += 1
            counts[f"turn_{turn}"] += 1
            counts["losses"] += label == LOSS
            counts["immediate"] += label == 0
            counts["probes"] += x[3] == 0
            history = state.history + path_taken
            words = [w for w, _ in history] + [""] * (6 - len(history))
            codes = [c for _, c in history] + [-1] * (6 - len(history))
            rows.append((game_id, turn, x, label, mask(state.left), words, codes))
    dtype = [("game_id", "<i4"), ("turn", "u1"), ("x", "<f4", (12,)),
             ("outcome", "u1"), ("mask", "?", (5,)), ("words", "S5", (6,)),
             ("feedback", "<i2", (6,))]
    np.savez_compressed(path, rows=np.array(rows, dtype=dtype), features=NAMES,
                        policy=VERSION, probe_rate=cfg["probe_rate"], seed=cfg["rollout_policy"])
