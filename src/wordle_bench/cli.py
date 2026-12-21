import argparse
import json
import random
from collections import Counter
from itertools import islice
from pathlib import Path

from .corpus import config, corpus, digest, games, prepare
from .evaluator import Game
from .rollouts import VERSION, shard


def replay(episodes, seed, output):
    rng = random.Random(seed)
    counts = Counter()
    with (output / "trace.jsonl").open("w") as trace:
        for i, game in episodes:
            end = game.finish(game.start, lambda s: rng.choice(s.candidates))
            counts[len(end.history) if end.won else 7] += 1
            print(json.dumps(dict(game_id=i, history=end.history, won=end.won)), file=trace)
    total = counts.total()
    wins = total - counts[7]
    cost = sum(k*v for k, v in counts.items())
    return dict(games=total, policy="uniform-survivor", seed=seed,
                win_rate=wins/total, mean_cost=cost/total,
                mean_win=(cost - counts[7]*7)/wins if wins else None,
                distribution=[counts[i] for i in range(1, 8)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "replay", "generate"])
    command = parser.parse_args().command
    frozen = prepare(command == "prepare")
    if command == "prepare":
        print(frozen)
        return
    cfg = config()
    answers, guesses = corpus()
    legal = frozenset(guesses)
    panel = "smoke" if command == "replay" else "train"
    episodes = enumerate(Game(o, a, answers, legal) for o, a in games(panel))
    output = Path("artifacts") / panel
    output.mkdir(parents=True, exist_ok=True)
    if command == "replay":
        result = replay(episodes, cfg["replay_policy"], output)
        files = [output / "trace.jsonl"]
    else:
        counts = Counter()
        files = []
        while batch := list(islice(episodes, cfg["shard_size"])):
            path = output / f"{VERSION}-{len(files):03}.npz"
            shard(path, batch, guesses, cfg, counts)
            files.append(path)
            print(path, counts, flush=True)
        result = dict(counts, policy=VERSION, games=cfg["panels"][panel][1],
                      seed=cfg["rollout_policy"], probe_rate=cfg["probe_rate"])
    result.update(index_sha256=frozen, panel=panel,
                  files={p.name: digest(p.read_bytes()) for p in files})
    report = json.dumps(result, indent=2)
    print(report)
    (output / "report.json").write_text(report + "\n")
