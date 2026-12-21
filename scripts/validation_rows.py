"""Generate the fixed random-v0 validation labels separately from training."""
from collections import Counter
from pathlib import Path

from wordle_bench.corpus import config, corpus, games, prepare
from wordle_bench.evaluator import Game
from wordle_bench.rollouts import shard

prepare()
answers, guesses = corpus()
legal = frozenset(guesses)
episodes = enumerate(Game(o, a, answers, legal) for o, a in games("validation"))
Path("artifacts").mkdir(exist_ok=True)
shard(Path("artifacts/validation.npz"), episodes, guesses, config(), Counter())
