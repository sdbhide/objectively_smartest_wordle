"""NumPy-only inference. No optimizer, training shards or PyTorch required."""
import random
from functools import lru_cache

import numpy as np

from .features import NAMES
from .batch_features import batch_features
from .rollouts import probes

# Flat parameter layout: first layer weights, biases, second layer weights, biases.
SHAPES = ((16, 12), (16,), (5, 16), (5,))
SIZE = sum(int(np.prod(shape)) for shape in SHAPES)
FORMAT = "wordle-tanh-12-16-5-v1"


def unpack(theta):
    start = 0
    for shape in SHAPES:
        end = start + int(np.prod(shape))
        yield theta[..., start:end].reshape(*theta.shape[:-1], *shape)
        start = end


def noise(seed, draws):
    return np.random.default_rng(seed).standard_normal((draws, SIZE), dtype=np.float32)


class Scorer:
    """Predict win in 1..4 additional moves, then loss, conditional on a miss."""

    def __init__(self, bundle, draws=None):
        if str(bundle["format"]) != FORMAT or tuple(bundle["features"]) != NAMES:
            raise ValueError("Incompatible model or feature order")
        self.center, self.scale = bundle["center"], bundle["scale"]
        self.seed = int(bundle["seed"])
        draws = int(bundle["draws"]) if draws is None else draws
        weights = bundle["mean"][None, :]
        if draws:
            weights = weights + bundle["std"] * noise(self.seed, draws)
        self.layers = tuple(unpack(weights))

    @classmethod
    def load(cls, path, draws=None):
        with np.load(path, allow_pickle=False) as bundle:
            return cls(bundle, draws)

    def predict(self, x):
        """Accept unscaled [rows, 12] features. Draws stay fixed across chunks."""
        x = np.asarray(x, dtype=np.float32)
        w1, b1, w2, b2 = self.layers
        z = (x - self.center) / self.scale
        hidden = np.tanh(z @ w1.transpose(0, 2, 1) + b1[:, None])
        logits = hidden @ w2.transpose(0, 2, 1) + b2[:, None]
        impossible = x[:, :1] <= np.arange(1, 5)
        logits[:, :, :4] = np.where(impossible, -np.inf, logits[:, :, :4])
        exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
        return (exp / exp.sum(axis=-1, keepdims=True)).mean(axis=0)


def shortlist(guesses, seed, budget=64):
    """Cache public features across validation epochs, never targets or predictions."""
    @lru_cache(maxsize=8192)
    def inputs(state):
        rng = random.Random(f"{seed}/{state.history}")
        words = sorted((*state.candidates, *probes(state, guesses, rng, budget)))
        return words, batch_features(state, words)
    return inputs


def choose(state, inputs, predict, penalty=0.0):
    if len(state.candidates) == 1 or state.left == 1:
        return state.candidates[0]
    words, x = inputs(state)
    q = np.concatenate([predict(block) for block in np.array_split(x, (len(x) + 255) // 256)])
    turn = 7 - state.left
    costs = np.array([turn + j for j in range(1, 5)] + [7 + penalty])
    p = x[:, 4].astype(float)
    expected = p * turn + (1 - p) * (q @ costs)
    return words[expected.argmin()]
