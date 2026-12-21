"""Compute the existing 12 public features for many guesses during validation."""
import math

import numpy as np

from .feedback import WEIGHTS


def letters(words):
    return np.frombuffer("".join(words).encode("ascii"), dtype=np.uint8).reshape(-1, 5) - 97


def feedback_matrix(guesses, answers, counts):
    """One row per guess. Reserve greens, then consume yellows from the left."""
    green = [guesses[:, i, None] == answers[:, i] for i in range(5)]
    code = np.zeros(green[0].shape, dtype=np.uint8)
    for i, weight in enumerate(WEIGHTS):
        remaining = counts[guesses[:, i]]
        for j in range(5):
            if i == j:
                continue
            same = (guesses[:, i] == guesses[:, j])[:, None]
            # Every earlier copy has claimed a letter if available. Later
            # copies take priority over this one only when green.
            remaining -= same if j < i else same & green[j]
        yellow = ~green[i] & (remaining > 0)
        code += (2 * green[i].astype(np.uint8) + yellow) * weight
    return code


def batch_features(state, words):
    answers = letters(state.candidates)
    guesses = letters(words)
    n = len(answers)
    alphabet = np.arange(26, dtype=np.uint8)[:, None, None]
    matches = alphabet == answers
    counts = matches.sum(axis=2, dtype=np.int8)
    presence = (counts > 0).mean(axis=1)
    positional = matches.mean(axis=1)
    distinct = (alphabet == guesses).any(axis=2)
    result = np.empty((len(words), 12), dtype=np.float32)
    result[:, :3] = state.left, math.log1p(n), n <= state.left
    result[:, 10] = (presence[:, None] * distinct).sum(0) / distinct.sum(0)
    result[:, 11] = positional[guesses, np.arange(5)].mean(1)

    for start in range(0, len(words), 256):
        block = guesses[start:start+256]
        codes = feedback_matrix(block, answers, counts)
        offsets = 243 * np.arange(len(block))[:, None]
        buckets = np.bincount((codes + offsets).ravel(),
                              minlength=243*len(block)).reshape(-1, 243)
        mass = buckets / n
        part = result[start:start+len(block)]
        part[:, 3] = buckets[:, 242]
        part[:, 4] = mass[:, 242]
        part[:, 5] = -(mass * np.log2(np.maximum(mass, 1/n))).sum(1)
        part[:, 6] = mass.max(1)
        part[:, 7] = (mass**2).sum(1)
        part[:, 8] = (buckets == 1).sum(1) / n
        part[:, 9] = (buckets > 0).sum(1) / n
    return result
