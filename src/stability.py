"""Utilities for planned threshold, seed, and subsample stability analyses."""
from itertools import combinations
import numpy as np


def mean_attribute_jaccard(context_a, context_b):
    """Average Jaccard similarity of corresponding binary attributes."""
    a, b = np.asarray(context_a, dtype=bool), np.asarray(context_b, dtype=bool)
    if a.shape != b.shape:
        raise ValueError("Contexts must have identical shapes and aligned attributes.")
    scores = []
    for j in range(a.shape[1]):
        union = np.logical_or(a[:, j], b[:, j]).sum()
        intersection = np.logical_and(a[:, j], b[:, j]).sum()
        scores.append(1.0 if union == 0 else intersection / union)
    return float(np.mean(scores)) if scores else 1.0


def intent_jaccard_stability(intents_a, intents_b):
    """Greedy matched Jaccard between two collections of attribute intents."""
    left = [set(x) for x in intents_a]
    right = [set(x) for x in intents_b]
    candidates = sorted(
        ((len(a & b) / len(a | b) if (a | b) else 1.0, i, j)
         for i, a in enumerate(left) for j, b in enumerate(right)),
        reverse=True
    )
    used_left, used_right, scores = set(), set(), []
    for score, i, j in candidates:
        if i not in used_left and j not in used_right:
            used_left.add(i)
            used_right.add(j)
            scores.append(score)
    total = max(len(left), len(right), 1)
    return float(sum(scores) / total)


def bootstrap_context(context, seed=42, fraction=0.8):
    """Sample objects with replacement for a subsample-stability replicate."""
    context = np.asarray(context, dtype=bool)
    rng = np.random.default_rng(seed)
    size = max(1, int(round(len(context) * fraction)))
    indices = rng.integers(0, len(context), size=size)
    return context[indices], indices
