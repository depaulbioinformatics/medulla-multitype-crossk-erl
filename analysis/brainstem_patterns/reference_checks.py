"""Independent calculations for checking ERL ranks and cross-K arithmetic."""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def reference_erl(curves: np.ndarray, alpha: float = 0.05) -> dict:
    """SciPy pointwise midranks + NumPy lexicographic row grouping.

    Curves are rows, with the observation in row zero. Return the midpoint
    ERL ordering score and the conservative upper tie probability separately.
    Central bounds use all retained curves, including an accepted observation.
    The cutoff mirrors GET's descending order statistic, not a quantile API.
    This is a Python comparator; R GET is checked separately.
    """
    curves = np.asarray(curves, dtype=float)
    if curves.ndim != 2 or len(curves) < 2 or not np.isfinite(curves).all():
        raise ValueError("Need at least two finite curves in a 2D matrix")
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie in (0, 1)")
    n = len(curves)
    ranks = rankdata(curves, method="average", axis=0)
    vectors = np.sort(np.minimum(ranks, n + 1 - ranks), axis=1)
    _, group, counts = np.unique(vectors, axis=0, return_inverse=True, return_counts=True)
    right = np.cumsum(counts)
    left = right - counts
    scores = ((left + 1 + right) / (2 * n))[group]
    lower = (left / n)[group]
    upper = (right / n)[group]
    # R uses a one-based index floor((1-alpha)*N) in descending order.
    position = int(np.floor((1 - alpha) * n))
    if position < 1:
        raise ValueError("Too few curves at this alpha")
    critical = np.sort(scores)[::-1][position - 1]
    retained = scores >= critical
    return dict(scores=scores, lower=lower, upper=upper, vectors=vectors,
                critical=critical, retained=retained,
                lo=curves[retained].min(axis=0), hi=curves[retained].max(axis=0))


def explicit_cross_k(a, b, radii, volume, weights):
    """Literal triple sum, without cdist or the production counting code."""
    answer = []
    for k, radius in enumerate(radii):
        value = 0.0
        for i, point_a in enumerate(a):
            for point_b in b:
                distance = sum(float(x - y) ** 2 for x, y in zip(point_a, point_b)) ** 0.5
                if distance <= radius:
                    value += 1.0 / weights[k, i]
        answer.append(volume * value / (len(a) * len(b)))
    return np.asarray(answer)


def counterexample_curves():
    """Eight equally extreme curves among 100: midscore=.045, upper=.08.

    This is an exact conditional randomization example: uniformly label one
    of these 100 rows as observed. It is not an empirical tissue-null estimate.
    """
    values = np.r_[np.zeros(4), np.arange(1, 93), np.full(4, 93)]
    return values[:, None] * np.linspace(1, 2, 20)[None, :]
