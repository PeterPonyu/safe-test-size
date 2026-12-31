"""Small made-up data sets, for tests and rehearsals only. Never a source of results."""
import numpy as np

from .data import DataSet, Part


def load(name, rows=(600, 400, 4000), seed=0):
    """'toy' or 'toy-2': five numbers and one category code; the label follows a noisy logistic rule."""
    rng = np.random.default_rng(seed + sum(map(ord, name)))
    n = sum(rows)
    X = np.column_stack([rng.normal(size=(n, 5)), rng.integers(0, 6, n)])
    z = 1.2 * X[:, 0] - .8 * X[:, 1] * (X[:, 2] > 0) + .5 * (X[:, 5] == 2) - .4 + rng.normal(size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(np.int8)
    cut = np.cumsum([0, *rows])
    return DataSet(name, tuple('abcdef'), (5,), *(Part(X[a:b], y[a:b], np.arange(a, b) // 20) for a, b in zip(cut, cut[1:])))
