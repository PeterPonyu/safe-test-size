"""Draw many small test sets from a held-out pool and count what a paired t-test says about every pair of models.

One set of draws serves all pairs: a pair's t statistic follows from the models' sums and cross-products.
"""
import numpy as np
from numba import njit
from scipy import stats

SIZES = (5, 7, 10, 14, 20, 28, 40, 50, 80, 112, 160, 224, 320, 448, 640, 896, 1280)
ALPHAS = (.05, .005)
FLAT = 1e-18                                    # a variance of zero counts as this, so identical differences are significant, as in SciPy


def draws_for(n, most=1_000_000, work=25_000_000):
    """How many test sets to draw at size n: a million up to 50 examples, fewer for larger sets, never below 20,000."""
    return int(most if n <= 50 else min(most, max(20_000, work // n)))


def cutoffs(n, alphas=ALPHAS):
    return np.array([stats.t.ppf(1 - a / 2, n - 1) for a in alphas])


@njit(cache=True, fastmath=True)
def _count(C, mu, n, B, crit, seed):
    N, K = C.shape
    np.random.seed(seed)
    W = np.zeros((len(crit), K, K), np.int64)
    S, G = np.empty(K), np.empty((K, K))
    for _ in range(B):
        S[:] = 0.
        G[:] = 0.
        for _ in range(n):
            i = np.random.randint(0, N)
            for k in range(K):
                c = C[i, k]
                S[k] += c
                for l in range(k + 1):
                    G[k, l] += c * C[i, l]
        for k in range(K):
            for l in range(k):
                m = (S[k] - S[l]) / n
                v = (G[k, k] + G[l, l] - 2 * G[k, l]) / n - m * m
                t = (m + mu[k] - mu[l]) / np.sqrt(max(v, 1e-18) / (n - 1))
                for q in range(len(crit)):
                    if t > crit[q]:
                        W[q, l, k] += 1          # l has the significantly smaller loss
                    elif t < -crit[q]:
                        W[q, k, l] += 1
    return W


def tournament(L, sizes=SIZES, alphas=ALPHAS, seed=0, draws=draws_for):
    """L: rows x models, losses. -> {n: (W, B)}, W[q, i, j] = how many of B test sets call i significantly better than j at alphas[q]."""
    L = np.ascontiguousarray(L, float)
    mu = L.mean(0)
    C = L - mu                                   # centred first: keeps the variances accurate
    return {n: (_count(C, mu, n, draws(n), cutoffs(n, alphas), seed + n), draws(n)) for n in sizes}


@njit(cache=True)
def _t_values(x, n, B, seed):
    np.random.seed(seed)
    out, N = np.empty(B), len(x)
    for b in range(B):
        s = q = 0.
        for _ in range(n):
            v = x[np.random.randint(0, N)]
            s += v
            q += v * v
        m = s / n
        out[b] = m / np.sqrt(max(q / n - m * m, 1e-18) / (n - 1))
    return out


def t_values(x, n, draws, seed=0):
    """t statistics of `draws` random test sets of size n."""
    return _t_values(np.ascontiguousarray(x, float), n, draws, seed)


@njit(cache=True)
def _fan(x, n, B, edges, seed):
    np.random.seed(seed)
    N, H = len(x), np.zeros((2, len(edges) + 1), np.int64)
    for _ in range(B):
        s = q = 0.
        for _ in range(n):
            v = x[np.random.randint(0, N)]
            s += v
            q += v * v
        m = s / n
        d = m / np.sqrt(max((q / n - m * m) * n / (n - 1), 1e-18))
        H[1 if d > 0 else 0, np.searchsorted(edges, abs(d))] += 1
    return H


def fan(x, sizes, edges, work=400_000_000, most=8_000_000, seed=0):
    """How large do observed differences get, in each direction? For every size: counts of |mean / standard deviation| per bin,
    row 0 naming the worse model, row 1 the better one (x > 0 where the truly worse model loses). -> counts [size, direction, bin], draws per size."""
    x, edges = np.ascontiguousarray(x, float), np.ascontiguousarray(edges, float)
    B = np.array([int(min(most, max(20_000, work // n))) for n in sizes])
    return np.array([_fan(x, int(n), int(b), edges, seed + int(n)) for n, b in zip(sizes, B)]), B
