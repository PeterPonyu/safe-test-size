"""Other ways to decide which of two models is better on a small test set.

Every test is two-sided at the stated level and says 'better', 'worse' or nothing. x > 0 where the truly worse model loses.

t-test          paired t
Wilcoxon        signed ranks, exact null distribution
sign test       who wins more examples
sign flip       randomly flips the sign of each difference (2,000 flips)
Johnson, Hall   t corrected for the skewness seen in the test set itself
bootstrap t     resamples the test set (2,000 times) to get its own cut-offs
borrowed shape  cut-offs come from the loss differences on the calibration rows, shifted to mean zero: the rare heavy losses are borrowed from there
"""
import numpy as np
from numba import njit
from scipy import stats

from .resample import ALPHAS, cutoffs, t_values

FAST = ('t-test', 'Wilcoxon', 'sign test', 'Johnson', 'Hall', 'borrowed shape')
SLOW = ('sign flip', 'bootstrap t')
TESTS = FAST + SLOW


def rank_cutoffs(n, alphas=ALPHAS):
    """[m, q]: the largest signed-rank sum that is significant with m non-zero differences (-1: none is)."""
    out, f = np.full((n + 1, len(alphas)), -1.), np.ones(1)
    for m in range(1, n + 1):
        g = np.zeros(len(f) + m)
        g[:len(f)] += f / 2
        g[m:] += f / 2
        f = g
        F = np.cumsum(f)
        for q, a in enumerate(alphas):
            out[m, q] = np.searchsorted(F, a / 2, side='right') - 1
    return out


def sign_cutoffs(n, alphas=ALPHAS):
    out = np.full((n + 1, len(alphas)), -1.)
    for m in range(1, n + 1):
        F = stats.binom.cdf(np.arange(m + 1), m, .5)
        out[m] = [np.searchsorted(F, a / 2, side='right') - 1 for a in alphas]
    return out


def borrowed_cutoffs(reference, n, alphas=ALPHAS, draws=400_000, seed=0):
    """Lower and upper cut-offs of the t statistic when the differences have the reference's shape and mean zero."""
    t = t_values(reference - reference.mean(), n, draws, seed)
    return np.quantile(t, [a / 2 for a in alphas]), np.quantile(t, [1 - a / 2 for a in alphas])


@njit(cache=True)
def _fast(x, n, B, crit, ranks, signs, lo, hi, seed):
    np.random.seed(seed)
    N, A, root = len(x), len(crit), np.sqrt(n)
    W, s = np.zeros((6, A, 2), np.int64), np.empty(n)
    for _ in range(B):
        m = 0.
        for r in range(n):
            s[r] = x[np.random.randint(0, N)]
            m += s[r]
        m /= n
        v = c = 0.
        for r in range(n):
            d = s[r] - m
            v += d * d
            c += d * d * d
        spread, third = max(v / n, 1e-18), c / n
        v = spread * n / (n - 1)
        t = m / np.sqrt(v) * root
        skew = third / spread ** 1.5
        johnson = (m + third / (6 * v * n) + third / (3 * v * v) * m * m) / np.sqrt(v) * root
        hall = t + (skew * t * t / 3 + skew / 6) / root + skew * skew * t ** 3 / (27 * n)
        order = np.argsort(np.abs(s))
        up = down = 0.
        wins = losses = 0
        first = 0
        while first < n and s[order[first]] == 0:
            first += 1
        k = first
        while k < n:                                       # average ranks for ties
            e = k
            while e + 1 < n and abs(s[order[e + 1]]) == abs(s[order[k]]):
                e += 1
            rank = (k + e) / 2 - first + 1
            for z in range(k, e + 1):
                if s[order[z]] > 0:
                    up += rank
                    losses += 1
                else:
                    down += rank
                    wins += 1
            k = e + 1
        left = n - first
        for q in range(A):
            for j, u in ((0, t), (3, johnson), (4, hall)):
                if u < -crit[q]:
                    W[j, q, 0] += 1
                elif u > crit[q]:
                    W[j, q, 1] += 1
            if left > 0 and up <= ranks[left, q]:
                W[1, q, 0] += 1
            elif left > 0 and down <= ranks[left, q]:
                W[1, q, 1] += 1
            if left > 0 and losses <= signs[left, q]:
                W[2, q, 0] += 1
            elif left > 0 and wins <= signs[left, q]:
                W[2, q, 1] += 1
            if t < lo[q]:
                W[5, q, 0] += 1
            elif t > hi[q]:
                W[5, q, 1] += 1
    return W


@njit(cache=True)
def _slow(x, n, B, alphas, R, seed):
    """Sign flip and bootstrap t. Resampling for one test set stops as soon as no level can be reached any more."""
    np.random.seed(seed)
    N, A, root, top = len(x), len(alphas), np.sqrt(n), alphas.max()
    W, s = np.zeros((2, A, 2), np.int64), np.empty(n)
    for _ in range(B):
        m = q2 = 0.
        for r in range(n):
            s[r] = x[np.random.randint(0, N)]
            m += s[r]
            q2 += s[r] * s[r]
        m /= n
        t = m / np.sqrt(max((q2 / n - m * m), 1e-18) / (n - 1))
        side = 1 if m > 0 else 0
        hit, total = 0, 0
        while total < R and hit < top * (R + 1):
            u = 0.
            bits = 0
            for r in range(n):
                if r % 30 == 0:
                    bits = np.random.randint(0, 1 << 30)
                u += s[r] if bits & 1 else -s[r]
                bits >>= 1
            hit += abs(u) / n >= abs(m) - 1e-15
            total += 1
        if total == R:
            for q in range(A):
                W[0, q, side] += (1 + hit) / (R + 1) <= alphas[q]
        hit, total = 0, 0
        while total < R and hit < top / 2 * (R + 1):
            a = b = 0.
            for r in range(n):
                z = s[np.random.randint(0, n)]
                a += z
                b += z * z
            a /= n
            z = (a - m) / np.sqrt(max((b / n - a * a), 1e-18) / (n - 1))
            hit += z >= t if side else z <= t
            total += 1
        if total == R:
            for q in range(A):
                W[1, q, side] += (1 + hit) / (R + 1) <= alphas[q] / 2
    return W


def judge(x, n, reference, alphas=ALPHAS, draws=200_000, slow_draws=20_000, resamples=1999, seed=0):
    """-> {test: (counts [level, direction], test sets drawn)}; direction 0 names the worse model, 1 the better one."""
    x, levels = np.ascontiguousarray(x, float), np.array(alphas, float)
    lo, hi = borrowed_cutoffs(np.ascontiguousarray(reference, float), n, alphas, seed=seed + 1)
    F = _fast(x, n, draws, cutoffs(n, alphas), rank_cutoffs(n, alphas), sign_cutoffs(n, alphas), lo, hi, seed)
    out = {k: (F[i], draws) for i, k in enumerate(FAST)}
    if slow_draws:
        S = _slow(x, n, slow_draws, levels, resamples, seed + 2)
        out |= {k: (S[i], slow_draws) for i, k in enumerate(SLOW)}
    return out
