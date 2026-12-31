"""The size law: at which test-set size does a significant result stop naming the worse model?

x is the loss difference on one example, positive where the truly worse model loses, so its mean is positive.
A t-test on n examples only reports observed differences (mean / standard deviation) above c / sqrt(n - 1).
Above a certain difference d*, the wrong direction is the likelier one (self-normalised large deviations, Shao 1997).
So most significant results are wrong until n = 1 + (c / d*)^2.
"""
import math

import numpy as np
from numba import njit
from scipy import stats
from scipy.stats import binom

GRID = np.r_[np.arange(.04, .3, .02), np.arange(.3, .96, .05)]


def compress(x, bins=700, ends=150):
    """Weighted support: the extreme values one by one, the bulk as equal-count bin means."""
    x = np.sort(np.asarray(x, float))
    N = len(x)
    if N <= bins + 2 * ends:
        return x, np.full(N, 1 / N)
    bulk = np.array_split(x[ends:N - ends], bins)
    one = np.ones(ends)
    return np.r_[x[:ends], [b.mean() for b in bulk], x[N - ends:]], np.r_[one, [len(b) for b in bulk], one] / N


@njit(cache=True, fastmath=True)
def _lowest(v, w, r, b, t):
    """inf over t >= 0 of log E exp(t (b X - r (X^2 + b^2) / 2)), by Newton steps kept inside a bracket. Starts at t; -> value, best t."""
    m, top = 0., -1e300
    for i in range(len(v)):
        y = b * v[i] - r * (v[i] * v[i] + b * b) / 2
        m += w[i] * y
        top = max(top, y)
    if m >= 0:
        return 0., 0.
    if top <= 0:
        return -1e300, t
    lo, hi, val = 0., 700. / top, 0.
    if not lo < t < hi:
        t = min(1., hi / 2)
    for _ in range(80):
        s = d = h = 0.
        for i in range(len(v)):
            y = b * v[i] - r * (v[i] * v[i] + b * b) / 2
            e = w[i] * np.exp(t * (y - top))
            s += e
            d += e * y
            h += e * y * y
        val = np.log(s) + t * top
        slope = d / s
        if slope > 0:
            hi = t
        else:
            lo = t
        new = t - slope / max(h / s - slope * slope, 1e-300)
        if not lo < new < hi:
            new = (lo + hi) / 2
        done = abs(new - t) < 1e-5 * t
        t = new
        if done:
            break
    return min(val, 0.), t


@njit(cache=True)
def _rate(v, w, r):
    """log of the limit of P(mean / root mean square >= r)^(1/n): the largest value of _lowest over b >= 0 (coarse grid, then golden section)."""
    rms = np.sqrt((w * v * v).sum())
    grid = np.log(rms) + np.linspace(np.log(1e-2), np.log(4.), 16)
    f, t = np.empty(len(grid)), 1.
    for k in range(len(grid)):
        f[k], t = _lowest(v, w, r, np.exp(grid[k]), t)
        if f[k] >= 0:
            return 0.
    k = int(np.argmax(f))
    lo, hi, gold = grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)], (np.sqrt(5.) - 1) / 2
    c, d = hi - gold * (hi - lo), lo + gold * (hi - lo)
    fc, t = _lowest(v, w, r, np.exp(c), t)
    fd, t = _lowest(v, w, r, np.exp(d), t)
    best = max(f[k], fc, fd)
    for _ in range(14):
        if fc > fd:
            hi, d, fd = d, c, fc
            c = hi - gold * (hi - lo)
            fc, t = _lowest(v, w, r, np.exp(c), t)
        else:
            lo, c, fc = c, d, fd
            d = lo + gold * (hi - lo)
            fd, t = _lowest(v, w, r, np.exp(d), t)
        best = max(best, fc, fd)
    return min(best, 0.)


def rates(x, d):
    """Per-example log chances of seeing a difference of at least d in the right and in the wrong direction."""
    v, w = compress(x)
    r = d / math.sqrt(1 + d * d)
    return _rate(v, w, r), _rate(-v[::-1], w[::-1], r)


def reversal(x, grid=GRID):
    """d*: the smallest observed difference above which the wrong direction is the likelier one. nan if there is none."""
    v, w = compress(x)
    m, back = -v[::-1], w[::-1]

    def wrong_ahead(r):
        return _rate(m, back, r) > _rate(v, w, r)
    mean = float(np.mean(x) / math.sqrt(np.mean(np.square(x))))            # observed differences below the true one never favour the wrong side
    before = None
    for r in grid:
        if r <= mean:
            before = r
            continue
        if wrong_ahead(r):
            if before is not None:
                a, b = before, r
                for _ in range(8):
                    mid = (a + b) / 2
                    a, b = (a, mid) if wrong_ahead(mid) else (mid, b)
                r = (a + b) / 2
            return float(r / math.sqrt(1 - r * r))
        before = r
    return math.nan


def size(d, alpha):
    """Test-set size at which the reversal stops: n = 1 + (c / d)^2, with c the t cut-off at n itself."""
    if not d > 0:
        return math.nan
    n = 50.
    for _ in range(400):
        c = stats.t.ppf(1 - alpha / 2, max(n - 1, 1.5))
        n = .5 * n + .5 * max(1 + (c / d) ** 2, 2.5)
    return float(n)


def size_simple(skew, delta, alpha):
    """The closed form for a small mean difference: n = c^2 * skewness / (3 * standardised mean)."""
    if skew <= 0:
        return math.nan
    n = 100.
    for _ in range(200):
        c = stats.t.ppf(1 - alpha / 2, max(n - 1, 2))
        n = .5 * n + .5 * c * c * skew / (3 * delta)
    return float(n)


def two_valued(win, loss, p, n, alpha):
    """Exact chances for a loss difference with two values: +loss with probability p, -win otherwise. -> P(significant and wrong), P(significant and right).
    A sample without any variation counts as significant."""
    k = np.arange(n + 1)
    f = binom.pmf(k, n, p)
    m = (k * loss - (n - k) * win) / n
    s = np.sqrt(k * (n - k) / (n * (n - 1.))) * (win + loss)
    with np.errstate(divide='ignore', invalid='ignore'):
        t = np.where(s > 0, math.sqrt(n) * m / s, np.sign(m) * np.inf)
    c = stats.t.ppf(1 - alpha / 2, n - 1)
    return float(f[t < -c].sum()), float(f[t > c].sum())
