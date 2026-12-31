"""How large must a test set be before a significant paired t-test names the better model?
x: loss of one model minus loss of the other on calibration examples, bounded."""
import numpy as np
from scipy import optimize, special, stats


def log_rate(x, r):
    """Logarithm of the rate in Eq. (2) for observed differences d = r / sqrt(1 - r^2)."""
    def chernoff(log_b):                                    # the infimum over s
        b = np.exp(log_b)
        y = b * x - r * (x * x + b * b) / 2
        if y.max() <= 0:
            return -np.inf
        f = lambda s: special.logsumexp(s * y) - np.log(len(y))
        return min(optimize.minimize_scalar(f, bounds=(0, 700 / y.max()), method='bounded').fun, 0.)
    grid = np.log(np.sqrt(np.mean(x * x))) + np.linspace(np.log(.01), np.log(4), 24)
    k = int(np.argmax([chernoff(g) for g in grid]))         # the supremum over b
    low, high = grid[max(k - 1, 0)], grid[min(k + 1, 23)]
    best = optimize.minimize_scalar(lambda g: -chernoff(g), bounds=(low, high), method='bounded')
    return max(-best.fun, chernoff(grid[k]))


def safe_size(x, p=.005):
    """The safe size n* of Eq. (3); 0 if the better model is favoured at every size."""
    x = x if x.mean() > 0 else -x
    lead = x.mean() / np.sqrt(np.mean(x * x))
    wrong = lambda r: log_rate(-x, r) > log_rate(x, r)
    r = next((r for r in np.arange(.04, .96, .02) if r > lead and wrong(r)), None)
    if r is None:
        return 0.
    low, high = max(r - .02, lead), r
    for _ in range(8):
        middle = (low + high) / 2
        low, high = (low, middle) if wrong(middle) else (middle, high)
    d = high / np.sqrt(1 - high ** 2)                       # the reversal value
    return optimize.brentq(lambda n: n - 1 - (stats.t.ppf(1 - p / 2, n - 1) / d) ** 2, 2.5, 1e7)


def borrowed_cutoffs(x, n, p=.05, draws=100_000, seed=0):
    """Cut-offs for t on n test examples, from the same two models' losses on calibration examples."""
    rng, x = np.random.default_rng(seed), x - x.mean()
    t = []
    for _ in range(max(1, draws // 10_000)):
        s = rng.choice(x, (10_000, n))
        t.append(s.mean(1) * np.sqrt(n - 1) / np.maximum(s.std(1), 1e-9))
    return np.quantile(np.concatenate(t), [p / 2, 1 - p / 2])
