"""When mistakes are rare: how many of them must a test set hold before most significant results are right?

The worse model wins a little wherever it is right and loses much where it is mistaken. Only one number about the two models matters then, the
`ratio` of what it loses on all its mistakes to what it wins on all other examples (above 1, because it is the worse one).

With m mistakes expected in a test set, their number K is Poisson and the t statistic becomes (K - m / ratio) / sqrt(K). It names the worse model below
the cut-off -c if K < a, the better one above c if K > b, with a, b = ((sqrt(c^2 + 4 m / ratio) -+ c) / 2)^2. A set without any mistake always names the worse one.
"""
import numpy as np
from scipy import stats

EXPECTED = np.exp(np.linspace(np.log(.3), np.log(4000), 12_000))


def chances(expected, ratio, alpha):
    """-> chance that a test set with so many mistakes expected names the worse model, and that it names the better one"""
    c = stats.norm.ppf(1 - alpha / 2)
    root = np.sqrt(c * c + 4 * np.asarray(expected) / ratio)
    below, above = ((root - c) / 2) ** 2, ((root + c) / 2) ** 2
    return stats.poisson.cdf(np.ceil(below) - 1, expected), stats.poisson.sf(np.floor(above), expected)


def mistakes(ratio, alpha):
    """Expected mistakes up to which most significant results name the worse model. nan if it does not win on the other examples or is not the worse one."""
    if not (np.isfinite(ratio) and ratio > 1.02):
        return np.nan
    wrong, right = chances(EXPECTED, ratio, alpha)
    last = np.flatnonzero(wrong > right)[-1]
    if last + 1 == len(EXPECTED):
        return np.inf
    low, high = EXPECTED[last], EXPECTED[last + 1]                    # the chances jump whenever one more mistake counts, so the end is found by halving
    for _ in range(40):
        middle = (low + high) / 2
        wrong, right = chances(middle, ratio, alpha)
        low, high = (middle, high) if wrong > right else (low, middle)
    return float(low)


def ratio(x, mistaken):
    """x: loss of the worse model minus loss of the better one; mistaken: where the worse model errs"""
    lost, won = float(x[mistaken].sum()), -float(x[~mistaken].sum())
    return lost / won if won > 0 else np.inf
