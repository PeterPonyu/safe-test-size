"""The exact case: two test examples, loss differences that are exponential with a small positive mean. Closed forms, and draws for ten and twenty."""
import sys
from pathlib import Path

import numpy as np
from scipy import optimize, stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from look import COLUMN, INK, JADE, PLUM, RIGHT, RULE, WRONG, Page, key_row, log_ticks, soft_grid, tell  # noqa: E402
from smallsets import store  # noqa: E402

MEAN = .1                                       # the paper's example: exponential minus 0.9


def skewed(c, a=1 - MEAN):
    """Two examples, score beyond c >= 1: chance of naming the better and the worse model (the paper's proposition)."""
    b = np.exp(-2 * a)
    return b / c, 1 - (1 + 1 / c) * np.exp(-2 * a / (c + 1)) + b / c


def normal(n, issued, mean=MEAN):
    """Normal differences with the same mean: share of wrong names when a fraction `issued` of test sets is called significant (noncentral t)."""
    d = mean * np.sqrt(n)
    both = lambda c: stats.nct.sf(c, n - 1, d) + stats.nct.cdf(-c, n - 1, d)          # noqa: E731
    c = [optimize.brentq(lambda v: both(v) - q, 1e-6, 1e4) for q in issued]
    return np.array([stats.nct.cdf(-v, n - 1, d) / q for v, q in zip(c, issued)])


def saved():
    """Ten and twenty examples: examples, share significant (%), share of these that name the worse model (%), from `prepare.py skewed`."""
    return np.loadtxt(store.RESULTS / 'figures/skewed.csv', delimiter=',', skiprows=1)[:, :3]


def draw():
    P = Page(COLUMN + .06, 2.08)
    top = P.canvas(z=5)
    # every dot is a test set of two examples
    P.title('A', 'Two examples', .02, .13)
    key_row(top, .05, .31, [('worse', WRONG, 'dot'), ('better', RIGHT, 'dot'), ('neither', '#b4bac1', 'dot')], gap=.12)
    ax = P.axes(.34, .42, 1.29, 1.29)
    rng, cut, lim = np.random.default_rng(1), 3., (-1.05, 2.35)
    x, y = rng.exponential(size=(2, 2600)) - (1 - MEAN)
    t = (x + y) / np.maximum(abs(x - y), 1e-12)
    for m, c, z in ((abs(t) <= cut, '#c3c9cf', 1), (t < -cut, WRONG, 3), (t > cut, RIGHT, 3)):
        ax.scatter(x[m], y[m], s=2.2 if z == 1 else 4.5, c=c, lw=0, zorder=z)
    s = (cut + 1) / (cut - 1)                                                          # the wedge T = +-c in the plane: lines through zero with slopes s and 1/s
    for k in (s, 1 / s):
        ax.plot(lim, [k * v for v in lim], color=INK, lw=.6, zorder=2)
    ax.axhline(0, color=RULE, lw=.6, zorder=0)
    ax.axvline(0, color=RULE, lw=.6, zorder=0)
    ax.set(xlim=lim, ylim=lim, xticks=[-1, 0, 1, 2], yticks=[-1, 0, 1, 2], aspect='equal')
    ax.set_xlabel('First difference')
    ax.set_ylabel('Second difference', labelpad=1)
    # stricter
    P.title('B', 'Stricter cut-offs', 1.82, .13)
    key_row(top, 1.85, .31, [('skewed', PLUM, 'dot'), ('normal', JADE, 'dot')], gap=.12)
    key_row(top, 1.85, .47, [('2', INK, '-'), ('10', INK, (0, (4, 1.6))), ('20', INK, (0, (1.2, 1.2)))], gap=.12)
    ax = P.axes(2.15, .59, 1.1, 1.12)
    soft_grid(ax)
    c = np.geomspace(1, 400, 300)
    right, wrong = skewed(c)
    ax.plot(100 * (right + wrong), 100 * wrong / (right + wrong), color=PLUM, lw=1.5)
    q = np.geomspace(.5, .005, 30)
    for n, ls in ((2, '-'), (10, (0, (4, 1.6))), (20, (0, (1.2, 1.2)))):
        ax.plot(100 * q, 100 * normal(n, q), color=JADE, lw=1.4, ls=ls)
        if n > 2:
            r = saved()[saved()[:, 0] == n]
            ax.plot(r[:, 1], r[:, 2], color=PLUM, lw=1.4, ls=ls, marker='o', ms=2.8, clip_on=False)
    ax.set(xscale='log', xlim=(55, .9), ylim=(0, 100), yticks=[0, 25, 50, 75, 100])
    log_ticks(ax.xaxis, [50, 20, 10, 5, 2, 1])
    ax.set_xlabel('Called significant (%)')
    ax.set_ylabel('Worse named (%)', labelpad=1)
    P.save('exact')
    r1, w1 = skewed(1.)
    lim_share = lambda a=1 - MEAN: (2 * a - 1 + np.exp(-2 * a)) / (2 * a - 1 + 2 * np.exp(-2 * a))          # noqa: E731
    tell('exact', dots=2600, cut=cut, share_at_1=100 * w1 / (r1 + w1), issued_at_1=100 * (r1 + w1), share_limit=100 * lim_share(), mean=MEAN,
         normal_10=list(100 * normal(10, [.5, .02])), normal_20=list(100 * normal(20, [.5, .02])))


if __name__ == '__main__':
    draw()
