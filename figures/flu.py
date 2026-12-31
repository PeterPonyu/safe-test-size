"""Flu forecasts: what one region and one season say about two models, under the old score and under the new one.

A  one comparison in all 77 test sets that exist, week by week
B  all clear comparisons of both archives
C  if the season had been judged after k weeks, next to the same number of weeks drawn at random (exploratory)
D  four ways to decide

python figures/flu.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from look import GREY, INK, PAGE, PALE, RIGHT, RIGHT_TINT, SOFT, WRONG, WRONG_TINT, Page, key_row, tell  # noqa: E402
from scipy import stats  # noqa: E402

from smallsets import flu, more  # noqa: E402
from smallsets.__main__ import gather  # noqa: E402

PAIR = ('FluOutlook-MechAug', 'CU-EKF_SIRS', 1)                                              # worse, better, weeks ahead: one of the 23
WAYS = (('mean alone', 'Mean alone'), ('t-test', 't-test'), ('Diebold-Mariano', 'Diebold–Mariano'), ('borrowed from other seasons', 'Borrowed cut-offs'))


def seasons_of(worse, better, step):
    """-> differences (sets x weeks, positive where the worse model loses), season and region of every set, what the t-test says about it (-1, 0, 1)"""
    s = more.stored('flu-old')
    names, h = [str(n) for n in s['names']], [int(v) for v in s['horizons']].index(step)
    L = s['loss'][0, h].astype(float)
    x = L[:, :, names.index(worse)] - L[:, :, names.index(better)]
    n = np.isfinite(x).sum(1)
    t = np.nanmean(x, 1) / (np.nanstd(x, 1, ddof=1) / np.sqrt(n))
    return x, s['season'].astype(int), [str(p) for p in s['place']], np.where(np.abs(t) > stats.t.ppf(.975, n - 1), np.sign(t), 0).astype(int)


def early(name, weeks, alpha=.05):
    """Per cent of the clear comparisons that are upside down when only the first k weeks of every season and region count, each horizon with one vote. Same definition as for whole seasons."""
    c, s = gather(name, 'comparisons'), more.stored(name)
    c, L = c[c.score == 'official'], s['loss'][0].astype(float)
    names, steps = [str(n) for n in s['names']], [int(h) for h in s['horizons']]
    out = {}
    for k in weeks:
        bad = {h: [] for h in steps}
        for h, a, b in zip(c.horizon, c.worse, c.better):
            x = L[steps.index(h), :, :, names.index(a)] - L[steps.index(h), :, :, names.index(b)]
            here = np.isfinite(x)
            use = here & (np.cumsum(here, 1) <= k)
            x = np.where(use, x, np.nan)[use.sum(1) == k]
            t = x[:, :].copy()
            m, sd = np.nanmean(t, 1), np.maximum(np.nanstd(t, 1, ddof=1), 1e-9)
            z, q = m / sd * np.sqrt(k), stats.t.ppf(1 - alpha / 2, k - 1)
            wrong, right = int((z < -q).sum()), int((z > q).sum())
            bad[h].append(wrong > right and wrong >= flu.LEAST)
        out[k] = float(100 * np.mean([np.mean(v) for v in bad.values() if v]))
    return out


def at_random(name, alpha=.05):
    """The same share for weeks drawn at random from all seasons and regions: comparisons in which most significant results name the worse model."""
    c = gather(name, 'counts')
    c = c[(c.score == 'official') & (c.alpha == alpha)]
    bad = (c.wrong > c.right) & ((c.wrong + c.right) >= 5e-4 * c.draws)
    v = 100 * bad.groupby([c.data, c.n]).mean().groupby('n').mean()
    return {int(n): float(q) for n, q in v.items() if n <= 28}


def bend(v):
    return np.sign(v) * np.sqrt(np.abs(v))


def draw():
    P = Page(PAGE, 4.03)
    top = P.canvas(z=5)
    x, season, place, says = seasons_of(*PAIR)
    regions = sorted(set(place), key=lambda p: (0 if 'National' in p else int(p.split()[-1])))
    years = sorted(set(season))
    x0, y0, w, h, gap = .47, .4, .316, .468, .022
    P.title('A', 'One comparison, 77 test sets', 0, .13)
    key_row(top, .48, .3, [('worse model wins', WRONG, 'bar'), ('better model wins', RIGHT, 'bar'), ('undecided', '#c9ced4', 'bar')], gap=.12)
    P.text(x0 + 11 * w - .01, .13, 'one bar: one week', size=8, ha='right', color=SOFT)
    for r, y in enumerate(years):
        P.text(x0 - .05, y0 + (r + .5) * h, f'{y}/{y % 100 + 1}', size=8, ha='right', va='center')
        for c, p in enumerate(regions):
            k = next(i for i in range(len(season)) if season[i] == y and place[i] == p)
            ax = P.axes(x0 + c * w + gap / 2, y0 + r * h + gap / 2, w - gap, h - gap)
            v = x[k][np.isfinite(x[k])]
            ax.set_facecolor({-1: WRONG_TINT, 0: PALE, 1: RIGHT_TINT}[says[k]])
            ax.bar(np.arange(len(v)), -bend(v), width=1, color=np.where(v > 0, RIGHT, WRONG), lw=0)               # up: the worse model was ahead that week
            ax.axhline(0, color=INK, lw=.35)
            ax.set(xlim=(-1, max(33, len(v))), ylim=(-3.4, 1.25), xticks=[], yticks=[])
            for s in ax.spines.values():
                s.set_visible(False)
    for c, p in enumerate(regions):
        P.text(x0 + (c + .5) * w, y0 + 7 * h + .12, 'US' if 'National' in p else p.split()[-1], size=8, ha='center')
    P.text(x0 + 6 * w, y0 + 7 * h + .27, 'Region', size=8, ha='center')

    numbers = {}
    P.title('B', 'All comparisons', 4.18, .13)
    for name, words, left in (('flu-old', 'Log score', 4.53), ('flu-new', 'Interval score', 5.72)):
        t = gather(name, 'sets')
        t = t[(t.alpha == .05) & (t.score == 'official')]
        q = t[t.test == 't-test']
        a, b = 100 * q.right / q.sets, 100 * q.wrong / q.sets
        bad = ((q.wrong > q.right) & (q.wrong >= flu.LEAST)).to_numpy()
        ax = P.axes(left, .4, .92, .76)
        ax.plot([0, 100], [0, 100], color=INK, lw=.6, ls=(0, (3, 2)), zorder=1)
        ax.scatter(a[~bad], b[~bad], s=4.5, color=RIGHT, alpha=.3, lw=0, zorder=2, clip_on=False)
        ax.scatter(a[bad], b[bad], s=8, color=WRONG, lw=0, zorder=3)
        ax.set(xlim=(0, 100), ylim=(0, 40), xticks=[0, 50, 100], yticks=[0, 20, 40] if name == 'flu-old' else [])
        if name == 'flu-old':
            ax.set_ylabel('Worse wins (%)', labelpad=4)
        else:
            ax.spines['left'].set_color(GREY)
        P.text(left + .46, .327, words, size=8, ha='center')
        numbers[name] = dict(clear=len(q), upside_down=int(bad.sum()), models=len(set(q.worse) | set(q.better)), by_step={str(d): int(v) for d, v in zip(*np.unique(q.horizon[bad], return_counts=True))},
                             winners={m: int(v) for m, v in q[bad].worse.value_counts().items()}, ways={k: [float((100 * g.wrong / g.sets).mean()), float((100 * g.right / g.sets).mean())] for k, g in t.groupby('test')})
    P.text(5.58, 1.45, 'Better wins (% of test sets)', size=8, ha='center')

    P.title('C', 'First weeks', 4.18, 1.75)
    weeks = [5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28]
    ax = P.axes(4.53, 2.0, 2.09, .6)
    for name, color in (('flu-old', WRONG), ('flu-new', '#7e868f')):
        numbers[name]['early'] = early(name, weeks)
        numbers[name]['random'] = at_random(name)
        ax.plot(weeks, list(numbers[name]['early'].values()), color=color, lw=1.4)
        ax.plot(*zip(*numbers[name]['random'].items()), color=color, lw=1.1, ls=(0, (1.6, 1.2)))
        whole = 100 * numbers[name]['upside_down'] / numbers[name]['clear']
        ax.plot([31.5], [whole], 'o', ms=4.4, color=color, clip_on=False, zorder=4)
    key_row(top, 5.33, 1.72, [('log', WRONG, 'dot'), ('interval score', '#7e868f', 'dot')], gap=.1)
    key_row(top, 4.53, 1.88, [('real seasons', SOFT, '-'), ('random weeks', SOFT, (0, (1.6, 1.2)))])
    ax.set(xlim=(4, 33), ylim=(0, 28), yticks=[0, 10, 20])
    ax.set_xticks([5, 10, 15, 20, 25, 31.5], ['5', '10', '15', '20', '25', 'all'])
    ax.set_ylabel('Worse\nahead (%)', labelpad=3)
    P.text(5.57, 2.9, 'Weeks', size=8, ha='center')

    P.title('D', 'Four ways to decide', 4.18, 3.13)
    ax = P.axes(5.16, 3.22, 1.46, .47)
    for k, (key, words) in enumerate(WAYS):
        P.text(5.1, 3.22 + (k + .5) * .47 / 4, words, size=8, ha='right', va='center')
        for name, dy, z in (('flu-old', -.17, 4.4), ('flu-new', .2, 4.4)):
            a, b = numbers[name]['ways'][key]
            full = name == 'flu-old'
            ax.plot([a, b], [k + dy] * 2, color='#d5dade', lw=.8, zorder=1)
            ax.plot([a], [k + dy], 'o', ms=z, color=WRONG if full else 'white', mec=WRONG, mew=.9, zorder=3, clip_on=False)
            ax.plot([b], [k + dy], 'o', ms=z, color=RIGHT if full else 'white', mec=RIGHT, mew=.9, zorder=3, clip_on=False)
    ax.set(ylim=(3.5, -.5), xlim=(0, 100), yticks=[], xticks=[0, 25, 50, 75, 100])
    ax.spines['left'].set_visible(False)
    for px, f, words in ((5.62, SOFT, 'log'), (5.93, 'white', 'interval score')):
        top.plot([px], [3.095], 'o', ms=4.4, color=f, mec=SOFT, mew=.9)
        top.text(px + .06, 3.1, words, size=8, va='center')
    ax.set_xlabel('Test sets (%)')
    P.save('flu')
    tell('flu', pair=list(PAIR), pair_wrong=int((says < 0).sum()), pair_right=int((says > 0).sum()), pair_sets=len(says), **{k.replace('-', '_'): v for k, v in numbers.items()})


if __name__ == '__main__':
    draw()
