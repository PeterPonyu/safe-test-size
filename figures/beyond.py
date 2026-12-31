"""Beyond the safe size: how fast do wrong winners fade, and how much larger must a test set be to find the better model most of the time?

Every affected pair of the fourteen studies, its test sets counted in units of its own safe size.

A  of the significant results, the share that names the worse model
B  of all test sets, the share that names the better one

python figures/beyond.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from look import COLUMN, INK, RIGHT, WRONG, Page, key_row, log_ticks, tell  # noqa: E402
from smallsets import analyse, campaigns, more, skin  # noqa: E402
from smallsets.__main__ import decisive, gather  # noqa: E402

NAMES = 'failures census shift tables photos photos-hard questions chat forecasters series flu-old flu-new masks campaigns'.split()
STEPS, TOLD, KEY = np.geomspace(1, 24, 60), (1, 1.5, 2, 3, 5, 10, 20), ['data', 'tested', 'score', 'arm', 'version', 'worse', 'better']


def cases(name):
    """-> affected pairs of one study, all its counts"""
    p, c = gather(name, 'pairs'), gather(name, 'counts')
    if name == 'campaigns':
        k = campaigns.judged(p, c)
        return k[k.case].reset_index(), c
    if name == 'masks':
        p = p[p.z_blocks >= analyse.CLEAR_BLOCKS].set_index(skin.KEY)
        return p.loc[skin.mostly_wrong(c, sizes=analyse.SMALL).reindex(p.index).any(axis=1)].reset_index(), c
    p, c = decisive(p), decisive(c)
    if name.startswith('flu'):
        p, c = (t[t.score == 'official'] for t in (p, c))
    if name not in ('failures', 'census', 'shift', 'tables'):
        p, c = (t.assign(arm='log loss', score='log loss') for t in (p, c))
    k = more.judged(p, c)['cases']
    return k.assign(data=k.data.str.split(' in ').str[0]), c                       # models tested in another state are listed there under both names


def curves(name, alpha):
    """[pairs, wrong or right, steps]: share of the significant results that are wrong, share of the test sets that are right, at multiples of the safe size. Between two sizes: straight in the logarithm of the size"""
    k, c = cases(name)
    key = [q for q in KEY if q in k.columns and q in c.columns]
    g, out = dict(tuple(c[c.alpha == alpha].groupby(key))), []
    for _, r in k.iterrows():
        t = g[tuple(r[q] for q in key)].sort_values('n')
        n, w, right, draws = (t[q].to_numpy(float) for q in ('n', 'wrong', 'right', 'draws'))
        at = np.log(r[f'observed_{alpha}'] * STEPS)
        beyond = ~(at <= np.log(n[-1]))                                             # also where most results are still wrong at the largest size
        look = lambda v: np.where(beyond, np.nan, np.interp(at, np.log(n), v))      # noqa: E731
        out.append([look(100 * w / np.maximum(w + right, 1)), look(100 * right / draws)])
    return np.array(out)


def draw():
    P = Page(COLUMN, 1.95)
    top = P.canvas()
    key_row(top, .45, .36, (('p < .005', INK, '-'), ('p < .05', INK, (0, (2.5, 1.5)))))
    A, B = P.axes(.45, .52, 1.08, 1.05), P.axes(2.08, .52, 1.08, 1.05)
    P.title('A', 'Worse named', 0, .13)
    P.title('B', 'Better named', 1.64, .13)
    numbers = {}
    for alpha, style in ((.005, '-'), (.05, (0, (2.5, 1.5)))):
        v = np.concatenate([curves(name, alpha) for name in NAMES])
        enough = np.isfinite(v[:, 0]).sum(0) >= .75 * len(v)
        low, middle, high = np.nanpercentile(v, [10, 50, 90], axis=0)
        for ax, k, color in ((A, 0, WRONG), (B, 1, RIGHT)):
            if style == '-':
                ax.fill_between(STEPS[enough], low[k, enough], high[k, enough], color=color, alpha=.18, lw=0)
            ax.plot(STEPS[enough], middle[k, enough], color=color, lw=1.4, ls=style)
        at = lambda row, m: float(np.interp(np.log(m), np.log(STEPS), row))         # noqa: E731
        numbers[str(alpha)] = dict(pairs=len(v), **{side: {f'{m:g}': [at(q[k], m) for q in (low, middle, high)] for m in TOLD} for k, side in enumerate(('wrong', 'right'))},
                                   seen={f'{m:g}': int(np.isfinite(v[:, 0, np.argmin(abs(STEPS - m))]).sum()) for m in TOLD})
    for ax, words in ((A, 'Of significant results (%)'), (B, 'Of all test sets (%)')):
        ax.set(xscale='log', xlim=(1, 20), ylim=(0, None), xlabel='Test set / safe size', ylabel=words)
        log_ticks(ax.xaxis, [1, 2, 5, 10, 20])
    A.set(ylim=(0, 52), yticks=[0, 25, 50])
    P.save('beyond')
    tell('beyond', **numbers)
    return numbers


if __name__ == '__main__':
    for a, q in draw().items():
        print(a, q['pairs'], 'wrong', {m: [round(x, 1) for x in v] for m, v in q['wrong'].items()}, 'right', {m: [round(x, 1) for x in v] for m, v in q['right'].items()}, q['seen'])
