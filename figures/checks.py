"""Three checks: other scores, fewer rows to borrow the shape from, and eight tests on the pairs that need no more examples."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from look import INK, RIGHT, SOFT, WRONG, Page, tell, width  # noqa: E402
from smallsets import analyse, score, store  # noqa: E402
from smallsets.__main__ import gather  # noqa: E402

SIZES, DOTS, RAMP = analyse.SMALL, (2.6, 3.9, 5.4), ('#a9b1b9', '#6b737c', INK)            # 10, 20, 50 examples
USED, ROWS, ALPHA = 'rehearsal', (100, 300, 1000, 3000), .05


def bad(pairs, counts):
    """Per cent of clear pairs whose significant results are mostly wrong at 10, 20 and 50 examples; every data set counts once."""
    k = analyse.with_cases(pairs, counts)
    return (100 * k.groupby('data')[[f'bad_{n}' for n in SIZES]].mean()).mean().to_numpy(), len(k), int(k.case.sum())


def pick(t, **want):
    for c, v in want.items():
        t = t[t[c] == v]
    return t


def rows(ax, items, color, high, ticks, label, line=None):
    """One line per item, three growing dots. `color`: one for all, or one per item."""
    color = [color] * len(items) if isinstance(color, str) else color
    if line is not None:
        ax.axvline(line, color=INK, lw=.7, ls=(0, (3, 2)), zorder=1)
    for k, v in enumerate(items):
        if k % 2 == 0:
            ax.axhspan(k - .5, k + .5, color='#f6f7f8', lw=0, zorder=0)
        ax.plot(v, [k] * len(v), color=color[k], lw=1.1, zorder=2)
        for q, z in zip(v, DOTS):
            ax.plot([q], [k], 'o', ms=z, color=color[k], mec='white', mew=.35, zorder=3, clip_on=False)
    ax.set(ylim=(len(items) - .5, -.5), yticks=[], xlim=(-.03 * high, high))
    ax.set_xticks(ticks, [f'{v:g}' for v in ticks])
    ax.spines['left'].set_visible(False)
    ax.set_xlabel(label)


def ceiling(v, most=4):
    step = next(s for s in (.5, 1, 2, 2.5, 5, 10, 20, 25, 50) if v / s <= most)
    return 1.06 * max(v, step), np.arange(0, v + 1e-9, step)


def names(P, x, y, h, words):
    for k, w in enumerate(words):
        P.text(x, y + (k + .5) * h / len(words), w, size=8, ha='right', va='center')


def draw():
    P, said = Page(5.3, 4.02), {}
    top, y, h = P.canvas(z=5), .42, 1.22
    # A: other scores
    P.title('A', 'Scores', .02, .13)
    base = [gather(USED, t) for t in ('pairs', 'counts')]
    rate = {'log loss': bad(*(pick(t, arm='log loss', version='as trained') for t in base))}
    loose = [gather('clipping', t) for t in ('pairs', 'counts')]
    rate['wider cap'] = bad(*(pick(t, arm='log loss', version='as trained') for t in loose))
    other = [gather('controls', t) for t in ('pairs', 'counts')]
    for name in ('Brier score', 'absolute error', 'error rate'):
        rate[name] = bad(*(pick(t, score=name) for t in other))
    names(P, .9, y, h, rate)
    rows(P.axes(.97, y, .98, h), [v[0] for v in rate.values()], INK, *ceiling(max(v[0].max() for v in rate.values())), 'Demanding pairs (%)')
    said['scores'] = {k: [round(float(q), 5) for q in v[0]] + [v[1], v[2]] for k, v in rate.items()}
    # B: cut-offs borrowed from fewer calibration rows
    P.title('B', 'Rows to borrow', 2.5, .13)
    k = score.rule(*base)['pairs'][['data', 'worse', 'better', 'case']]
    lines = {}
    for m in ROWS:
        t = pd.concat([pd.read_csv(f) for f in (store.RESULTS / 'borrowing').glob(f'judge-{m}-*.tests.csv')])
        t = t[(t.alpha == ALPHA) & t.n.isin(SIZES)].merge(k[k.case], on=['data', 'worse', 'better'])
        t = t.assign(wrong=100 * t.wrong / t.draws, right=100 * t.right / t.draws).groupby(['test', 'n'])[['wrong', 'right']].mean()
        if not lines:
            lines['t-test'] = t.loc['t-test']
        lines[f'{m:,} rows'] = t.loc['borrowed shape']
    said['rows'] = {m: {side: t[side].reindex(SIZES).round(5).tolist() for side in ('wrong', 'right')} for m, t in lines.items()}
    names(P, 3.3, y, h, lines)
    for side, color, x in (('wrong', WRONG, 3.37), ('right', RIGHT, 4.38)):
        v = [np.array(q[side]) for q in said['rows'].values()]
        rows(P.axes(x, y, .88, h), v, color, *ceiling(max(q.max() for q in v), 3), {'wrong': 'Worse (%)', 'right': 'Better (%)'}[side], score.NOMINAL if side == 'wrong' else None)
    for x in (.97, 3.37):                                                            # sizes of the dots, for both panels
        for z, m in zip(DOTS, SIZES):
            top.plot([x + .03], [.3], 'o', ms=z, color=SOFT, mew=0)
            word = f'{m} examples' if m == SIZES[0] else f'{m}'
            top.text(x + .1, .304, word, size=8, va='center')
            x += .17 + width(word) + .05
    P.title('C', 'Other pairs', .02, 2.24)
    import remedies as one
    table = one.score.remedies(gather('remedies', 'tests'), gather('census', 'pairs'), gather('census', 'counts'))
    table = table[(table.alpha == ALPHA) & table.n.isin(SIZES) & (table.pairs == 'other')]
    y, h = 2.36, 1.3
    names(P, 1.1, y, h, one.ORDER)
    ends = (.75 * table.wrong.min(), 1.35 * table.wrong.max())
    one.rows(P, 1.17, y, 1.7, h, table, 'wrong', WRONG, ends, [t for t in (.1, .3, 1, 3, 10, 30) if ends[0] < t < ends[1]]).set_xlabel('Worse (%)')
    one.rows(P, 3.37, y, 1.89, h, table, 'right', RIGHT, *one.ceiling(table.right.max())).set_xlabel('Better (%)')
    P.save('checks')
    tell('checks', **said)


if __name__ == '__main__':
    draw()
