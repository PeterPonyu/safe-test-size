"""Outlining skin lesions: small test sets suffice when the test asks for what the table shows.

A  one pair of networks, photograph by photograph, in order of the difference: closer on most photographs, worse on average
B  what two tests say about this pair
C  all pairs by distance: share of the significant results that name the worse network, Student's test above the diagonal, Wilcoxon's below
D  clear pairs whose significant results mostly name the worse network, by size, score and test; circles: quarter, middle and three quarters of 347 papers
E  Student's test and borrowed cut-offs on all clear pairs

python figures/masks.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from look import AMBER, GREY_TINT, INK, PAGE, PLUM, RIGHT, SIDES, SOFT, WRONG, Page, key_row, tell  # noqa: E402
from smallsets import more, skin  # noqa: E402
from smallsets.__main__ import gather  # noqa: E402
from smallsets.analyse import CLEAR_BLOCKS, share  # noqa: E402

SCORE = {'overlap': AMBER, 'distance': PLUM}
DASH = (0, (1.6, 1.2))
MIDDLE = 62                                                                         # photographs in the middle test set of 347 papers


def draw():
    pairs, counts, tests, models = (gather('masks', k) for k in ('pairs', 'counts', 'tests', 'models'))
    p = pairs[pairs.z_blocks >= CLEAR_BLOCKS].set_index(skin.KEY)
    clear = p.index
    keep = lambda t: t[t.set_index(skin.KEY).index.isin(clear)]          # noqa: E731
    counts, tests = keep(counts), keep(tests)
    strict = tests[tests.alpha == .005]
    seen = more.stored('skin')
    names, cal = [str(n) for n in seen['names']], seen['calibration']
    L = {s: seen[s][~cal].astype(float) for s in skin.SCORES}
    of = lambda s, a, b: L[s][:, names.index(a)] - L[s][:, names.index(b)]          # noqa: E731        positive: the worse network is farther away
    P = Page(PAGE, 2.98)
    top = P.canvas(z=5)

    # A: the pair by distance that Wilcoxon's test turns upside down most often
    P.title('A', 'One pair', 0, .13)
    q = strict[(strict.test == 'Wilcoxon') & (strict.score == 'distance') & (strict.n == 223)].set_index(['worse', 'better'])
    worse, better = pick = (q.wrong / q.draws).idxmax()
    raw = of('distance', *pick)
    x, at = np.sort(raw), np.linspace(0, 100, len(raw))
    ax = P.axes(.5, .56, 1.1, .92)
    ax.fill_between(at, 0, np.minimum(x, 0), color=WRONG, lw=0, step='mid')
    ax.fill_between(at, 0, np.maximum(x, 0), color=RIGHT, lw=0, step='mid')
    ax.set_yscale('symlog', linthresh=1, linscale=.5)
    ax.axhline(0, color=INK, lw=.6)
    ax.set(xlim=(0, 100), ylim=(-750, 750), xticks=[0, 50, 100], yticks=[-100, -10, 0, 10, 100], xlabel='Photographs in order (%)', ylabel='Difference (pixels)')
    ax.yaxis.set_major_formatter(lambda v, _: f'{v:,.0f}'.replace('-', '−'))
    ax.minorticks_off()
    encoder = worse.rsplit(' ', 1)[0]
    assert better.startswith(encoder)                                                 # one encoder, two decoders: the legend and the caption say so
    short = {worse: worse.rsplit(' ', 1)[1], better: better.rsplit(' ', 1)[1]}
    key_row(top, .2, .32, [(f'{short[worse]} closer', WRONG, 'dot')])
    key_row(top, .2, .44, [(f'{short[better]} closer', RIGHT, 'dot')])

    # B
    P.title('B', 'Two tests', 0, 1.97)
    ax, wins = P.axes(.5, 2.1, 1.1, .5), {}
    for test, ls, solid in (('t-test', DASH, False), ('Wilcoxon', '-', True)):
        t = strict[(strict.test == test) & (strict.score == 'distance') & (strict.worse == worse) & (strict.better == better)].set_index('n').loc[list(skin.USUAL)]
        for side, color in (('wrong', WRONG), ('right', RIGHT)):
            v = 100 * t[side] / t.draws
            wins.setdefault(test, {})[side] = {int(n): float(a) for n, a in v.items()}
            ax.plot(range(3), v, color=color, ls=ls, lw=1.2, zorder=3 if solid else 4)
            ax.plot(range(3), v, 'o', ms=3.4, color=color if solid else 'white', mec=color, mew=.8, clip_on=False, zorder=3 if solid else 4)
    ax.set_xticks(range(3), [str(n) for n in skin.USUAL])
    ax.set(xlim=(-.2, 2.2), ylim=(0, 32), yticks=[0, 15, 30], xlabel='Photographs', ylabel='Test sets (%)')
    key_row(top, .57, 2.16, [('Wilcoxon', SOFT, '-')])
    key_row(top, .57, 2.28, [('Student', SOFT, DASH)])

    # C
    P.title('C', 'All pairs', 1.86, .13)
    order = models[models.score == 'distance'].sort_values('loss').model.tolist()
    m, side = np.full((len(order), len(order)), np.nan), 2.16
    for test, flip in (('t-test', False), ('Wilcoxon', True)):
        t = strict[(strict.test == test) & (strict.score == 'distance') & (strict.n == MIDDLE)]
        for a, b, v in zip(t.worse, t.better, share(t)):
            i, j = order.index(b), order.index(a)                                         # the better network has the smaller mean, so i < j
            m[(j, i) if flip else (i, j)] = v
    y0 = .44
    dim = int(sum(share(strict[(strict.test == w) & (strict.score == 'distance') & (strict.n == MIDDLE)]).isna().sum() for w in ('t-test', 'Wilcoxon')))
    ax = P.axes(3.08, y0, side, side)
    ax.set_facecolor(GREY_TINT)
    ax.imshow(np.ma.masked_invalid(m), cmap=SIDES, vmin=0, vmax=1, interpolation='nearest', aspect='auto')
    ax.plot([-.5, len(order) - .5], [-.5, len(order) - .5], color='white', lw=1.6)
    ax.set(xticks=[], yticks=[])
    for s in ax.spines.values():
        s.set_visible(False)
    for k, n in enumerate(order):
        P.text(3.03, y0 + (k + .5) * side / len(order), n, size=8, ha='right', va='center')
    P.text(3.08 + side, y0 - .05, 'Student', size=8, ha='right')
    P.text(3.08, y0 + side + .13, 'Wilcoxon', size=8)
    key_row(top, 2.62, .09, [('better named', SIDES(0.), 'bar'), ('worse named', SIDES(1.), 'bar'), ('no clear order', GREY_TINT, 'bar')])

    # D
    P.title('D', 'By size', 5.42, .13)
    ax, told = P.axes(5.76, .56, .9, .92), {}
    drawn = tuple(n for n in sorted(counts.n.unique()) if n <= max(skin.USUAL))
    student, ranks = skin.mostly_wrong(counts, sizes=drawn), skin.mostly_wrong(tests[tests.test == 'Wilcoxon'], sizes=skin.USUAL)
    for test, t, ls, solid in (('Wilcoxon', ranks, '-', True), ('t-test', student, DASH, False)):
        for s in skin.SCORES:
            v = {int(n): 100 * float(t.loc[s][n].mean()) for n in t.columns}
            told.setdefault(s, {})[test] = v
            ax.plot(list(v), list(v.values()), color=SCORE[s], ls=ls, lw=1.2)
            ax.plot(skin.USUAL, [v[n] for n in skin.USUAL], 'o', ms=3.4, color=SCORE[s] if solid else 'white', mec=SCORE[s], mew=.8, clip_on=False, zorder=4)
    ax.set_xscale('log')
    ax.set_xticks([5, *skin.USUAL], [str(n) for n in (5, *skin.USUAL)])
    ax.minorticks_off()
    ax.set(xlim=(4.4, 260), ylim=(0, 24), yticks=[0, 10, 20], xlabel='Photographs', ylabel='Clear pairs (%)')
    key_row(top, 5.5, .32, [('distance', PLUM, 'dot'), ('overlap', AMBER, 'dot')])

    # E
    P.title('E', 'Borrowed cut-offs', 5.42, 1.97)
    t = tests[tests.alpha == .05]
    t = t.assign(wrong=100 * t.wrong / t.draws, right=100 * t.right / t.draws).groupby(['score', 'test', 'n'])[['wrong', 'right']].mean()
    ax, repaired = P.axes(5.76, 2.1, .9, .5), {}
    for s in skin.SCORES:
        for test, ls, solid in (('t-test', DASH, False), ('borrowed shape', '-', True)):
            v = t.loc[(s, test)]
            repaired.setdefault(s, {})[test] = {k: {int(n): float(a) for n, a in v[k].items()} for k in ('wrong', 'right')}
            ax.plot(range(3), v.right, color=SCORE[s], ls=ls, lw=1.2)
            ax.plot(range(3), v.right, 'o', ms=3.4, color=SCORE[s] if solid else 'white', mec=SCORE[s], mew=.8, clip_on=False, zorder=4)
    ax.set_xticks(range(3), [str(n) for n in skin.USUAL])
    ax.set(xlim=(-.2, 2.2), ylim=(0, 60), yticks=[0, 30, 60], xlabel='Photographs', ylabel='Better (%)')
    P.save('masks')

    bad = skin.mostly_wrong(counts)
    cases = bad[bad.any(axis=1)].index
    k = p.loc[cases]
    ahead = {s: [int(sum((of(s, a, b) < 0).sum() > (of(s, a, b) > 0).sum() for a, b in p.loc[s].index)), len(p.loc[s])] for s in skin.SCORES}
    tell('masks', clear={s: int((clear.get_level_values(0) == s).sum()) for s in skin.SCORES}, affected={s: int((cases.get_level_values(0) == s).sum()) for s in skin.SCORES},
         mostly_wrong=told, upside_down={s: {int(n): int(ranks.loc[s][n].sum()) for n in skin.USUAL} for s in skin.SCORES}, within=int((k['law_0.005'] / k['observed_0.005']).between(.5, 2, inclusive='neither').sum()),
         pair=[worse, better], pair_wins=wins, pair_ahead=float(100 * (raw < 0).mean()), pair_behind=float(100 * (raw > 0).mean()), pair_mean=float(raw.mean()), pair_median=float(np.median(raw)),
         ahead=ahead, too_few=dim, repaired=repaired, misses=int(seen['empty'].sum()), photographs=int((~cal).sum()))


if __name__ == '__main__':
    draw()
