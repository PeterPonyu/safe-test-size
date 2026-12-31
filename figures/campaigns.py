"""Banner views: how many purchases does a test set need before it names the right model?

A  one pair of models: which one wins, by the number of purchases in the test set
B  every clear pair, one row each; black marks: the computed size
C  Student's test and the repaired one in the affected pairs
D  the test sets that exist: single campaigns

python figures/campaigns.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from census import sides_key  # noqa: E402
from look import INK, PAGE, PALE, RIGHT, SIDES, WRONG, Page, key_row, tell, width  # noqa: E402
from smallsets import campaigns as ads  # noqa: E402
from smallsets.__main__ import gather  # noqa: E402

SHORT = {'factorization machine': 'factorization', 'logistic regression': 'logistic', 'boosting, past rates': 'boosting, past', 'plain network': 'network'}


def events_axis(ax, label=True):
    ax.set(xscale='log', xlim=(.85, 118))
    ax.set_xticks([1, 3, 10, 30, 100], ['1', '3', '10', '30', '100'])
    ax.minorticks_off()
    if label:
        ax.set_xlabel('Expected purchases')


def draw():
    pairs, counts, tests, sets = (gather('campaigns', k) for k in ('pairs', 'counts', 'tests', 'sets'))
    k = ads.judged(pairs, counts)
    k['last'] = k['last'].fillna(0)
    k = k.sort_values(['last', 'z_rows'], ascending=[False, True])
    rate, h = float(k.rate.iloc[0]), k[k.case]
    c = counts[(counts.arm == 'log loss') & (counts.version == 'as trained') & (counts.alpha == .005)].set_index(['worse', 'better', 'events']).sort_index()
    P = Page(PAGE, 2.75)
    top = P.canvas(z=5)
    y0, h0 = .5, 1.78

    P.title('A', 'One pair', 0, .13)
    show = h if len(h) else k
    pick = (show.assign(wins=[max(c.loc[(a, b)].wrong / c.loc[(a, b)].draws) for a, b in show.index])).sort_values('wins').index[-1]
    q = c.loc[pick]
    ax = P.axes(.48, y0, 1.28, h0)
    x = q.index.to_numpy(float)
    ax.plot(x, 100 * q.wrong / q.draws, 'o-', color=WRONG, ms=3.6, mec='white', mew=.4)
    ax.plot(x, 100 * q.right / q.draws, 'o-', color=RIGHT, ms=3.6, mec='white', mew=.4)
    computed = float(k.loc[pick, 'law_0.005'] * rate)
    if np.isfinite(computed):
        ax.axvline(computed, color=INK, lw=.8, ls=(0, (3, 2)), zorder=1)
    events_axis(ax)
    ax.set(ylim=(0, .3), yticks=[0, .1, .2, .3], ylabel='Wins (% of test sets)')
    key_row(top, .5, .28, [(f'{SHORT.get(pick[0], pick[0])}', WRONG, 'dot')])
    key_row(top, .5, .41, [(f'{SHORT.get(pick[1], pick[1])}', RIGHT, 'dot')])

    P.title('B', 'Every pair', 1.98, .13)
    E = list(ads.EVENTS)
    share = np.full((len(k), len(E)), np.nan)
    for r, p in enumerate(k.index):
        for s, e in enumerate(E):
            z = c.loc[(*p, e)]
            total = z.wrong + z.right
            if total >= 5e-4 * z.draws:
                share[r, s] = z.wrong / total
    names = [f'{SHORT.get(a, a)} < {SHORT.get(b, b)}' if ok else '' for (a, b), ok in zip(k.index, k.case)]
    few = 0 < len(h) <= 6                                                                 # few affected pairs: their rows are tall enough for a name, the others share the space below
    left = 1.98 + (max([width(n, 7.5) for n in names if n] + [0]) + .08 if few else .1)
    w = 4.86 - left
    y1 = y0 + (.17 * len(h) + .07 if few else 0)
    ax = P.axes(left, y1, w, y0 + h0 - y1)
    cmap = SIDES.copy()
    cmap.set_bad(PALE)
    split = len(h) if few else 0                                                          # affected pairs come first in the order
    ax.imshow(np.ma.masked_invalid(share[split:]), cmap=cmap, vmin=0, vmax=1, aspect='auto', interpolation='nearest')
    tops = P.axes(left, y0, w, .17 * split) if few else None
    if few:
        tops.imshow(np.ma.masked_invalid(share[:split]), cmap=cmap, vmin=0, vmax=1, aspect='auto', interpolation='nearest')
        tops.axis('off')
    at = np.interp(np.log((k['law_0.005'] * rate).clip(.7, 130)), np.log(E), np.arange(len(E)))
    ok = np.isfinite(k['law_0.005'].to_numpy(float))
    for r in np.flatnonzero(ok):
        (tops if r < split else ax).plot([at[r]] * 2, [r - .42 - split * (r >= split), r + .42 - split * (r >= split)], color=INK, lw=1.3, solid_capstyle='butt', zorder=3)
    ax.set_xticks(range(len(E)), [str(e) if e in (1, 3, 10, 30, 100) else '' for e in E])
    ax.set_yticks([])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel('Expected purchases')
    if few:
        for r, words in enumerate(names[:split]):
            P.text(left - .05, y0 + (r + .5) * .17, words, size=8, ha='right', va='center')
        P.text(left - .05, (y1 + y0 + h0) / 2, f'{len(k) - split} other pairs', size=8, ha='right', va='center')
    sides_key(P, 3.02, .28, w=.6)
    key_row(top, 3.02, .41, [('undecided', PALE, 'bar'), ('computed size', INK, dict(marker='|', ms=7, mew=1.3, color=INK))])

    r = ads.repaired(tests, k)                                                            # borrowed cut-offs: quoted in the text and drawn with all studies in Figure 3
    who = 'affected' if 'affected' in r.index.get_level_values(0) else 'other'
    repaired = {test: {side: {int(a): float(b) for a, b in r.loc[(who, test)][side].items()} for side in ('right', 'wrong')} for test in ('t-test', 'borrowed shape')}

    P.title('C', 'Single campaigns', 5.06, .13)
    key_row(top, 5.44, .28, [('worse', WRONG, 'dot'), ('better', RIGHT, 'dot')], gap=.1)
    s = sets[(sets.arm == 'log loss') & (sets.version == 'as trained') & (sets.z_blocks >= 3) & (sets.alpha == .05) & (sets.sets == 'campaign')].join(k.case, on=ads.PAIR, how='inner')
    s = s[s.case] if len(h) else s
    g = s.groupby('purchases', sort=False)[['number', 'wrong', 'right']].sum()
    ax = P.axes(5.42, y0, 1.28, h0)
    for j, (words, v) in enumerate(g.iterrows()):
        if v.number:
            ax.bar(j - .2, 100 * v.wrong / v.number, .38, color=WRONG)
            ax.bar(j + .2, 100 * v.right / v.number, .38, color=RIGHT)
    ax.set_xticks(range(len(g)), [w.split()[0] + '+' if not w.startswith('over') else '101+' for w in g.index])
    ax.tick_params(axis='x', length=0)
    ax.set_yticks([0, 10, 20, 30, 40])
    ax.set_ylabel('Wins (%)')
    ax.set_xlabel('Purchases')
    P.save('campaigns')
    tell('campaigns', clear=len(k), affected=len(h), rate=100 * rate, pair=list(pick), computed=computed, wrong={int(e): float(100 * v) for e, v in (q.wrong / q.draws).items()}, right={int(e): float(100 * v) for e, v in (q.right / q.draws).items()},
         bad={int(e): float(100 * k[e].mean()) for e in ads.FEW}, last=[float(v) for v in h['last']], ratio=[float(v) for v in h.ratio], repaired=repaired,
         campaigns={w: [int(v.number), float(100 * v.wrong / max(v.number, 1)), float(100 * v.right / max(v.number, 1))] for w, v in g.iterrows()})


if __name__ == '__main__':
    draw()
