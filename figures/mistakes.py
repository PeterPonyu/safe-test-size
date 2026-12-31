"""Count the mistakes, not the examples.

A  every affected pair of all studies: how often the worse model is mistaken, and up to which size most significant results name it
B  the same size counted in mistakes, against what the worse model loses on its mistakes for one it wins elsewhere; the line is the limit for rare mistakes
C  share of all clear pairs that are mostly wrong, by the mistakes a test set holds
D  Student's test believed only if the winner made at least so many mistakes: wrong winners (what that costs is saved for the text)

Census, public tables, language models and photographs gave the count; the banner views and the failure records test it.

python figures/mistakes.py          after ./run go mistakes and mistakes-campaigns and `prepare.py ratio`
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from look import AMBER, GREY, INK, JADE, PAGE, PLUM, SOFT, TEAL, Page, log_ticks, tell, width  # noqa: E402
from smallsets import campaigns, limit, mistakes, models, store  # noqa: E402
from smallsets.__main__ import gather  # noqa: E402
from smallsets.analyse import share, with_cases  # noqa: E402

STUDIES = (('failures', 'failure records', TEAL, 'X', TEAL), ('tables', 'public tables', PLUM, 'o', PLUM), ('census', 'census', AMBER, 'o', AMBER), ('photos', 'photographs', GREY, 'o', GREY), ('chat', 'exam questions', JADE, 'o', JADE),
           ('campaigns', 'banner views', INK, 'D', INK))            # crosses and diamonds: studies that test the count
HOME = {'failures': 'failures', 'campaigns': 'mistakes-campaigns'}
STEPS = np.geomspace(1, 64, 13)                                                      # mistakes, panel B


def study(name):
    """-> clear pairs with error rate of the worse model, last wrong size and whether they are affected; counts at p < .005; the test with asked mistakes. None without results"""
    home = HOME.get(name, 'mistakes')
    if not list((store.RESULTS / home).glob('*.trust.csv')) or not list((store.RESULTS / name).glob('*.pairs.csv')):
        return None
    p, c, t = gather(name, 'pairs'), gather(name, 'counts'), gather(home, 'trust')
    if name == 'campaigns':
        k = campaigns.judged(p, c).assign(data=name).set_index('data', append=True).reorder_levels(mistakes.PAIR)
        c = c[(c.arm == 'log loss') & (c.version == 'as trained')]
    else:
        p, c = (v[(v.version == 'as trained') & (v.score == 'log loss') & ((v.arm == 'log loss') | ~v.arm.isin(models.ARMS))].assign(arm='log loss') for v in (p, c))
        k = with_cases(p, c).set_index(mistakes.PAIR)
    t = t[t.data.isin(k.index.get_level_values('data'))]
    k['mistakes'] = t.drop_duplicates(mistakes.PAIR).set_index(mistakes.PAIR).mistakes_worse.reindex(k.index)
    assert k.mistakes.notna().all(), name
    c = c[c.alpha == .005].join(k[['mistakes', 'case']], on=mistakes.PAIR, how='inner')
    return k, c.assign(bad=share(c) > .5, held=c.n * c.mistakes), t.join(k.case, on=mistakes.PAIR, how='inner')


def draw():
    P, A = Page(PAGE, 2.5), 1.86
    top = P.canvas(z=5)
    got = {n: s for n, *_ in STUDIES if (s := study(n)) is not None}
    P.title('A', 'All studies', 0, .13)
    x = .5
    for name, words, color, mark, face in STUDIES:                                     # one key for all four panels
        if name in got:
            top.plot([x + .035], [.33], mark, ms=4.6 if mark == 'o' else 4, color=face, mec=color, mew=.9)
            top.text(x + .1, .334, words, size=8, va='center')
            x += .1 + width(words) + .2
    ax = P.axes(.5, .48, A, 1.56)
    lo, hi = mistakes.halves(.005)
    x = np.geomspace(.001, 1, 50)
    ax.fill_between(x, lo / x, hi / x, color='#e4e7ea', lw=0, zorder=0)
    ax.plot(x, math.sqrt(lo * hi) / x, color=INK, lw=.7, ls=(0, (3, 2)), zorder=1)
    numbers, low = {}, 1.
    for name, words, color, mark, face in STUDIES:
        if name not in got:
            continue
        k, c, t = got[name]
        h = k[k.case]
        v = h['observed_0.005'] * h.mistakes
        f = np.isfinite(h['observed_0.005'])
        ax.scatter(h.mistakes[f], h['observed_0.005'][f], s=8 if mark == 'o' else 15, marker=mark, color=face, alpha=.7 if mark == 'o' else 1, lw=.25 if mark == 'o' else .9, ec='white' if mark == 'o' else color, zorder=3 if mark == 'o' else 4)
        low = min(low, h.mistakes[f].min())
        numbers[name] = dict(clear=len(k), affected=len(h), beyond=int((~f).sum()), middle={str(a): float((h[f'observed_{a}'] * h.mistakes).median()) for a in (.005, .05)}, middle_examples=float(h['observed_0.005'].median()),
                             inside=float(100 * v[f].between(lo, hi).mean()), known=int(f.sum()), left=int(c[(c.held >= mistakes.SAFE) & c.bad].drop_duplicates(mistakes.PAIR).shape[0]))
    ax.set(xscale='log', yscale='log', xlim=(.72, .75 * low), ylim=(4, 2000))
    log_ticks(ax.yaxis, [10, 100, 1000])
    marks = [v for v in (.5, .2, .1, .05, .02, .01, .005) if v > .75 * low]
    ax.set_xticks(marks, [f'{100 * v:g}' for v in marks])
    ax.minorticks_off()
    ax.set_xlabel('Mistakes of the worse model (%)')
    ax.set_ylabel('Last wrong size (examples)')
    ax.plot(x, mistakes.SAFE / x, color=INK, lw=.7, ls=(0, (1, 1.6)), zorder=1)
    (a, b), (c, d) = np.log10(ax.get_xlim()), np.log10(ax.get_ylim())
    along = math.degrees(math.atan((1.56 / (d - c)) / (A / (a - b))))                                          # both lines run at this angle on paper
    for m, at, up in ((mistakes.SAFE, .3, 1), (math.sqrt(lo * hi), .0085, 0)):
        ax.text(at, m / at * (1.18 if up else .84), f'{m:.0f} mistakes', size=8, rotation=along, rotation_mode='anchor', ha='center', va='bottom' if up else 'top')

    P.title('B', 'One ratio', 2.6, .13)
    ax = P.axes(2.94, .48, 1.16, 1.56)
    r = pd.read_csv(store.RESULTS / 'figures/ratio.csv').set_index(['study', *mistakes.PAIR])
    grid = 1 + np.geomspace(.05, 60, 500)                                              # the axis shows the ratio, spaced by how far it lies above 1
    line = np.array([limit.mistakes(q, .005) for q in grid])
    ax.fill_between(grid - 1, line / 2, 2 * line, color='#e4e7ea', lw=0, zorder=0)
    ax.plot(grid - 1, line, color=INK, lw=1, zorder=4)
    fits = {}
    for name, words, color, mark, face in STUDIES:
        if name not in got:
            continue
        h = got[name][0]
        h = h[h.case]
        t = r.loc[name].reindex(h.index)
        assert np.allclose(t.mistakes, h.mistakes), name
        fits.setdefault('ahead', {})[name] = [float(v) for v in 100 * t.ahead.quantile([0, .5, 1])]                 # on how many of its mistakes the worse model still loses less (%)
        for a in (.005, .05):
            seen, told = (h[f'observed_{a}'] * h.mistakes).to_numpy(float), np.array([limit.mistakes(q, a) for q in t.ratio])
            q = told / seen
            ok, known = np.isfinite(told), np.isfinite(told) & np.isfinite(seen)
            fits.setdefault(str(a), {})[name] = dict(pairs=len(h), ratio=int(ok.sum()), within=int(((q > .5) & (q < 2)).sum()), quotients=[float(v) for v in q[known]])
            if a == .005:
                f = ok & np.isfinite(seen)
                ax.scatter(t.ratio[f] - 1, seen[f], s=8 if mark == 'o' else 15, marker=mark, color=face, alpha=.7 if mark == 'o' else 1, lw=.25 if mark == 'o' else .9, ec='white' if mark == 'o' else color, zorder=3, clip_on=False)
                fits.setdefault('ratios', []).extend(float(v) for v in t.ratio[ok])
    ax.set(xscale='log', yscale='log', xlim=(.05, 60), ylim=(1, 100))
    log_ticks(ax.yaxis, [1, 3, 10, 30, 100])
    ax.set_xticks([.1, .3, 1, 4, 19], ['1.1', '1.3', '2', '5', '20'])
    ax.minorticks_off()
    ax.set_xlabel('Lost on mistakes / won elsewhere')
    ax.set_ylabel('Last wrong size (mistakes)')
    fits['line'] = {f'{q:g}': limit.mistakes(q, .005) for q in (1.1, 1.25, 1.5, 2, 3, 5, 1e6)}

    P.title('C', 'Pairs left', 4.24, .13)
    ax = P.axes(4.6, .48, .92, 1.56)
    ax.axvline(mistakes.SAFE, color=INK, lw=.7, ls=(0, (3, 2)))
    for name, words, color, mark, face in STUDIES:
        if name in got:
            k, c, _ = got[name]
            b = c.groupby(np.digitize(c.held, STEPS))['bad'].agg(['mean', 'size'])
            b = b[(b.index > 0) & (b.index < len(STEPS)) & (b['size'] >= max(20, .1 * len(k)))]                       # a bin with few pairs says nothing
            ax.plot(np.sqrt(STEPS[b.index - 1] * STEPS[b.index]), 100 * b['mean'], color=color, lw=1.2, marker=mark, ms=2.6, mfc=face, mew=0 if mark == 'o' else .7, clip_on=False)
            numbers[name]['by_mistakes'] = {f'{STEPS[i - 1]:.1f}': float(100 * v) for i, v in b['mean'].items()}
    ax.set(xscale='log', xlim=(1, 64), ylim=(0, None), yticks=[0, 10, 20], xlabel='Mistakes in the test', ylabel='Mostly wrong (% of pairs)')
    log_ticks(ax.xaxis, [1, 3, 10, 30])

    P.title('D', 'Ask the winner', 5.66, .13)
    ax = P.axes(5.96, .48, .74, 1.56)
    ax.axhline(mistakes.NOMINAL, color=INK, lw=.7, ls=(0, (3, 2)))
    for name, words, color, mark, face in STUDIES:
        if name in got:
            every = got[name][2]
            every = every[every.alpha == .05]
            kept = every.assign(right=every.right / every.draws).groupby(['least', 'size']).right.mean().unstack('size')
            kept = 100 * kept.loc[mistakes.ASKED] / kept.loc[0]                          # the price is paid in all clear pairs, not only in the affected ones
            t = every[every.case]
            if not len(t):
                continue
            sizes = campaigns.REPAIRED if name == 'campaigns' else (10, 20, 50)
            m = t.assign(wrong=100 * t.wrong / t.draws, right=100 * t.right / t.draws).groupby(['least', 'size'])[['wrong', 'right']].mean()
            worst = m.wrong.unstack('size')[list(sizes)].max(axis=1)
            ax.plot(range(6), worst.loc[:5], color=color, lw=1.2, marker=mark, ms=3.4, mfc=face, mec='white' if mark == 'o' else color, mew=.35 if mark == 'o' else .8, clip_on=False, zorder=3)
            keep = 100 * m.right.unstack('size').loc[mistakes.ASKED] / m.right.unstack('size').loc[0]
            numbers[name] |= dict(wrong={str(i): float(v) for i, v in worst.items()}, kept={str(i): float(v) for i, v in keep.items()}, kept_all={str(i): float(v) for i, v in kept.items()})
    ax.set(xlim=(-.2, 5.2), ylim=(0, None), xticks=[0, 1, 3, 5], ylabel='Worse wins (%)')
    ax.set_xlabel('Mistakes asked')
    P.save('mistakes')
    tell('mistakes', studies=numbers, band=[lo, hi], asked=mistakes.ASKED, safe=mistakes.SAFE, ratio=fits)


if __name__ == '__main__':
    draw()
