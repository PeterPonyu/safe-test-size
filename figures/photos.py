"""The same published image classifiers on ordinary and on hard photographs.

A  how often it happens on the two sets
B  one pair of classifiers on both, photograph by photograph
C  every clear pair: it takes a surer loser and mistakes that are rare
D  Student's test and the repaired one, affected pairs, ordinary photographs

A and D belong to the criteria in CRITERIA.md; B and C show why the hard photographs hold fewer demanding pairs.

python figures/photos.py          after ./run go photos, photos-hard, photos-repair and photos-hard-repair
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from look import AMBER, INK, PAGE, PLUM, RIGHT, SOFT, WRONG, Page, key_row, log_ticks, tell  # noqa: E402
from smallsets import analyse, images, more  # noqa: E402
from smallsets.__main__ import decisive, gather  # noqa: E402

COLOR, WORDS = {'photos': AMBER, 'photos-hard': PLUM}, {'photos': 'ordinary', 'photos-hard': 'hard'}
SHORT = {'resnet34.a1_in1k': 'ResNet-34', 'resnet50.tv_in1k': 'ResNet-50'}


def clear_pairs(name):
    """Clear pairs as published, with error rate and slope of both classifiers"""
    m = gather(name, 'models').query("version == 'as trained'").set_index('model')
    k = analyse.with_cases(*(decisive(gather(name, t)) for t in ('pairs', 'counts')))
    k = k[(k.version == 'as trained') & (k.z_blocks >= analyse.CLEAR_BLOCKS)]
    return k.assign(mistakes=100 * m.error.reindex(k.worse).to_numpy(), surer=m.slope.reindex(k.better).to_numpy() / m.slope.reindex(k.worse).to_numpy(), promises=m.promised.reindex(k.better).to_numpy() / m.promised.reindex(k.worse).to_numpy()), m


def draw():
    pairs = {n: clear_pairs(n) for n in images.SETS}
    models = {n: v[1] for n, v in pairs.items()}
    pairs = {n: v[0] for n, v in pairs.items()}
    share = {n: images.affected(*(decisive(gather(n, t)) for t in ('pairs', 'counts'))) for n in images.SETS}
    P = Page(PAGE, 2.5)
    top = P.canvas(z=5)

    P.title('A', 'Two sets', 0, .13)
    ax = P.axes(.4, .5, .92, 1.52)
    ax.axhline(5, color=INK, lw=.7, ls=(0, (3, 2)), zorder=1)
    for name, v in share.items():
        ax.plot(list(v), list(v.values()), 'o-', color=COLOR[name], ms=4.4, mec='white', mew=.4, clip_on=False, zorder=3)
    ax.set(xscale='log', xlim=(8.6, 58), ylim=(0, None), xlabel='Photographs', ylabel='Mostly wrong (% of pairs)')
    log_ticks(ax.xaxis, [10, 20, 50])
    ax.yaxis.set_major_formatter(lambda v, _: f'{v:g}')
    ax.set_yticks([0, 5, 10])
    key_row(top, .4, .33, [('ordinary', AMBER, 'dot'), ('hard', PLUM, 'dot')], gap=.08)

    # B: the affected pair with the most wrong winners among ten ordinary photographs that keeps its order on the hard ones
    P.title('B', 'One pair', 1.62, .13)
    c = decisive(gather('photos', 'counts'))
    c = c[(c.version == 'as trained') & (c.alpha == .005) & (c.n == 10)].set_index(['worse', 'better'])
    k = pairs['photos'][pairs['photos'].case].set_index(['worse', 'better'])
    both = set(zip(pairs['photos-hard'].worse, pairs['photos-hard'].better))
    pick = max((p for p in k.index if p in both), key=lambda p: c.loc[p].wrong / c.loc[p].draws)
    facts = {}
    for name, y in (('photos', .5), ('photos-hard', 1.34)):
        s = more.stored(name)
        names, r = [str(v) for v in s['names']], ~s['calibration']
        i, j = (names.index(v) for v in pick)
        x, wrong = (s['plain'][r, i] - s['plain'][r, j]).astype(float), s['wrong'][r, i]
        o = np.lexsort((x, wrong))
        x, wrong, at = x[o], wrong[o], np.linspace(0, 100, len(o))
        ax = P.axes(2.0, y, 1.36, .68)
        ax.fill_between(at, 0, np.minimum(x, 0), color=WRONG, lw=0, step='mid')
        ax.fill_between(at, 0, np.maximum(x, 0), color=RIGHT, lw=0, step='mid')
        ax.axhline(0, color=INK, lw=.6)
        edge = 100 * (~wrong).mean()
        ax.axvline(edge, color=INK, lw=.7, ls=(0, (3, 2)))
        high = 6.9
        ax.set(xlim=(0, 100), ylim=(-3.4, high), yticks=[0, 5], xticks=[0, 50, 100])
        if name == 'photos':
            ax.set_xticklabels([])
            top.text(2.0 + .0136 * edge / 2, y - .06, 'it is right', size=8, ha='center', color=SOFT)
            top.text(2.0 + .0136 * (edge + 100) / 2, y - .06, 'mistaken', size=8, ha='center', color=SOFT)
        ax.text(.02 if edge > 50 else edge / 100 + .03, .97, WORDS[name], size=8, transform=ax.transAxes, va='top')
        facts[name] = dict(ahead=float(100 * (x < 0).mean()), mistakes=float(100 * wrong.mean()), ahead_when_right=float(100 * (x[~wrong] < 0).mean()), ahead_when_mistaken=float(100 * (x[wrong] < 0).mean()))
    P.fig.text(1.7 / P.w, 1 - 1.26 / P.h, 'Excess loss', size=8, rotation=90, ha='center', va='center')
    P.text(2.68, 2.28, 'Photographs in order (%)', size=8, ha='center')

    P.title('C', 'Every pair', 3.58, .13)
    ax = P.axes(4.0, .5, 1.36, 1.52)
    ax.axhline(1, color=INK, lw=.7, zorder=1)
    for name in ('photos-hard', 'photos'):
        g = pairs[name]
        ax.plot(g.mistakes[~g.case], g.surer[~g.case], 'o', ms=1.9, color=COLOR[name], alpha=.32, mew=0, zorder=2)
    for name in ('photos-hard', 'photos'):
        g = pairs[name]
        ax.plot(g.mistakes[g.case], g.surer[g.case], 'o', ms=2.7, color=WRONG, mec='white', mew=.25, zorder=4)
    every = np.concatenate([g.surer for g in pairs.values()])
    ax.set(yscale='log', xlim=(22, 102), ylim=(.8 * every.min(), 1.12 * every.max()), xticks=[25, 50, 75, 100], xlabel='Mistakes of the worse one (%)')
    log_ticks(ax.yaxis, [.5, 1, 2, 4])
    ax.set_yticks([v for v in (.5, 1, 2, 4) if v < 1.12 * every.max()], [w for v, w in ((.5, '½'), (1, '1'), (2, '2'), (4, '4')) if v < 1.12 * every.max()])
    ax.text(40, .84 * every.min(), 'ordinary', size=8, ha='center', va='bottom')
    ax.text(88, .84 * every.min(), 'hard', size=8, ha='center', va='bottom')
    ax.set_ylabel('How much surer it is (ratio)', labelpad=1)
    key_row(top, 3.98, .33, [('mostly wrong', WRONG, 'dot')])

    P.title('D', 'Borrowed cut-offs', 5.52, .13)
    t = gather('photos-repair', 'tests')
    t = t[(t.alpha == .05) & (t.z_blocks >= analyse.CLEAR_BLOCKS)]
    keep = k.index
    t = t[t.set_index(['worse', 'better']).index.isin(keep)]
    m = t.assign(wrong=100 * t.wrong / t.draws, right=100 * t.right / t.draws).groupby(['test', 'n'])[['wrong', 'right']].mean()
    key_row(top, 5.56, .3, [('Student', SOFT, (0, (1.6, 1.2)))])
    key_row(top, 5.56, .42, [('borrowed', SOFT, '-')])
    repaired = {}
    for side, color, y in (('right', RIGHT, .5), ('wrong', WRONG, 1.34)):
        ax = P.axes(5.9, y, .8, .68)
        for test, ls, face in (('t-test', (0, (1.6, 1.2)), 'white'), ('borrowed shape', '-', color)):
            v = m.loc[test][side]
            repaired.setdefault(test, {})[side] = {int(a): float(b) for a, b in v.items()}
            ax.plot(range(3), v, color=color, ls=ls, lw=1.2)
            ax.plot(range(3), v, 'o', ms=3.4, color=face, mec=color, mew=.8, clip_on=False)
        if side == 'wrong':
            ax.axhline(2.5, color=INK, lw=.6, ls=(0, (3, 2)))
        ax.set_xticks(range(3), [] if side == 'right' else ['10', '20', '50'])
        ax.set(xlim=(-.2, 2.2), ylim=(0, 26 if side == 'right' else 3), yticks=[0, 10, 20] if side == 'right' else [0, 1, 2])
        ax.set_ylabel('Better (%)' if side == 'right' else 'Worse (%)')
    P.text(6.3, 2.28, 'Photographs', size=8, ha='center')
    P.save('photos')

    a, h = pairs['photos'], pairs['photos-hard']
    k = a[a.case]
    events = (k['observed_0.005'] * k.mistakes / 100).to_numpy(float)
    events = events[np.isfinite(events)]
    ratio = k['law_0.005'] / k['observed_0.005']
    slope = {n: models[n].slope for n in images.SETS}
    again = {n: (lambda q: int((q.case & (q.version == 'recalibrated') & (q.z_blocks >= analyse.CLEAR_BLOCKS)).sum()))(analyse.with_cases(*(decisive(gather(n, t)) for t in ('pairs', 'counts')))) for n in images.SETS}
    tell('photos', classifiers=len(models['photos']), affected=share, clear={n: len(v) for n, v in pairs.items()}, cases={n: int(v.case.sum()) for n, v in pairs.items()}, recalibrated=again, within=int(((ratio > .5) & (ratio < 2)).sum()),
         too_sure={n: int((v < 1).sum()) for n, v in slope.items()}, slope={n: float(v.median()) for n, v in slope.items()}, mistakes={n: [float(100 * v.error.min()), float(100 * v.error.max())] for n, v in models.items()},
         surer={'affected': float(100 * (k.surer > 1).mean()), 'others': float(100 * (a[~a.case].surer > 1).mean()), 'hard': float(100 * (h.surer > 1).mean())}, promises={'affected': float(100 * (k.promises > 1).mean()), 'others': float(100 * (a[~a.case].promises > 1).mean())},
         most_mistakes=float(k.mistakes.max()), last_in_mistakes=[float(v) for v in np.quantile(events, (.1, .5, .9))], pair=list(pick), pair_facts=facts, repaired=repaired)


if __name__ == '__main__':
    draw()
