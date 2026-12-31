"""Every study on one page: how often it happens, whether recalibration ends it, whether the size was computed correctly, and what borrowed cut-offs do.
Studies that have not run yet are left out.

python figures/overview.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from look import INK, PAGE, PLUM, RIGHT, SOFT, WRONG, Page, key_row, tell, width  # noqa: E402
from smallsets import analyse, campaigns, more, score, skin, store  # noqa: E402
from smallsets.__main__ import decisive, gather  # noqa: E402

STUDIES = (('failures', 'failures', 'Failure records', 'nine model families'), ('flu-old', None, 'Flu, random weeks', 'old log score'), ('shift', 'borrowing-away', 'Census, other states', 'nine model families'), ('census', 'remedies', 'Census, same state', 'nine model families'), ('photos', 'photos-repair', 'Ordinary photographs', 'classifiers'), ('tables', 'tables-remedies', 'Public tables', 'nine model families'),
           ('campaigns', None, 'Banner views', 'click models'), ('masks', None, 'Skin images', 'two outline scores'), ('chat', 'chat-repair', 'Exam questions', 'instruct models'), ('series', None, 'Time series', 'forecast intervals'), ('forecasters', 'forecasters-repair', 'Real events', 'language models'),
           ('questions', 'questions-repair', 'Exam questions', 'base models'), ('photos-hard', 'photos-hard-repair', 'Hard photographs', 'classifiers'), ('flu-new', None, 'Flu, random weeks', 'interval score'))
SIZES, DOTS = analyse.SMALL, (2.8, 4.1, 5.6)


def finished(name):
    return name and any((store.RESULTS / name).glob('*.csv'))


def one(name, repair):
    """-> the numbers of one study under the rule that decides it"""
    pairs, counts = (decisive(gather(name, t)) for t in ('pairs', 'counts'))
    if name.startswith('flu'):                                                               # weeks drawn from all seasons; what whole seasons do is in the figure `flu`
        pairs, counts = (t[t.score == 'official'] for t in (pairs, counts))
    if name not in ('failures', 'census', 'shift', 'tables'):
        pairs, counts = (t.assign(arm='log loss', score='log loss') for t in (pairs, counts))
    r, again = more.judged(pairs, counts), more.judged(pairs, counts, 'recalibrated')
    k = r['cases']
    ratio = (k['law_0.005'] / k['observed_0.005']).to_numpy(float)
    out = dict(clear=len(r['pairs']), affected=len(k), sets=int(r['pairs'].data.nunique()), bad=[float(v) for v in r['mean']], again=[float(v) for v in again['mean']] if again else None,
               again_affected=len(again['cases']) if again else 0, again_clear=len(again['pairs']) if again else 0, within=int(((ratio > .5) & (ratio < 2)).sum()), ratio=[float(v) for v in ratio])
    if finished(repair):
        t = gather(repair, 'tests')
        if name not in ('failures', 'census', 'shift', 'tables'):
            t = t.assign(arm='log loss', score='log loss')
        q = score.remedies(t, pairs, counts)
        q = q[(q.alpha == .05) & q.n.isin(SIZES) & (q.pairs == 'affected')]
        out['repair'] = {test: {side: [float(v) for v in q[q.test == test].sort_values('n')[side]] for side in ('wrong', 'right')} for test in ('t-test', 'borrowed shape')}
    return out


def banner():
    """The same numbers for the banner views; their sizes are expected purchases, not examples"""
    pairs, counts, tests = (gather('campaigns', t) for t in ('pairs', 'counts', 'tests'))
    k, again = campaigns.judged(pairs, counts), campaigns.judged(pairs, counts, version='recalibrated')
    r, ratio = campaigns.repaired(tests, k), k[k.case].ratio.to_numpy(float)
    return dict(clear=len(k), affected=int(k.case.sum()), sets=1, bad=[float(100 * k[e].mean()) for e in SIZES], again=[float(100 * again[e].mean()) for e in SIZES], again_affected=int(again.case.sum()), again_clear=len(again),
                within=int(((ratio > .5) & (ratio < 2)).sum()), ratio=[float(v) for v in ratio],
                repair={test: {side: [float(r.loc[('affected', test)][side][e]) for e in SIZES] for side in ('wrong', 'right')} for test in ('t-test', 'borrowed shape')})


def skin_images():
    """The same numbers for the outlines of skin lesions, overlap and distance together. The tests at 10, 20 and 50 photographs: `prepare.py skin`"""
    import pandas as pd
    pairs, counts, tests = gather('masks', 'pairs'), gather('masks', 'counts'), pd.read_csv(store.RESULTS / 'figures/skin.csv')
    p = pairs[pairs.z_blocks >= analyse.CLEAR_BLOCKS].set_index(skin.KEY)
    bad = skin.mostly_wrong(counts, sizes=SIZES).reindex(p.index)
    k = p.loc[bad.any(axis=1)]
    ratio = (k['law_0.005'] / k['observed_0.005']).to_numpy(float)
    q = tests[tests.alpha == .05].groupby(['test', 'n'])[['wrong', 'right', 'draws']].sum()
    return dict(clear=len(p), affected=len(k), sets=1, bad=[float(100 * bad[n].mean()) for n in SIZES], again=None, again_affected=0, again_clear=0, within=int(((ratio > .5) & (ratio < 2)).sum()), ratio=[float(v) for v in ratio],
                largest=float(k['observed_0.005'].max()), by_score={s: int(v) for s, v in k.groupby(level=0).size().items()}, clear_by_score={s: int(v) for s, v in p.groupby(level=0).size().items()},
                repair={t: {side: [float(100 * q.loc[(t, n)][side] / q.loc[(t, n)]['draws']) for n in SIZES] for side in ('wrong', 'right')} for t in ('t-test', 'borrowed shape')})


def tie():
    """-> study, test sets that name the worse and the better model (%), with cut-offs from the forecasts alone. From `ties_judge` and `failures judge`"""
    import json
    p, q = (store.RESULTS / 'verdicts' / f'{n}.json' for n in ('ties', 'failures'))
    if p.exists():
        v = json.loads(p.read_text())
        yield from ((s, v['wrong'][s]['tie'], v['right'][s]['tie']) for s in v['wrong'])
    if q.exists():
        v = json.loads(q.read_text())['tests']['tie']
        yield 'failures', v['wrong'], v['right']


def growing(ax, k, values, color):
    ax.plot(values, [k] * len(values), color=color, lw=1.2, zorder=3)
    for v, z in zip(values, DOTS):
        ax.plot([v], [k], 'o', ms=z, color=color, mec='white', mew=.4, zorder=4, clip_on=False)


def draw(row=.29, names=None):
    """`names`: one short name per study in place of the two lines, for a narrow page (`narrow.py`)"""
    have = [(s, {'campaigns': banner, 'masks': skin_images}.get(s[0], lambda: one(*s[:2]))()) for s in STUDIES if finished(s[0])]
    for name, w, r in tie():
        for s, v in have:
            if s[0] == name:
                v['repair']['tie'] = {'wrong': w, 'right': r}
    K, y = len(have), .46
    h = K * row
    P = Page(PAGE, y + h + .36)
    top = P.canvas(z=5)

    def panel(x, w, words, letter, at):
        P.title(letter, words, at, .13)
        ax = P.axes(x, y, w, h)
        for k in range(0, K, 2):
            ax.axhspan(k - .5, k + .5, color='#f6f7f8', lw=0, zorder=0)
        ax.set(ylim=(K - .5, -.5), yticks=[])
        ax.spines['left'].set_visible(False)
        return ax

    for k, (s, v) in enumerate(have):
        if names:
            P.text(.03, y + (k + .5) * row, names[s[0]], size=8, va='center')
            continue
        P.text(.03, y + (k + .5) * row - .035, s[2], size=8, va='center')
        P.text(.03, y + (k + .5) * row + .075, f'{s[3]}, {v["clear"]:,} pairs', size=8, va='center', color=SOFT)
    x = 1.76
    for z, m in zip(DOTS, SIZES):
        top.plot([x + .03], [.33], 'o', ms=z, color=SOFT, mew=0)
        words = f'{m} examples' if m == SIZES[0] else f'{m}'
        top.text(x + .1, .334, words, size=8, va='center')
        x += .16 + width(words) + .05
    ax = panel(1.72, 1.5, 'By size', 'A', 1.66)
    ax.axvline(score.MOSTLY_WRONG, color=INK, lw=.7, ls=(0, (3, 2)), zorder=1)
    for k, (_, v) in enumerate(have):
        if v['again']:
            growing(ax, k + .22, v['again'], '#7fc3aa')
        growing(ax, k - .16, v['bad'], WRONG)
    widest = max(range(K), key=lambda k: max(have[k][1]['again'] or [0]))                       # the one place where the words fit beside their line
    ax.text(max(have[widest][1]['again']) + .8, widest + .245, 'recalibrated', size=8, va='center')
    most = max(max(v['bad']) for _, v in have)
    ax.set(xlim=(-.6, 1.05 * most), xticks=[0, 5, 10, 15, 20])
    ax.set_xlabel('Clear pairs (%)')

    ax = panel(3.42, 1.12, 'Size formula', 'B', 3.36)
    ax.axvspan(.5, 2, color='#e4e7ea', lw=0, zorder=0)
    ax.axvline(1, color=INK, lw=.7, zorder=1)
    rng = np.random.default_rng(0)
    for k, (_, v) in enumerate(have):
        r = np.array([q for q in v['ratio'] if np.isfinite(q)])
        ax.plot(r, k + (rng.uniform(-.27, .27, len(r)) if len(r) > 3 else np.zeros(len(r))), 'o', ms=2.4, color=PLUM, alpha=.6, mew=0, zorder=3)
    ax.set(xscale='log', xlim=(.3, 3.3))
    ax.set_xticks([.5, 1, 2], ['½', '1', '2'])
    ax.minorticks_off()
    ax.set_xlabel('Computed / observed')

    x = 4.72
    for words, color, ls in (('Student', SOFT, (0, (1.6, 1.2))), ('borrowed', SOFT, '-')):
        x = key_row(top, x, .33, [(words, color, ls)]) + .12
    for side, color, x, w, letter in (('wrong', WRONG, 4.74, .86, 'C'), ('right', RIGHT, 5.78, .9, '')):
        ax = P.axes(x, y, w, h)
        if letter:
            P.title(letter, 'Borrowed cut-offs', x - .06, .13)
        for k in range(0, K, 2):
            ax.axhspan(k - .5, k + .5, color='#f6f7f8', lw=0, zorder=0)
        high = 0
        for k, (_, v) in enumerate(have):
            if 'repair' not in v:
                continue
            for test, dy, ls in (('t-test', -.16, (0, (1.6, 1.2))), ('borrowed shape', .2, '-')):
                q = v['repair'][test][side]
                high = max(high, *q)
                ax.plot(q, [k + dy] * 3, color=color, lw=1.1, ls=ls, zorder=2)
                for a, z in zip(q, DOTS):
                    ax.plot([a], [k + dy], 'o', ms=z, color='white' if test == 't-test' else color, mec=color, mew=.8, zorder=3, clip_on=False)
        if side == 'wrong':
            ax.axvline(score.NOMINAL, color=INK, lw=.7, ls=(0, (3, 2)), zorder=1)
        step = next(s for s in (1, 2, 2.5, 5, 10, 20) if high / s <= 4)
        ax.set(ylim=(K - .5, -.5), yticks=[], xlim=(-.05 * high, 1.07 * high), xticks=np.arange(0, high + 1e-9, step))
        ax.xaxis.set_major_formatter(lambda v, _: f'{v:g}')
        ax.spines['left'].set_visible(False)
        ax.set_xlabel(f'{"Worse" if side == "wrong" else "Better"} wins (%)')
    P.save('overview')
    tell('overview', sizes=list(SIZES), **{s[0]: v for s, v in have})


if __name__ == '__main__':
    draw()
