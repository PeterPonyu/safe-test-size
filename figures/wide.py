"""The figures of the article at the full width of its text, 16 cm. Each shows first what is studied and then what follows for it.

plans      comparisons that end at a number of failures: the promise of the theorem, rarer failures, and the eleven failure records
causes     why a comparison needs more units: what two models say about sound and poor bridges, promise and truth, model families, two sets of photographs
remedies   tests for small sets: borrowed cut-offs, all studies, and seven other tests
masks      outlines of skin lesions by two networks, and a test of the mean against a test of ranks

python figures/wide.py [NAME ...]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import look  # noqa: E402
from drawing import CLOUD, ICONS  # noqa: E402
from look import AMBER, GREY, INK, JADE, PLUM, RIGHT, RIGHT_TINT, SOFT, TEAL, WRONG, WRONG_TINT, Page, key_row, log_ticks, tell, width  # noqa: E402

from smallsets import analyse, data, failures, images, losses, more, promise, skin, stages, store  # noqa: E402
from smallsets.__main__ import decisive, gather  # noqa: E402

W, DASH, STRIPE = 6.3, (0, (1.6, 1.2)), '#f6f7f8'
RECORDS = {'drives Backblaze': 'Hard drives', 'bridges Texas': 'Bridges, Texas', 'bridges Ohio': 'Bridges, Ohio', 'software Mozilla': 'Software, Mozilla', 'bridges Illinois': 'Bridges, Illinois', 'software Eclipse JDT': 'Software, JDT',
           'software Eclipse Platform': 'Software, Platform', 'water Liberia': 'Water points, Liberia', 'water Uganda': 'Water points, Uganda', 'roads Great Britain': 'Collisions, Britain', 'water Nigeria': 'Water points, Nigeria'}
PAIR, TABLE = ('neural net', 'logistic regression'), 'bridges Texas'                       # the example of Figure 1


def page(height):
    P = Page(W, height)
    return P, P.canvas(z=5)


def save(P, name):
    for p in P.problems():
        print(f'  {name}: {p}')
    here = look.OUT / 'article'
    here.mkdir(parents=True, exist_ok=True)
    P.fig.savefig(here / f'{name}.pdf', dpi=600, metadata={'CreationDate': None, 'Producer': None, 'Creator': None})
    (look.OUT / 'build').mkdir(parents=True, exist_ok=True)
    P.fig.savefig(look.OUT / 'build' / f'{name}.png', dpi=200)
    look.plt.close(P.fig)
    if other := [f for f in look.fonts(here / f'{name}.pdf') if not f.startswith(look.FACE)]:
        raise SystemExit(f'{name}: set in {", ".join(other)} as well as {look.FACE}')
    print(name, 'drawn')


def striped(ax, n):
    for k in range(0, n, 2):
        ax.axhspan(k - .5, k + .5, color=STRIPE, lw=0, zorder=0)
    ax.set(ylim=(n - .5, -.5), yticks=[])
    ax.spines['left'].set_visible(False)


# ------------------------------------------------------------------------------------------------ plans in failures
def own_rates():
    """-> one row per failure table: units for one failure, and the share of comparisons (%) in which the worse model leads after 200 units, at the tenth and at the thirtieth failure, over the clear pairs"""
    rows = []
    for f in (store.RESULTS / failures.OUT).glob('*.rarer.csv'):
        t = pd.read_csv(f)
        t = t[np.isclose(t.rate, t.own) & t.same_order.astype(bool)]
        a = pd.read_csv(str(f).replace('.rarer.', '.ahead.')).merge(t[['worse', 'better']], on=['worse', 'better'])
        rows.append(dict(data=t.data.iloc[0], pairs=len(t), one_in=float(1 / t.own.iloc[0]), units=100 * t.units_200.mean(), ten=100 * t.failures_10.mean(), thirty=100 * t.failures_30.mean(), clear=len(a)))
    return pd.DataFrame(rows).sort_values('one_in', ascending=False).reset_index(drop=True)


def plans():
    from plans import FAILURES, GROUPS, UNITS, lines, middle, promise as limit, read
    P, top = page(4.5)
    v, a = limit()
    y, h = .47, 1.25
    P.title('A', 'Promise kept', 0, .13)
    ax = P.axes(.46, y, 1.35, h)
    x = np.geomspace(1e-3, 1, 50)
    ax.fill_between(x, x, 1.5, color='#eef0f2', lw=0, zorder=0)
    ax.plot(x, x, color=INK, lw=.8, zorder=4)
    b, q = np.geomspace(1e-3, 1, 13), v[v.top >= 1e-3]
    g = q.groupby(np.digitize(q.top, b))['ever'].quantile([.05, .5, .95]).unstack()
    at = np.sqrt(b[g.index - 1] * np.append(b, 1.2)[g.index])
    ax.fill_between(at, np.maximum(g[.05], 1e-5), g[.95], color=SOFT, alpha=.25, lw=0, zorder=2)
    ax.plot(at, g[.5], color=SOFT, lw=1.3, zorder=3)
    ax.set(xscale='log', yscale='log', xlim=(1, 1e-3), ylim=(1e-3, 1.05))
    for axis in (ax.set_xticks, ax.set_yticks):
        axis([1, .1, .01, .001], ['100', '10', '1', '0.1'])
    ax.minorticks_off()
    ax.set_xlabel('Promised limit (%)')
    ax.set_ylabel('Worse model ahead (%)', labelpad=1)
    r, told = read('rarer'), {}
    for letter, words, column, x0 in (('B', 'After 200 units', UNITS, 2.62), ('C', 'At ten failures', FAILURES, 4.62)):
        P.title(letter, words, x0 - .42, .13)
        ax = P.axes(x0, y, 1.62, h)
        for s, _, color in GROUPS:
            m = lines(r, column).get(s)
            if m is None:
                continue
            told[f'{column} {s}'] = {d: {f'{i:g}': float(u) for i, u in m[d].dropna().items()} for d in m}
            for d in m:
                k = m[d].dropna()
                ax.plot(100 * k.index, k, color=color, lw=.6, alpha=.45, zorder=2)
            k = middle(m)
            ax.plot(100 * k.index, k, color=color, lw=1.8, zorder=4 if s == 'failures' else 3)
        ax.set(xscale='log', xlim=(45, .1), ylim=(0, 80), yticks=[0, 25, 50, 75], xlabel='Failures (% of units)')
        ax.set_xticks([30, 10, 3, 1, .3, .1], ['30', '10', '3', '1', '.3', '.1'])
        ax.minorticks_off()
        if letter == 'B':
            ax.set_ylabel('Wrong leader (%)', labelpad=1)
        else:
            ax.set_yticklabels([])
    x = 2.62
    for s, words, color in GROUPS:
        top.plot([x, x + .17], [.31, .31], color=color, lw=1.8, solid_capstyle='butt')
        top.text(x + .21, .315, words, size=8, va='center')
        x += .21 + width(words) + .16

    t = own_rates()
    y, row = 2.62, .142
    h = row * len(t)
    P.title('D', 'Eleven records', 0, 2.3)
    top.text(2.12, 2.52, 'one failure in', size=8, ha='right', va='center')
    for k, q in t.iterrows():
        m = y + (k + .5) * row
        ICONS[q.data.split()[0]](top, .09, m, .125, color=RIGHT if q.data.startswith('water') else CLOUD)
        P.text(.22, m, RECORDS[q.data], size=8, va='center')
        P.text(2.12, m, f'{q.one_in:,.0f}' if q.one_in >= 10 else f'{q.one_in:.1f}', size=8, ha='right', va='center')
    marks = (('units', 'after 200 units', 'white', AMBER, 4.6), ('ten', 'at ten failures', '#8cc3cd', '#8cc3cd', 4.2), ('thirty', 'at thirty', TEAL, TEAL, 5.4))
    ax = P.axes(2.24, y, 2.05, h)
    striped(ax, len(t))
    for k, q in t.iterrows():
        ax.plot([min(q.units, q.ten, q.thirty), max(q.units, q.ten, q.thirty)], [k, k], color='#c9d0d6', lw=1, zorder=1)
        for key, _, face, edge, s in marks:
            ax.plot([q[key]], [k], 'o', ms=s, mfc=face, mec=edge, mew=1.1 if face == 'white' else 0, zorder=3 if key != 'units' else 4, clip_on=False)
    ax.set(xlim=(-1, 68), xticks=[0, 20, 40, 60], xlabel='Wrong leader (%)')
    x = 2.24
    for _, words, face, edge, s in marks:
        top.plot([x + .03], [2.516], 'o', ms=s, mfc=face, mec=edge, mew=1.1 if face == 'white' else 0)
        top.text(x + .09, 2.52, words, size=8, va='center')
        x += .09 + width(words) + .1
    ax = P.axes(4.62, y, 1.46, h)
    striped(ax, len(t))
    ax.axvline(200, color=AMBER, lw=1, zorder=1)
    for k, q in t.iterrows():
        ax.plot([10 * q.one_in, 30 * q.one_in], [k, k], color='#c9d0d6', lw=1, zorder=2)
        ax.plot([10 * q.one_in], [k], 'o', ms=4.2, color='#8cc3cd', mew=0, zorder=3)
        ax.plot([30 * q.one_in], [k], 'o', ms=5.4, color=TEAL, mew=0, zorder=3)
    ax.set(xscale='log', xlim=(18, 13_000), xlabel='Units expected')
    log_ticks(ax.xaxis, [30, 200, 1000, 10_000])
    save(P, 'plans')
    tell('plans', comparisons=int(np.isfinite(v.ever).sum()), pairs=len(a), above=int((v.ever > v.top).sum()), leaders=told, records={q['data']: {k: q[k] for k in ('pairs', 'one_in', 'units', 'ten', 'thirty')} for q in t.to_dict('records')})


# ------------------------------------------------------------------------------------------------ why a comparison needs more units
def bridges(P, top, x, y, w, seed, n=12):
    """What two models say about sound and poor bridges, and what each answer is worth. The first of either kind in the random order of Figure 1"""
    d = np.load(stages.prediction_file(TABLE), allow_pickle=True)
    names = [str(v) for v in d['names']]
    p = np.stack([d['held|log loss'][:, names.index(k)].astype(float) for k in PAIR], 1)
    f = d['y_held'].astype(bool)
    o = np.random.default_rng(seed).permutation(len(f))
    loss = -np.log(np.clip(np.where(f[:, None], p, 1 - p), losses.CLIP, 1 - losses.CLIP))
    gap, told = loss[:, 0] - loss[:, 1], {}
    wide = (w - .16) / 2
    for g, (words, kind) in enumerate((('sound bridges', ~f), ('poor bridges', f))):
        i = o[kind[o]][:n]
        i = i[np.argsort(p[i, 0])]
        at = x + g * (wide + .16)
        ax = P.axes(at, y, wide, .92)
        q = 100 * np.clip(p[i], .001, .999)
        ax.vlines(range(n), q.min(1), q.max(1), color='#c9d0d6', lw=1, zorder=1)
        for m, color in enumerate((WRONG, RIGHT)):
            ax.plot(range(n), q[:, m], 'o', ms=4.4, color=color, mec='white', mew=.4, zorder=3, clip_on=False)
        ax.set(yscale='log', ylim=(.09, 110), xlim=(-.7, n - .3), xticks=[])
        ax.set_yticks([.1, 1, 10, 100], ['0.1', '1', '10', '100'] if not g else [''] * 4)
        ax.minorticks_off()
        top.text(at + wide / 2, y - .05, words, size=8, ha='center')
        low = P.axes(at, y + 1.02, wide, .62)
        v = gap[i]
        low.bar(range(n), v, .62, color=[RIGHT if u > 0 else WRONG for u in v], lw=0, zorder=2)
        low.axhline(0, color=INK, lw=.6, zorder=3)
        low.set_yscale('symlog', linthresh=.01, linscale=.6)
        low.set(ylim=(-.2, 9), xlim=(-.7, n - .3), xticks=[])
        low.set_yticks([-.1, 0, .1, 1], ['−0.1', '0', '0.1', '1'] if not g else [''] * 4)
        low.minorticks_off()
        low.spines['bottom'].set_visible(False)
        if not g:
            ax.set_ylabel('Chance of poor (%)', labelpad=1)
            low.set_ylabel('Loss gap', labelpad=1)
        told[words.split()[0]] = dict(gap=float(gap[kind].mean()), ahead=float(100 * (gap[kind] < 0).mean()), surer=float(100 * (p[kind, 0] < p[kind, 1]).mean()), median=[float(100 * np.median(p[kind, m])) for m in (0, 1)])
    return told


def promised(P, x, y, w, h):
    """Every model of the bridges: the loss that it promises and the loss that it has"""
    from census import SHORT
    from cause import apart
    v = promise.losses(TABLE, 'log loss', 'held').sort_values('promised')
    ax, canvas = P.axes(x, y, w, h), P.canvas(z=6)
    lo, hi = .018, .072
    color = {PAIR[0]: WRONG, PAIR[1]: RIGHT}
    at = apart([y + h * (hi - p) / (hi - lo) for p in v.promised], .118)
    for (m, r), place in zip(v.iterrows(), at):
        c, front = color.get(m, '#a4acb4'), m in color
        ax.plot([0, 1], [r.promised, r.real], color=c, lw=1.7 if front else 1, zorder=2 + front, clip_on=False)
        ax.plot([0, 1], [r.promised, r.real], 'o', color=c, ms=4.6 if front else 3.2, mec='white', mew=.4, zorder=4 + front, clip_on=False)
        canvas.plot([x - .13, x - .035], [place, y + h * (hi - r.promised) / (hi - lo)], color='#c3c9ce', lw=.6)
        canvas.text(x - .15, place, SHORT[m], size=8, ha='right', va='center')
    ax.set(xlim=(-.03, 1.03), ylim=(lo, hi), xticks=[0, 1], xticklabels=['promised', 'real'], yticks=[.02, .04, .06])
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position('right')
    for side, seen in (('left', False), ('right', True), ('bottom', False)):
        ax.spines[side].set_visible(seen)
    ax.spines['right'].set_position(('outward', 5))
    ax.tick_params(axis='x', length=0)
    ax.set_ylabel('Log loss')
    return {m: [float(r.promised), float(r.real)] for m, r in v.iterrows()}


def causes():
    import json

    from census import ORDER, SHORT, results
    from photos import clear_pairs
    seed = json.loads((look.NUMBERS / 'objects.json').read_text())['comparison']['seed']
    P, top = page(4.5)
    P.title('A', 'Two models', 0, .13)
    key_row(top, 1.05, .1, [(PAIR[0], WRONG, 'dot'), (PAIR[1], RIGHT, 'dot')], gap=.14)
    told = dict(bridges=bridges(P, top, .44, .42, 3.2, seed))
    P.title('B', 'Promise and truth', 3.86, .13)
    told['promise'] = promised(P, 4.86, .42, .92, 1.62)

    at = 2.42
    P.title('C', 'Model families', 0, at)
    pairs, counts = results()
    k = analyse.with_cases(pairs[pairs.experiment == 'census'], counts[counts.experiment == 'census'])
    k = k[(k.arm == 'log loss') & (k.version == 'as trained')]
    K, M = len(ORDER), np.zeros((9, 9), int)
    for r in k[k.case].itertuples():
        M[ORDER.index(r.worse), ORDER.index(r.better)] += 1
    rows, u, v, left, up = [i for i in range(K) if M[i].any()], .172, .19, .62, at + .74
    q = P.canvas(left, up, K * u, len(rows) * v, z=1)
    for a, i in enumerate(rows):
        if a % 2 == 0:
            q.axhspan(a * v, (a + 1) * v, color=STRIPE, lw=0, zorder=0)
        q.text(-.05, (a + .5) * v, SHORT[ORDER[i]], size=8, ha='right', va='center')
        for j in range(K):
            if M[i, j]:
                q.plot([(j + .5) * u], [(a + .5) * v], 'o', ms=2.3 * np.sqrt(M[i, j]) + 1.8, color=WRONG, mew=0, clip_on=False)
    for j in range(K):
        q.text((j + .5) * u - .02, -.05, SHORT[ORDER[j]], size=8, ha='left', va='bottom', rotation=50, rotation_mode='anchor')
    top.text(left + K * u / 2, up + len(rows) * v + .15, 'better model', size=8, ha='center')

    P.title('D', 'Two photo sets', 2.6, at)
    clear = {n: clear_pairs(n)[0] for n in images.SETS}
    c = decisive(gather('photos', 'counts'))
    c = c[(c.version == 'as trained') & (c.alpha == .005) & (c.n == 10)].set_index(['worse', 'better'])
    k, both = clear['photos'][clear['photos'].case].set_index(['worse', 'better']), set(zip(clear['photos-hard'].worse, clear['photos-hard'].better))
    pick = max((p for p in k.index if p in both), key=lambda p: c.loc[p].wrong / c.loc[p].draws)
    for name, words, y in (('photos', 'ordinary photographs', at + .3), ('photos-hard', 'hard photographs', at + 1.06)):
        z = more.stored(name)
        names, r = [str(n) for n in z['names']], ~z['calibration']
        i, j = (names.index(n) for n in pick)
        x, wrong = (z['plain'][r, i] - z['plain'][r, j]).astype(float), z['wrong'][r, i]
        o = np.lexsort((x, wrong))
        x, wrong, along = x[o], wrong[o], np.linspace(0, 100, len(o))
        ax = P.axes(2.98, y, 1.24, .58)
        top.text(3.6, y - .05, words, size=8, ha='center')
        ax.fill_between(along, 0, np.minimum(x, 0), color=WRONG, lw=0, step='mid')
        ax.fill_between(along, 0, np.maximum(x, 0), color=RIGHT, lw=0, step='mid')
        ax.axhline(0, color=INK, lw=.6)
        edge = 100 * (~wrong).mean()
        ax.axvline(edge, color=INK, lw=.7, ls=(0, (3, 2)))
        ax.set(xlim=(0, 100), ylim=(-3.4, 6.9), yticks=[0, 5], xticks=[0, 50, 100])
        if name == 'photos':
            ax.set_xticklabels([])
    P.fig.text(2.74 / W, 1 - (at + .97) / P.h, 'Loss gap', size=8, rotation=90, ha='center', va='center')
    P.text(3.6, at + 1.92, 'Photographs (%)', size=8, ha='center')

    P.title('E', 'All classifiers', 4.44, at)
    key_row(top, 4.5, at + .17, [('ordinary', AMBER, 'dot'), ('hard', GREY, 'dot'), ('demanding', WRONG, 'dot')], gap=.12)
    ax = P.axes(4.86, at + .3, 1.38, 1.34)
    ax.axhline(1, color=INK, lw=.7, zorder=1)
    for name, color in (('photos-hard', GREY), ('photos', AMBER)):
        g = clear[name]
        ax.plot(g.mistakes[~g.case], g.surer[~g.case], 'o', ms=1.9, color=color, alpha=.35, mew=0, zorder=2, rasterized=True)
    for name in images.SETS:
        g = clear[name]
        ax.plot(g.mistakes[g.case], g.surer[g.case], 'o', ms=2.6, color=WRONG, mec='white', mew=.2, zorder=4)
    every = np.concatenate([g.surer for g in clear.values()])
    ax.set(yscale='log', xlim=(22, 102), ylim=(.74 * every.min(), 1.12 * every.max()), xticks=[25, 50, 75, 100], xlabel='Mistakes (%)')
    log_ticks(ax.yaxis, [.5, 1, 2])
    ax.set_yticks([.5, 1, 2], ['½', '1', '2'])
    ax.set_ylabel('Surer by (ratio)', labelpad=0)
    save(P, 'causes')
    tell('causes', **told)


# ------------------------------------------------------------------------------------------------ tests for small sets
def remedies():
    import json

    import remedies as one
    from article import NAMES
    P, top = page(5.02)
    P.title('A', 'Borrowed shape', 0, .13)
    key_row(top, 1.3, .1, [('Student', '#c4cad0', 'bar'), ('two equal models', PLUM, '-'), ('borrowed cut-offs', JADE, '-'), ('worse wins', WRONG_TINT, dict(marker='s', ms=6.5, color=WRONG_TINT, mew=0)), ('better wins', RIGHT_TINT, dict(marker='s', ms=6.5, color=RIGHT_TINT, mew=0))], gap=.16)
    one.cutoff_panel(P, .02, .24, W - .04, .98)

    v = json.loads((look.NUMBERS / 'overview.json').read_text())
    order = sorted((n for n in v if n != 'sizes' and v[n].get('repair')), key=lambda n: -v[n]['bad'][0])
    y, h, dots, at = 2.2, 2.42, (2.8, 4.1, 5.6), 1.78
    row = h / len(order)
    P.title('B', 'Every study', 0, at)
    x = 1.0
    for words, mark, face in (('Student', 'o', 'white'), ('borrowed', 'o', SOFT), ('tie', 'D', SOFT)):
        top.plot([x + .03], [at - .03], mark, ms=4.4 if mark == 'o' else 3.6, mfc=face, mec=SOFT, mew=.8)
        top.text(x + .1, at - .026, words, size=8, va='center')
        x += .1 + width(words) + .13
    for k, n in enumerate(order):
        P.text(0, y + (k + .5) * row, NAMES[n], size=8, va='center')
    for side, color, x, w, ticks, end in (('wrong', WRONG, 1.32, .78, [0, 5], 9), ('right', RIGHT, 2.24, .92, [0, 10, 20], 25)):
        ax = P.axes(x, y, w, h)
        striped(ax, len(order))
        for k, n in enumerate(order):
            for test, dy, ls, mark in (('t-test', -.26, DASH, 'o'), ('borrowed shape', .02, '-', 'o'), ('tie', .29, '-', 'D')):
                if test in v[n]['repair']:
                    q = v[n]['repair'][test][side]
                    ax.plot(q, [k + dy] * 3, color=color, lw=1, ls=ls, zorder=2)
                    for a, z in zip(q, dots):
                        ax.plot([a], [k + dy], mark, ms=z * (.8 if mark == 'o' else .62), color='white' if test == 't-test' else color, mec=color, mew=.8, zorder=3, clip_on=False)
        if side == 'wrong':
            ax.axvline(2.5, color=INK, lw=.7, ls=(0, (3, 2)), zorder=1)
        end = max([end, *(1.03 * max(r['repair'][k][side]) for r in (v[n] for n in order) for k in ('t-test', 'borrowed shape', 'tie') if k in r['repair'])])
        ax.set(xlim=(-.05 * end, end), xticks=ticks, xlabel='Worse (%)' if side == 'wrong' else 'Better (%)')

    table = one.score.remedies(gather('remedies', 'tests'), gather('census', 'pairs'), gather('census', 'counts'))
    table = table[(table.alpha == one.ALPHA) & table.n.isin(one.SIZES) & (table.pairs == 'affected')]
    P.title('C', 'Eight tests', 3.42, at)
    for k, test in enumerate(one.ORDER):
        P.text(4.36, y + (k + .5) * h / len(one.ORDER), test, size=8, ha='right', va='center')
    one.rows(P, 4.43, y, .84, h, table, 'wrong', WRONG, (.75 * table.wrong.min(), 1.35 * table.wrong.max()), [t for t in (.1, .3, 1, 3, 10, 30) if table.wrong.min() < t < table.wrong.max()]).set_xlabel('Worse (%)')
    one.rows(P, 5.4, y, .86, h, table, 'right', RIGHT, *one.ceiling(table.right.max())).set_xlabel('Better (%)')
    x = 4.43
    for z, m in zip(one.DOTS, one.SIZES):
        top.plot([x + .03], [at + .24], 'o', ms=z, color=SOFT, mew=0)
        words = f'{m} examples' if m == one.SIZES[0] else f'{m}'
        for start in (x, x - 3.11):
            top.plot([start + .03], [at + .24], 'o', ms=z, color=SOFT, mew=0)
            top.text(start + .1, at + .244, words, size=8, va='center')
        x += .16 + width(words) + .08
    save(P, 'remedies')


# ------------------------------------------------------------------------------------------------ outlines of skin lesions
SHOWN = (.01, .1, .3, .6, .9, .99)                                                          # places in the order of the difference between the two networks
LESION, EDGE = '#e3c3b0', '#8a5a44'


def lesion_pictures(P, top, y):
    """Six lesions with the outline of the physicians and those of two networks; below, the distance of either network, to scale"""
    z = np.load(store.PREDICTIONS / 'outlines.npz')
    new = np.stack([z[f'far {d}'] for d in ('U-Net', 'DeepLabV3+')], 1)
    off = np.abs(new - z['old']).max(1)
    pick = [min(np.flatnonzero(np.abs(z['rank'] - q) < .002), key=lambda i: off[i] / z['old'][i].max()) for q in SHOWN]          # of the five photographs at a place the one on which the trained networks come closest to the scores kept
    far = new[pick]
    w, gap = 1.0, .06
    h, told = w * .75, []
    for k, i in enumerate(pick):
        x = k * (w + gap)
        ax = P.axes(x, y, w, h)
        ax.set_facecolor('#faf6f3')
        m = np.unpackbits(z['truth'][i]).reshape(450, 600)
        ax.contourf(m, levels=[.5, 1.5], colors=[LESION])
        ax.contour(m, levels=[.5], colors=[EDGE], linewidths=.8)
        for d, color in (('U-Net', WRONG), ('DeepLabV3+', RIGHT)):
            ax.contour(np.unpackbits(z[f'mask {d}'][i]).reshape(450, 600), levels=[.5], colors=[color], linewidths=1.1)
        ax.set(xlim=(0, 599), ylim=(449, 0), xticks=[], yticks=[])
        for e in ax.spines.values():
            e.set(visible=True, color='#ddd3cc', lw=.6)
        for r, (v, color) in enumerate(zip(far[k], (WRONG, RIGHT))):
            up = y + h + .07 + r * .14
            top.add_patch(look.mpl.patches.Rectangle((x, up), max(.012, .72 * v / far.max()), .085, fc=color, ec='none'))
            top.text(x + max(.012, .72 * v / far.max()) + .04, up + .045, f'{v:.0f}', size=8, va='center')
        told.append(dict(photo=str(z['photo'][i]), place=float(z['rank'][i]), far=[float(v) for v in far[k]], kept=[float(v) for v in z['old'][i]]))
    return told


def masks():
    pairs, counts, tests = (gather('masks', k) for k in ('pairs', 'counts', 'tests'))
    clear = pairs[pairs.z_blocks >= analyse.CLEAR_BLOCKS].set_index(skin.KEY).index
    counts, tests = (t[t.set_index(skin.KEY).index.isin(clear)] for t in (counts, tests))
    strict = tests[tests.alpha == .005]
    seen = more.stored('skin')
    names, cal = [str(n) for n in seen['names']], seen['calibration']
    q = strict[(strict.test == 'Wilcoxon') & (strict.score == 'distance') & (strict.n == 223)].set_index(['worse', 'better'])
    worse, better = (q.wrong / q.draws).idxmax()
    assert (worse, better) == ('MobileNetV2 U-Net', 'MobileNetV2 DeepLabV3+')                 # the outlines are those of this pair
    P, top = page(3.42)
    P.title('A', 'Six lesions', 0, .13)
    key_row(top, 1.3, .1, [('physicians', LESION, 'bar'), ('U-Net', WRONG, '-'), ('DeepLabV3+', RIGHT, '-')], gap=.18)
    told = dict(lesions=lesion_pictures(P, top, .24))

    y, h = 2.0, 1.02
    P.title('B', 'All lesions', 0, 1.72)
    x = np.sort((seen['distance'][~cal, names.index(worse)] - seen['distance'][~cal, names.index(better)]).astype(float))
    at = np.linspace(0, 100, len(x))
    ax = P.axes(.5, y, 2.6, h)
    ax.fill_between(at, 0, np.minimum(x, 0), color=WRONG, lw=0, step='mid')
    ax.fill_between(at, 0, np.maximum(x, 0), color=RIGHT, lw=0, step='mid')
    ax.set_yscale('symlog', linthresh=1, linscale=.5)
    ax.axhline(0, color=INK, lw=.6)
    for v in told['lesions']:
        ax.plot([100 * v['place']], [v['kept'][0] - v['kept'][1]], 'o', ms=4.4, color='white', mec=INK, mew=.9, zorder=5)
    ax.set(xlim=(0, 100), ylim=(-750, 750), xticks=[0, 50, 100], yticks=[-100, -10, 0, 10, 100], xlabel='Photographs in order (%)', ylabel='Difference (pixels)')
    ax.yaxis.set_major_formatter(lambda v, _: f'{v:,.0f}'.replace('-', '−'))
    ax.minorticks_off()
    key_row(top, .95, 1.88, [('U-Net closer', WRONG, 'dot'), ('DeepLabV3+ closer', RIGHT, 'dot')], gap=.14)

    P.title('C', 'By size', 3.5, 1.72)
    ax = P.axes(3.9, y, 2.34, h)
    drawn = tuple(n for n in sorted(counts.n.unique()) if n <= max(skin.USUAL))
    student, ranks = skin.mostly_wrong(counts, sizes=drawn), skin.mostly_wrong(tests[tests.test == 'Wilcoxon'], sizes=skin.USUAL)
    for t, ls, solid in ((ranks, '-', True), (student, DASH, False)):
        for score, color in (('overlap', AMBER), ('distance', PLUM)):
            v = {int(n): 100 * float(t.loc[score][n].mean()) for n in t.columns}
            ax.plot(list(v), list(v.values()), color=color, ls=ls, lw=1.2, zorder=3)
            usual = [n for n in skin.USUAL if n in v]
            ax.plot(usual, [v[n] for n in usual], 'o', ms=3.8, color=color if solid else 'white', mec=color, mew=.8, clip_on=False, zorder=4)
    ax.set(xscale='log', xlim=(4.6, 250), ylim=(-.8, 25), yticks=[0, 10, 20], xlabel='Photographs in the test', ylabel='Worse named (%)')
    ax.set_xticks([5, 25, 62, 223], ['5', '25', '62', '223'])
    ax.minorticks_off()
    key_row(top, 4.18, 1.7, [('distance', PLUM, 'dot'), ('overlap', AMBER, 'dot')], gap=.14)
    key_row(top, 4.18, 1.88, [('test of ranks', SOFT, '-'), ('test of the mean', SOFT, DASH)], gap=.14)
    save(P, 'masks')
    tell('outlines', **told)


DRAW = dict(plans=plans, causes=causes, remedies=remedies, masks=masks)

if __name__ == '__main__':
    for name in sys.argv[1:] or DRAW:
        DRAW[name]()
