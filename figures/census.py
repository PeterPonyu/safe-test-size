"""How often it happens: every pair of ordinary models on every data set."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from look import AMBER, GREY, INK, JADE, PAGE, PLUM, RULE, SIDES, WRONG, Page, Polygon, key_row, log_ticks, soft_grid, tell, width  # noqa: E402
from smallsets import analyse, data, score  # noqa: E402
from smallsets.__main__ import gather  # noqa: E402

ORDER = ['base rate', 'naive Bayes', 'logistic regression', 'nearest neighbours', 'decision tree', 'neural net', 'extra trees', 'random forest', 'boosting']
SHORT = dict(zip(ORDER, ['base rate', 'naive Bayes', 'logistic', 'neighbours', 'tree', 'neural net', 'extra trees', 'forest', 'boosting']))
TASKS = {'income': 'Income', 'coverage': 'Insurance', 'mobility': 'Moving', 'employment': 'Employment', 'travel': 'Commute'}
STATES = {'ca': 'California', 'ny': 'New York', 'tx': 'Texas'}
SILENT = '#dfe3e6'                                                          # clear pair, but a small test is almost never significant
SMALLEST, LEVEL = 10, .005
CURVES = (('defaults', 'as trained', AMBER, 'defaults'), ('accuracy', 'as trained', PLUM, 'accuracy'), ('log loss', 'as trained', INK, 'log loss'), ('log loss', 'recalibrated', JADE, 'recalibrated'))


def results(names=('census', 'rehearsal')):
    """Pairs and counts of several experiments under each other; what has not been run is left out."""
    out = []
    for t in ('pairs', 'counts'):
        parts = []
        for n in names:
            try:
                parts.append(gather(n, t).assign(experiment=n))
            except SystemExit:
                pass
        out.append(pd.concat(parts, ignore_index=True))
    return out


def tile(ax, pairs, counts, name, n=SMALLEST, alpha=LEVEL, arm='log loss'):
    """Lower triangle: as trained. Upper triangle: recalibrated. Colour: how often a significant result names the worse model."""
    from matplotlib.colors import to_rgb
    K = len(ORDER)
    img, seen = np.ones((K, K, 3)), {}
    for version, flip in (('as trained', False), ('recalibrated', True)):
        p, c = (t[(t.data == name) & (t.arm == arm) & (t.version == version)] for t in (pairs, counts))
        p, c = p[p.z_blocks >= analyse.CLEAR_BLOCKS], c[(c.n == n) & (c.alpha == alpha)]
        both = p.merge(c.assign(share=analyse.share(c))[['worse', 'better', 'share']], on=['worse', 'better'])
        for r in both.itertuples():
            a, b = sorted((ORDER.index(r.worse), ORDER.index(r.better)))
            img[(a, b) if flip else (b, a)] = to_rgb(SILENT) if np.isnan(r.share) else SIDES(r.share)[:3]
        seen[version] = dict(clear=len(both), silent=int(both.share.isna().sum()), red=int((both.share > .5).sum()))
    ax.imshow(img, extent=(0, K, K, 0), interpolation='none', zorder=1)
    for k in range(1, K):
        ax.plot([k, k], [0, K], color='white', lw=.7, zorder=2)
        ax.plot([0, K], [k, k], color='white', lw=.7, zorder=2)
    ax.plot([0, K], [0, K], color=GREY, lw=.5, zorder=3)
    ax.set(xlim=(0, K), ylim=(K, 0), xticks=[], yticks=[])
    for s in ax.spines.values():
        s.set(visible=True, color=RULE, lw=.6)
    return seen


def by_size(pairs, counts, arm, version, alpha=LEVEL):
    """Per cent of clear pairs mostly wrong at each size, every data set counting once."""
    k = ['data', 'worse', 'better']
    p = pairs[(pairs.arm == arm) & (pairs.version == version) & (pairs.z_blocks >= analyse.CLEAR_BLOCKS)][k]
    c = counts[(counts.arm == arm) & (counts.version == version) & (counts.alpha == alpha)].merge(p, on=k)
    return c.assign(bad=100. * (analyse.share(c) > .5)).groupby(['data', 'n']).bad.mean().groupby('n').mean()


def stricter(pairs, counts, arm, version, n=SMALLEST, reversing=False):
    """Of all significant results with n examples, the per cent that name the worse model, at p < .05 and p < .005; every clear pair brings equally many test sets.
    `reversing`: only pairs that are mostly wrong at p < .05. They are chosen at the looser level, so a rise at the stricter one is not a product of the choice."""
    k = ['data', 'worse', 'better']
    p = pairs[(pairs.arm == arm) & (pairs.version == version) & (pairs.z_blocks >= analyse.CLEAR_BLOCKS)][k]
    c = counts[(counts.arm == arm) & (counts.version == version) & (counts.n == n)].merge(p, on=k)
    c = c.assign(share=analyse.share(c)).set_index(k)
    if reversing:
        q = c[(c.alpha == .05) & (c.share > .5)].index
        c = c[c.index.isin(q)]
    s = c.groupby('alpha')[['wrong', 'right']].sum()
    each = c.pivot_table(index=k, columns='alpha', values='share')
    return [float(100 * s.wrong[a] / (s.wrong[a] + s.right[a])) for a in (.05, .005)], len(each), int((each[.005] > each[.05]).sum())


def sides_key(P, x, y, w=.8, left='worse wins', right='better wins'):
    """The colour scale of every map in the paper, red on the left. -> x where it ends."""
    top = P.canvas(z=5)
    a, b = width(left), width(right)
    top.text(x, y + .004, left, size=8, va='center')
    bar = P.axes(x + a + .06, y - .035, w, .07, zorder=6)
    bar.imshow(np.linspace(1, 0, 200)[None], aspect='auto', cmap=SIDES)
    bar.set(xticks=[], yticks=[])
    for e in bar.spines.values():
        e.set_visible(False)
    top.text(x + a + w + .12, y + .004, right, size=8, va='center')
    return x + a + w + .12 + b


def draw(draft=False):
    pairs, counts = results()
    names, main = [[f'{t}-{s}' for t in TASKS] for s in STATES], 'census'
    if draft:
        used = [*data.STATIONS, *data.USED, 'none']
        names, main = [used[5 * r:5 * r + 5] for r in range(3)], 'rehearsal'
    P = Page(PAGE, 3.17)
    top = P.canvas(z=5)
    # A: one tile per data set
    P.title('A', 'Every pair', .02, .13)
    x = sides_key(P, 1.12, .1)
    s, g, x0, y0, seen, right = .745, .062, .2, .54, {}, x + .2
    for k, (words, corners) in enumerate((('as trained', ((0, 0), (0, 1), (1, 1))), ('recalibrated', ((0, 0), (1, 0), (1, 1))))):
        x = (1.12, 1.86)[k]
        top.add_patch(Polygon([(x + .1 * u, .235 + .1 * v) for u, v in corners], fc=INK, clip_on=False))
        top.text(x + .15, .289, words, size=8, va='center')
    top.plot([2.78, 2.9, 2.9, 2.78, 2.78], [.225, .225, .345, .345, .225], color=INK, lw=.8, ls=(0, (2, 1.5)))
    top.text(2.96, .289, 'development data', size=8, va='center')
    for c, t in enumerate(TASKS.values()):
        P.text(x0 + c * (s + g) + s / 2, y0 - .05, t, size=8, ha='center')
    for r, (row, state) in enumerate(zip(names, STATES.values())):
        P.text(x0 - .07, y0 + r * (s + g) + s / 2, state, size=8, rotation=90, ha='center', va='center')
        for c, name in enumerate(row):
            if (pairs.data == name).any():
                ax = P.axes(x0 + c * (s + g), y0 + r * (s + g), s, s)
                seen[name] = tile(ax, pairs, counts, name)
                if name in data.USED:
                    for e in ax.spines.values():
                        e.set(color=INK, lw=.8, ls=(0, (2, 1.5)))
    if any(v['silent'] for t in seen.values() for v in t.values()):
        key_row(top, right, .1, [('undecided', SILENT, 'bar')])
    pairs, counts = pairs[pairs.experiment == main], counts[counts.experiment == main]
    # B: which model wins wrongly against which
    P.title('B', 'False winners', 4.36, .13)
    k = analyse.with_cases(pairs, counts)
    k = k[(k.arm == 'log loss') & (k.version == 'as trained')]
    K, M, N = len(ORDER), np.zeros((9, 9), int), np.zeros((9, 9), int)
    for r in k.itertuples():
        M[ORDER.index(r.worse), ORDER.index(r.better)] += r.case
        N[ORDER.index(r.worse), ORDER.index(r.better)] += 1
    u, v, left, up = .147, .11, 5.18, .73
    q = P.canvas(left, up, K * u, K * v, z=1)
    for i in range(K):
        if i % 2 == 0:
            q.axhspan(i * v, (i + 1) * v, color='#f6f7f8', lw=0, zorder=0)
        q.text(-.05, (i + .5) * v, SHORT[ORDER[i]], size=8, ha='right', va='center')
        q.text((i + .5) * u - .02, -.045, SHORT[ORDER[i]], size=8, ha='left', va='bottom', rotation=50, rotation_mode='anchor')
        for j in range(K):
            if N[i, j]:
                q.plot([(j + .5) * u], [(i + .5) * v], 'o', ms=1.4, color='#b9c0c7', mew=0)
            if M[i, j]:
                q.plot([(j + .5) * u], [(i + .5) * v], 'o', ms=1.9 * np.sqrt(M[i, j]) + 1.6, color=WRONG, mew=0, clip_on=False)
    most, x = max(int(M.max()), 1), 5.44
    for m in sorted({1, max(1, round(most / 2)), most}):
        size = 1.9 * np.sqrt(m) + 1.6
        top.plot([x], [.1], 'o', ms=size, color=WRONG, mew=0)
        words = f'{m} sets' if m == most and m > 1 else f'{m}'
        top.text(x + .035 + size / 144, .104, words, size=8, va='center')
        x += .13 + width(words) + size / 72
    top.plot([x], [.1], 'o', ms=1.4, color='#b9c0c7', mew=0)
    top.text(x + .05, .104, 'none', size=8, va='center')
    # C: every size; D: the same models at a stricter cut-off
    P.title('C', 'By size', 4.36, 1.9)
    P.title('D', 'By level', 5.84, 1.9)
    key_row(top, 4.4, 2.04, [(w, c, 'dot') for *_, c, w in CURVES[:3]], gap=.13)
    key_row(top, 4.4, 2.17, [(w, c, 'dot') for *_, c, w in CURVES[3:]] + [('mostly wrong at .05', WRONG, 'dot')], gap=.13)
    ax = P.axes(4.74, 2.28, 1.0, .59)
    soft_grid(ax)
    curves = {}
    for arm, version, color, words in CURVES:
        c = by_size(pairs, counts, arm, version)
        ax.plot(c.index, c, color=color, marker='o', ms=2.2, lw=1.2, zorder=3)
        curves[words] = {int(n): round(float(b), 5) for n, b in c.items()}
    high = max(max(c.values()) for c in curves.values())
    step = next(v for v in (1, 2, 5, 10, 20, 25) if high / v <= 3)
    ax.set(xscale='log', xlim=(4.4, 1500), ylim=(-.05 * high, 1.08 * high), yticks=np.arange(0, high, step))
    log_ticks(ax.xaxis, [10, 100, 1000])
    ax.set_xlabel('Test examples')
    ax.set_ylabel('Pairs (%)')
    ax = P.axes(6.24, 2.28, .47, .59)
    soft_grid(ax)
    level = {w: stricter(pairs, counts, arm, version) for arm, version, _, w in CURVES}
    level['reversing'] = stricter(pairs, counts, 'log loss', 'as trained', reversing=True)
    for (v, *_), color in zip(level.values(), [c for *_, c, _ in CURVES] + [WRONG]):
        ax.plot([0, 1], v, color=color, marker='o', ms=3.4, mec='white', mew=.35, lw=1.3, zorder=3, clip_on=False)
    ax.set(yscale='log', xlim=(-.25, 1.25), ylim=(.3, 130), xticks=[0, 1], xticklabels=['.05', '.005'])
    log_ticks(ax.yaxis, [1, 10, 100])
    ax.minorticks_off()
    ax.set_xlabel('p below')
    ax.set_ylabel('Wrong (%)', labelpad=0)
    P.save('census')
    cases = k[k.case]
    tell('census', stricter={w: [round(q, 5) for q in v[0]] for w, v in level.items()}, reversing=level['reversing'][1], rising=level['reversing'][2], main=main, sets=int(k.data.nunique()), clear=len(k), cases=len(cases), tiles=seen, curves=curves, n=SMALLEST, alpha=LEVEL,
         false_winners={m: int(c) for m, c in cases.worse.value_counts().items()}, true_winners={m: int(c) for m, c in cases.better.value_counts().items()},
         by_task={t: int(sum(cases.data.str.startswith(t))) for t in TASKS},
         without_net=[round(float(v), 5) for v in score.rule(pairs, counts, without='neural net')['mean']])


def draft():
    draw(True)


if __name__ == '__main__':
    draw()
