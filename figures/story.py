"""The two figures that follow one pair of models: how a small test set names the wrong one, and when that stops."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drawing import card, chip, day  # noqa: E402
from kept import kept  # noqa: E402
from look import AMBER, GREY_TINT, INK, PAGE, PLUM, RIGHT, RIGHT_TINT, SIDES, WRONG, WRONG_TINT, Circle, Page, key_row, log_ticks, tell  # noqa: E402
from census import results, sides_key  # noqa: E402
from smallsets import analyse, law, losses, resample, score, stages, store  # noqa: E402
from smallsets.data import UNUSED  # noqa: E402

RAIN, BOLD, TEST = .15, .01, 10                # chance of rain, what the bold forecaster says, days in a small test
NEITHER = '#d3d8dc'
LEVELS = ((.05, .7), (.005, 1.5))                 # significance level, line width


def saved():
    return np.load(store.RESULTS / 'figures' / 'story.npz')


def dry_spells(P, x0, y0):
    """Two forecasters under the same sky. All chances are exact."""
    import math
    win, loss = math.log((1 - BOLD) / (1 - RAIN)), math.log(RAIN / BOLD)
    small, large = law.two_valued(win, loss, RAIN, TEST, .005), law.two_valued(win, loss, RAIN, 100, .005)
    a = P.canvas()
    P.title('A', 'Dry spells', x0, y0 + .13)
    card(a, x0 + .02, y0 + .26, 1.1, .46, 'Bold', BOLD, WRONG)
    card(a, x0 + 1.2, y0 + .26, 1.1, .46, 'Careful', RAIN, RIGHT)
    s, left, chips = .141, x0 + .02, x0 + 1.56

    def often(p):
        return f'{100 * p:.0f}% of tests'
    for y, wet, words, tint, edge, p in ((y0 + .94, [0] * TEST, 'bold wins', WRONG_TINT, WRONG, small[0]), (y0 + 1.48, [0, 0, 0, 0, 0, 0, 1, 0, 0, 0], 'undecided', GREY_TINT, '#aab1b8', 1 - sum(small))):
        for i, w in enumerate(wet):
            day(a, left + i * (s + .008), y, s, w)
        chip(a, chips, y - .035, .74, .21, words, tint, edge)
        a.text(chips + .37, y + .275, often(p), size=8, ha='center', va='center')
    wet = np.zeros(100, bool)
    wet[np.random.default_rng(5).choice(100, round(100 * RAIN), replace=False)] = 1
    q, y = .0745, y0 + 2.0
    for i, w in enumerate(wet):
        day(a, left + (i % 20) * q, y + (i // 20) * q, q - .009, w, icon=False)
        if w:
            a.add_patch(Circle((left + (i % 20 + .5) * q - .0045, y + (i // 20 + .5) * q - .0045), .021, fc=RIGHT, zorder=4))
    chip(a, chips, y + .03, .74, .21, 'careful wins', RIGHT_TINT, RIGHT)
    a.text(chips + .37, y + .34, often(large[1]), size=8, ha='center', va='center')
    for y, words in ((y0 + .94 + .275, '10 days'), (y0 + 1.48 + .275, '10 days'), (y0 + 2.0 + .5, '100 days')):
        a.text(left + .745, y, words, size=8, ha='center', va='center')
    return dict(rain=100 * RAIN, bold=100 * BOLD, win=win, loss=loss, gap=RAIN * loss - (1 - RAIN) * win,
                small_wrong=100 * small[0], small_right=100 * small[1], large_wrong=100 * large[0], large_right=100 * large[1])


FIRST, SHOWN, SETS = 12, 8, 400_000                # test sets drawn in panel B, significant ones, sets for the averages


def single_examples(P, top, x, x0, y0, w, h):
    m, c = 10, resample.cutoffs(10)[0]
    sets = x[np.random.default_rng(1).integers(0, len(x), (SETS, m))]
    t = sets.mean(1) / np.maximum(sets.std(1, ddof=1), 1e-12) * m ** .5
    hits = np.flatnonzero(abs(t) > c)[:SHOWN]
    gap, bars = 7, sets[np.r_[np.arange(FIRST), hits]]
    ax = P.axes(x0, y0, w, h)
    starts = np.arange(FIRST + SHOWN) * m + gap * (np.arange(FIRST + SHOWN) >= FIRST)
    for start, v, q in zip(starts, bars, np.r_[t[:FIRST], t[hits]]):
        ax.axvspan(start - .3, start + m - .7, color=RIGHT_TINT if q > c else WRONG_TINT if q < -c else '#f4f5f6', lw=0, zorder=0)
        ax.bar(start + np.arange(m), v, width=.76, color=np.where(v < 0, WRONG, RIGHT), lw=0, zorder=3)
    end = starts[-1] + m
    ax.axhline(0, color=INK, lw=.5, zorder=4)
    lo, hi = bars.min(), bars.max()
    ax.set(xlim=(-.5, end - .5), ylim=(1.08 * lo, 1.05 * hi), xticks=[], yticks=[v for v in np.arange(-6, 7) if 1.08 * lo <= v <= 1.05 * hi])
    ax.spines['bottom'].set_visible(False)
    ax.set_ylabel('Loss gap')
    for a, b, words in ((0, FIRST * m, f'first {FIRST} test sets'), (starts[FIRST], end, f'first {SHOWN} with p < .05')):
        l, r = x0 + w * a / end, x0 + w * (b - .5) / end
        top.plot([l, r], [y0 - .045, y0 - .045], color=INK, lw=.6)
        top.text((l + r) / 2, y0 - .13, words, size=8, ha='center', va='center')
    largest = sets.max(1)
    return (dict(significant=100 * float((abs(t) > c).mean()), largest_gap=float(largest.mean()), largest_gap_wrong=float(largest[t < -c].mean())),
            (int((t[hits] < 0).sum()), int((t[hits] > 0).sum())))


def wrong_winner():
    z, P = saved(), Page(PAGE, 2.72)
    n = dry_spells(P, .02, 0)
    top = P.canvas(z=5)
    x0, w = 2.93, 3.78
    # one bar per test example, ten per test set: the first sets that were drawn, then the first significant ones of the same sequence
    P.title('B', 'Single examples', x0 - .42, .13)
    key_row(top, x0 + 1.0, .1, [('worse model wins', WRONG, 'bar'), ('better model wins', RIGHT, 'bar')])
    seen, named = single_examples(P, top, z['x'], x0, .43, w, .63)
    # a thousand test sets per size, at two levels
    P.title('C', 'Thousand tests', x0 - .42, 1.27)
    key_row(top, x0 + 1.0, 1.24, [('worse', WRONG, 'dot'), ('better', RIGHT, 'dot'), ('undecided', NEITHER, 'dot')])
    k, cols, rows = len(z['wall_sizes']), 40, 25
    g = (w / k - .1) / cols
    a = P.canvas(x0, 1.36, w, 1.36)
    for row, y0 in enumerate((.02, .6)):
        a.text(-.09, y0 + rows * g / 2, ('p < .05', 'p < .005')[row], size=8, ha='center', va='center', rotation=90)
        for i in range(k):
            wrong, right = z['wall'][i][row]
            c = np.zeros(1000, int)
            c[:wrong], c[1000 - right:] = 1, 2
            yy, xx = np.divmod(np.arange(1000), cols)
            for v, color in ((0, NEITHER), (1, WRONG), (2, RIGHT)):
                a.plot(i * w / k + .05 + (xx[c == v] + .5) * g, y0 + (rows - yy[c == v] - .5) * g, 'o', ms=g * 72 * .84, color=color, mew=0)
    for i, m in enumerate(z['wall_sizes']):
        a.text(i * w / k + .05 + cols * g / 2, 1.24, f'{m} examples' if i == 0 else f'{m}', size=8, ha='center', va='center')
    P.save('wrong-winner')
    tell('wrong-winner', **n, pair=[str(v) for v in z['pair']], first=FIRST, shown=SHOWN, shown_worse=named[0], shown_better=named[1], **seen,
         tests=1000, sizes=z['wall_sizes'].tolist(), wall=z['wall'].tolist())


def one_map(P, x, y, w, h, counts, d_star=None, label=True):
    """Test-set size across, observed difference up, colour: how often that difference names the worse model."""
    z = saved()
    n, e = z['sizes'], z['edges']
    wrong, right = counts[:, 0, 1:-1].astype(float), counts[:, 1, 1:-1].astype(float)
    total = wrong + right
    s = np.where(total >= 40, wrong / np.maximum(total, 1), np.nan)
    ax = P.axes(x, y, w, h)
    ne = np.r_[n[0] - .5, np.sqrt(n[1:] * n[:-1]), n[-1] * 1.04]
    ax.pcolormesh(ne, e, s.T, cmap=SIDES, vmin=0, vmax=1, rasterized=True, lw=0)                    # as an image: cells drawn one by one leave white seams in PDF viewers
    m = np.geomspace(4, 1300, 200)
    for alpha, lw in LEVELS:
        ax.plot(m, [resample.cutoffs(v, (alpha,))[0] / v ** .5 for v in m], color=INK, lw=lw)
    ax.set(xscale='log', yscale='log', xlim=(ne[0], 1300), ylim=(.07, 5.5))
    log_ticks(ax.xaxis, [5, 10, 50, 200, 1000])
    log_ticks(ax.yaxis, [.1, .3, 1, 3])
    ax.set_xlabel('Test examples')
    if label:
        ax.set_ylabel('Observed difference (SD)')
    else:
        ax.set_yticklabels([])
    if d_star and np.isfinite(d_star):
        ax.axhline(d_star, color=INK, lw=.8, ls=(0, (4, 2)))
        for alpha in (.05, .005):
            k = law.size(d_star, alpha)
            ax.plot([k, k], [.07, d_star], color=INK, lw=.6, ls=(0, (1.5, 1.5)))
            ax.plot([k], [d_star], 'o', ms=4, color='white', mec=INK, mew=.9, zorder=5)
    return ax


def sizes(ax, column, words, names=('census', 'rehearsal'), label=True):
    """Computed size against the size seen in the draws, for every affected pair. column: 'law' (from all held-out rows) or 'planned' (from the calibration rows)."""
    k = analyse.with_cases(*(score._where(t) for t in results(names)))
    k = k[k.case & (k.version == 'as trained') & np.isfinite(k['observed_0.005'])]
    x = np.array([4, 2000.])
    ax.fill_between(x, x / 2, x * 2, color='#eef0f2', lw=0, zorder=0)
    ax.plot(x, x, color=INK, lw=.7, zorder=1)
    for arm, color, z in (('defaults', AMBER, 2), ('accuracy', PLUM, 3), ('log loss', INK, 4)):
        q = k[k.arm == arm]
        ax.plot(q[f'{column}_0.005'], q['observed_0.005'], 'o', ms=3.2, color=color, mec='white', mew=.4, zorder=z)
    ax.set(xscale='log', yscale='log', xlim=(5, 1700), ylim=(5, 1700))
    log_ticks(ax.xaxis, [5, 20, 100, 500])
    log_ticks(ax.yaxis, [5, 20, 100, 500])
    ax.set_xlabel(words)
    if label:
        ax.set_ylabel('Observed size', labelpad=1)
    else:
        ax.set_yticklabels([])
    r = k[f'{column}_0.005'] / k['observed_0.005']
    ok, main = (r > .5) & (r < 2), k.data.isin(UNUSED) & (k.arm == 'log loss')
    return dict(cases=len(k), within=int(ok.sum()), without_law=int(r.isna().sum()), median=float(r.median()), main_cases=int(main.sum()), main_within=int(ok[main].sum()), sets=int(k.data.nunique()),
                outside=int(((k[f'{column}_0.005'] > 1700) | (k[f'{column}_0.005'] < 5)).sum()))


@kept
def warned(n=10, alpha=.005, arm='log loss', experiment='census'):
    """Which clear pairs do the calibration rows at home flag as mostly wrong with n examples? They are not told which model is better."""
    k = score.rule(*results((experiment,)), arm)['pairs']
    size = k[f'planned_{alpha}'].copy()
    turned = 0
    for name, g in k[size.isna()].groupby('data'):                                    # no size yet: no reversal, or calibration rows that put the other model ahead
        names, p, _, y, *_ = stages.probabilities(name.split(' in ')[0], arm, 'as trained')
        L = losses.log_loss(p, y)
        for i, r in g.iterrows():
            x = L[:, names.index(r.worse)] - L[:, names.index(r.better)]
            if x.mean() <= 0:
                size[i], turned = law.size(law.reversal(-x), alpha), turned + 1
    flag, bad = size > n, k[f'bad_{n}'].fillna(False).astype(bool)
    return dict(n=n, affected=int(bad.sum()), flagged=int(flag.sum()), found=int((flag & bad).sum()), others=int((~bad).sum()), turned=turned)


def turning_point():
    z, P = saved(), Page(PAGE, 2.24)
    top = P.canvas(z=5)
    d, w, h = (float(z['d_star']), float(z['d_star_recalibrated'])), 1.47, 1.42
    P.title('A', 'As trained', .02, .13)
    one_map(P, .42, .42, w, h, z['fan_trained'], d[0])
    P.title('B', 'Recalibrated', 1.95, .13)
    one_map(P, 1.99, .42, w, h, z['fan_recalibrated'], d[1], label=False)
    sides_key(P, .3, .3, .4)
    x = 2.02
    for words, (_, lw) in zip(('p < .05', 'p < .005'), LEVELS):
        top.plot([x, x + .19], [.3, .3], color=INK, lw=lw, solid_capstyle='butt')
        top.text(x + .23, .304, words, size=8, va='center')
        x += .7
    P.title('C', 'Size law', 3.62, .13)
    P.title('D', 'In advance', 5.33, .13)
    key_row(top, 4.06, .3, [('defaults', AMBER, 'dot'), ('accuracy', PLUM, 'dot'), ('log loss', INK, 'dot')], gap=.12)
    n = sizes(P.axes(4.02, .42, 1.27, h), 'law', 'Computed size')
    m = sizes(P.axes(5.41, .42, 1.27, h), 'planned', 'Planned size', label=False)
    P.save('turning-point')
    tell('turning-point', **n, planned=m, warned=warned(), pair=[str(v) for v in z['pair']], d_star=d[0], d_star_recalibrated=d[1], sizes=z['size'].tolist())


def draw():
    wrong_winner()
    turning_point()


if __name__ == '__main__':
    draw()
