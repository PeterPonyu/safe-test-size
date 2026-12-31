"""Four figures of the article, 14 cm wide. Their pages are laid out 4.49 units wide, and a unit is 1.23 inches on paper; letters keep their 8 pt. `objects.py` and `wide.py` draw the others. Each figure makes one point, and no point is made twice.

opening    how ten examples can favour the surer model, and how a larger test set settles it
sizes      the formula: at work on one pair, and for every affected pair of all studies, from the test examples and from calibration examples alone
studies    all studies side by side: which pairs need more examples, and the safe size in examples and in mistakes
mistakes   the chart: affected pairs and public test sets, by mistakes; the ratio that sets the number; two rules for practice

python figures/article.py [NAME ...]        the numbers of the text and the captions come from the programs of the single figures, whose json files `recheck.py` works out again
Output: drawn/article
"""
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.transforms import Affine2D

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import look  # noqa: E402
from look import AMBER, GREY, GREY_TINT, INK, JADE, PLUM, RIGHT, SIDES, SOFT, TEAL, WRONG, Page, Polygon, key_row, log_ticks, tell, width  # noqa: E402
from smallsets import analyse, campaigns, images, limit, mistakes, more, skin, store  # noqa: E402
from smallsets.__main__ import decisive, gather  # noqa: E402

W, DASH = 4.49, (0, (1.6, 1.2))
SCALE = 14 / 2.54 / W                                                                # inches on paper of one unit
BAND = '#e4e7ea'
NAMES = {'failures': 'Failure records', 'flu-old': 'Flu, old challenge', 'shift': 'Census, other states', 'census': 'Census data', 'photos': 'Ordinary photographs', 'tables': 'Public tables', 'campaigns': 'Banner views', 'masks': 'Skin images', 'chat': 'Exams, instruct models',
         'series': 'Competition series', 'forecasters': 'Real events', 'questions': 'Exams, base models', 'photos-hard': 'Hard photographs', 'flu-new': 'Flu, new challenge'}                       # the names of Table 1


def page(height):
    look.UNIT = SCALE
    P = Page(W, height)
    P.fig.set_size_inches(W * SCALE, height * SCALE)
    return P, P.canvas(z=5)


def save(P, name):
    for p in P.problems():
        print(f'  {name}: {p}')
    here = look.OUT / 'article'
    here.mkdir(parents=True, exist_ok=True)
    P.fig.savefig(here / f'{name}.pdf', dpi=600, metadata={'CreationDate': None, 'Producer': None, 'Creator': None})
    look.plt.close(P.fig)
    if other := [f for f in look.fonts(here / f'{name}.pdf') if not f.startswith(look.FACE)]:
        raise SystemExit(f'{name}: set in {", ".join(other)} as well as {look.FACE}')
    print(name, 'drawn')


# ------------------------------------------------------------------------------------------------ figures whose panels are moved from a wide page
def rain_row(y, new, hundred=False):
    """Days, verdict and share of one row of panel A of Figure 1, side by side instead of below each other. y: top of the days in the wide figure; new: on the narrow page"""
    share, end = (.34, .56) if hundred else (.275, .34)                                # where the share stands below y, and where the row ends
    verdict = .135 if hundred else .07                                                 # middle of the verdict
    return [((0, y - .06, 1.52, y + end), (1.38, new - .06)), ((1.52, y - .06, 2.45, y + share - .06), (2.94, new - .06)), ((1.52, y + share - .06, 2.45, y + end), (3.69, new + verdict - .06))]


# a part is a rectangle of the wide figure in inches (x0, y0, x1, y1) and the place of its upper left corner on this page, with factors for the width and the height of the axes in it
MOVED = {
    'opening': ('wrong-winner', 4.6, [((0, 0, 2.45, .2), (-.02, 0)), ((0, .2, 1.16, .8), (-.02, .2)), ((1.16, .2, 2.45, .8), (-.04, .76)), *rain_row(.94, .3), *rain_row(1.48, .78), *rain_row(2.0, 1.24, True), ((2.45, 0, 6.75, 2.72), (-.06, 1.88, 1.05))]),
}


def rearrange(P, height, parts):
    """Moves everything drawn on the page to its new place and gives the page its new size. Words keep their size."""
    fig = P.fig
    fig.canvas.draw()
    r, old = fig.canvas.get_renderer(), P.h

    def part(box, what):
        x, y = (box.x0 + box.x1) / 2 / fig.dpi, old - (box.y0 + box.y1) / 2 / fig.dpi
        for (x0, y0, x1, y1), to in parts:
            if x0 <= x < x1 and y0 <= y < y1:
                X, Y, sx, sy = (*to, 1, 1)[:4] if len(to) != 3 else (*to, 1)
                return Affine2D().translate(-x0, -y0).scale(sx, sy).translate(X, Y)
        raise SystemExit(f'no part of the figure holds {what} at {x:.2f}, {y:.2f}')

    axes, sheets, texts = [], [], []
    for ax in fig.axes:
        b = ax.get_position()
        if b.width > .99 and b.height > .99:                                            # a sheet over the whole page: its drawings move one by one
            sheets.append((ax, [(a, part(a.get_window_extent(r), a)) for a in (*ax.lines, *ax.patches, *ax.texts, *ax.collections)]))
        else:
            q = [b.x0 * P.w, (1 - b.y1) * old, b.x1 * P.w, (1 - b.y0) * old]
            (l, t), (e, d) = part(ax.get_window_extent(r), ax).transform([q[:2], q[2:]])
            axes.append((ax, [l / W, 1 - d / height, (e - l) / W, (d - t) / height]))
    for t in fig.texts:
        x, y = t.get_position()
        (x, y), = part(t.get_window_extent(r), t.get_text()).transform([(x * P.w, (1 - y) * old)])
        texts.append((t, (x / W, 1 - y / height)))
    fig.set_size_inches(W * SCALE, height * SCALE)
    P.w, P.h = W, height
    for ax, place in axes:
        ax.set_position(place)
    for t, place in texts:
        t.set_position(place)
    for ax, kids in sheets:
        ax.set(xlim=(0, W), ylim=(height, 0))
        for a, move in kids:
            a.set_transform(move + ax.transData)


def moved(name):
    """Draws the wide figure and moves its panels. The numbers it writes down must be those of the wide figure."""
    import story
    wide, height, parts = MOVED[name]
    keep, here = Page.save, []
    old, look.UNIT = look.NUMBERS, 1.
    Page.save = lambda P, _: here.append(P)
    with tempfile.TemporaryDirectory() as d:
        look.NUMBERS = Path(d)
        try:
            {'opening': story.wrong_winner}[name]()
            if json.loads((Path(d) / f'{wide}.json').read_text()) != json.loads((old / f'{wide}.json').read_text()):
                print(f'  {name}: OTHER NUMBERS than those of the wide figure')
        finally:
            Page.save, look.NUMBERS = keep, old
    for ax in here[0].fig.axes:                                                          # the two sides have one name in all figures
        ax.set_xlabel({'Wrong (%)': 'Worse (%)', 'Right (%)': 'Better (%)'}.get(ax.get_xlabel(), ax.get_xlabel()))
    rearrange(here[0], height, parts)
    save(here[0], name)


# ------------------------------------------------------------------------------------------------ 2: the formula
def sizes():
    from beyond import cases
    from census import sides_key
    from story import LEVELS, one_map, saved
    z, (P, top) = saved(), page(4.32)
    d, w, h = (float(z['d_star']), float(z['d_star_recalibrated'])), 1.86, 1.36
    P.title('A', 'As trained', 0, .13)
    one_map(P, .41, .42, w, h, z['fan_trained'], d[0])
    P.title('B', 'Recalibrated', 2.44, .13)
    one_map(P, 2.55, .42, w, h, z['fan_recalibrated'], d[1], label=False)
    sides_key(P, .41, .3, .4)
    x = 2.55
    for words, (_, lw) in zip(('p < .05', 'p < .005'), LEVELS):
        top.plot([x, x + .19], [.3, .3], color=INK, lw=lw, solid_capstyle='butt')
        top.text(x + .23, .304, words, size=8, va='center')
        x += .7
    k = {n: cases(n)[0] for n in NAMES}
    told, y = {}, 2.57
    P.title('C', 'After the test', 0, 2.26)
    P.title('D', 'Before the test', 2.44, 2.26)
    key_row(top, .41, 2.43, [('calibration and test from one source', PLUM, 'dot'), ('other states', AMBER, 'dot'), ('within a factor of two', '#dfe3e6', 'tint')])
    for i, (column, words) in enumerate((('law', 'Size computed from test examples'), ('planned', 'Size computed from calibration'))):
        ax = P.axes((.41, 2.55)[i], y, w, h)
        ax.fill_between([4, 2000], [2, 1000], [8, 4000], color='#eef0f2', lw=0, zorder=0)
        ax.plot([4, 2000], [4, 2000], color=INK, lw=.7, zorder=1)
        for home in (True, False):                                                       # the models of `shift` were calibrated in another state
            v = pd.concat([q[[f'{column}_0.005', 'observed_0.005']] for n, q in k.items() if (n != 'shift') == home and (column == 'law' or not n.startswith('flu'))])          # flu: scores alone are published, without calibration examples
            r = v[f'{column}_0.005'] / v['observed_0.005']
            told[f'{column} {"home" if home else "away"}'] = dict(pairs=len(v), within=int(((r > .5) & (r < 2)).sum()), without=int(v[f'{column}_0.005'].isna().sum()))
            ax.plot(v[f'{column}_0.005'], v['observed_0.005'], 'o', ms=2.9, color=PLUM if home else AMBER, mec='white', mew=.3, alpha=.85, zorder=2 if home else 3)
        ax.set(xscale='log', yscale='log', xlim=(5, 1700), ylim=(5, 1700))
        log_ticks(ax.xaxis, [5, 20, 100, 500])
        log_ticks(ax.yaxis, [5, 20, 100, 500])
        ax.set_xlabel(words)
        if i:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel('Size observed (examples)', labelpad=1)
    save(P, 'sizes')
    told['studies'] = {n: dict(pairs=len(q), **{c: int((q[f'{c}_0.005'] / q['observed_0.005']).between(.5, 2, inclusive='neither').sum()) for c in ('law', 'planned') if c == 'law' or not n.startswith('flu')}) for n, q in k.items()}
    tell('sizes', **told)


# ------------------------------------------------------------------------------------------------ 3: all studies
def studies(row=.235):
    v = json.loads((look.NUMBERS / 'overview.json').read_text())
    size = json.loads((store.RESULTS / 'figures/sizes.json').read_text())
    order, dots = [n for n in v if n != 'sizes'], (2.8, 4.1, 5.6)
    order = sorted(order, key=lambda n: -v[n]['bad'][0] if n != 'flu-old' else -99)
    K, y = len(order), .59
    h = K * row
    P, top = page(y + h + .36)

    def panel(x, w, letter='', words='', at=0):
        if letter:
            P.title(letter, words, at, .13)
        ax = P.axes(x, y, w, h)
        for k in range(0, K, 2):
            ax.axhspan(k - .5, k + .5, color='#f6f7f8', lw=0, zorder=0)
        ax.set(ylim=(K - .5, -.5), yticks=[])
        ax.spines['left'].set_visible(False)
        return ax

    for k, n in enumerate(order):
        P.text(0, y + (k + .5) * row, NAMES[n], size=8, va='center')
    ax = panel(1.24, 1.36, 'A', 'Need more', 1.21)
    key_row(top, 1.24, .3, [('as trained', WRONG, 'dot'), ('recalibrated', '#7fc3aa', 'dot')], gap=.12)
    x = 1.24
    for z, m in zip(dots, analyse.SMALL):
        words = f'{m} examples' if m == 10 else str(m)
        top.plot([x + .035], [.45], 'o', ms=z, color=SOFT, mew=0)
        top.text(x + .1, .454, words, size=8, va='center')
        x += .1 + width(words) + .12
    for k, n in enumerate(order):
        for values, dy, color in ((v[n]['again'], .2, '#7fc3aa'), (v[n]['bad'], -.14, WRONG)):
            if values:
                ax.plot(values, [k + dy] * 3, color=color, lw=1.1, zorder=3)
                for q, z in zip(values, dots):
                    ax.plot([q], [k + dy], 'o', ms=z, color=color, mec='white', mew=.4, zorder=4, clip_on=False)
    ax.set(xlim=(-1, 25), xticks=[0, 10, 20], xlabel='Pairs (%)')
    ax = panel(2.82, 1.6, 'B', 'Safe size', 2.79)
    key_row(top, 2.82, .3, [('in examples', GREY, 'dot'), ('in mistakes', PLUM, 'dot')], gap=.12)
    for k, n in enumerate(order):
        for key, dy, color in (('0.005', -.16, GREY), ('mistakes 0.005', .18, PLUM)):
            if key in size[n]:
                lo, mid, hi = size[n][key]
                dy = dy if 'mistakes 0.005' in size[n] else 0
                ax.plot([lo, hi], [k + dy] * 2, color=color, lw=1.6, alpha=.55, zorder=2)
                ax.plot([mid], [k + dy], 'o', ms=4.6, color=color, mec='white', mew=.4, zorder=3)
    ax.set(xscale='log', xlim=(1.8, 1500), xlabel='Number')
    log_ticks(ax.xaxis, [3, 10, 30, 100, 1000])
    save(P, 'studies')


# ------------------------------------------------------------------------------------------------ 4: mistakes
FIELDS = (('failures', 'failure records', TEAL, 'X', 13), ('tables', 'public tables', PLUM, 'o', 8), ('census', 'census', AMBER, 'o', 8), ('photos', 'photographs', GREY, 'o', 8), ('chat', 'exam questions', JADE, '^', 11), ('campaigns', 'banner views', INK, 'D', 13))


def chart():
    from mistakes import STEPS, study
    got = {n: study(n) for n, *_ in FIELDS}
    P, top = page(4.66)
    P.title('A', 'The chart', 0, .13)
    t = pd.read_csv(Path(__file__).with_name('published') / 'benchmarks.tsv', sep='\t')
    t['error'] = 1 - t.second / 100
    t['few'] = t.error * t.test < mistakes.SAFE
    lo, hi = mistakes.halves(.005)
    square = dict(marker='s', ms=3.8, mec=INK, mew=.7)
    marks = [(words, color, dict(marker=mark, ms=4.2 if mark != 'D' else 3.6, color=color, mew=0)) for _, words, color, mark, _ in FIELDS]
    for y, some in ((.1, marks[:4]), (.24, [*marks[4:], ('public image test sets', INK, square | dict(mfc='white'))]), (.38, [(', '.join(t[t.few].sort_values('test').name), INK, square | dict(mfc=INK))]),
                    (.52, [(f'{mistakes.SAFE} mistakes', INK, (0, (1, 1.6))), (f'{math.sqrt(lo * hi):.0f} mistakes', INK, (0, (3, 2))), ('half to twice', BAND, 'tint')])):
        key_row(top, .95, y, some, gap=.12)
    a, b = 3.88, 2.07
    ax = P.axes(.56, .66, a, b)
    x = np.geomspace(.0003, 1, 60)
    ax.fill_between(x, lo / x, hi / x, color=BAND, lw=0, zorder=0)
    ax.plot(x, math.sqrt(lo * hi) / x, color=INK, lw=.7, ls=(0, (3, 2)), zorder=1)
    ax.plot(x, mistakes.SAFE / x, color=INK, lw=.7, ls=(0, (1, 1.6)), zorder=1)
    for n, _, color, mark, s in FIELDS:
        h = got[n][0]
        h = h[h.case & np.isfinite(h['observed_0.005'])]
        ax.scatter(h.mistakes, h['observed_0.005'], s=s, marker=mark, color=color, alpha=.75 if mark == 'o' else .95, lw=.25, ec='white', zorder=3 if mark == 'o' else 4)
    for few, g in t.groupby('few'):
        ax.plot(g.error, g.test, 's', ms=3.8, mfc=INK if few else 'white', mec=INK, mew=.7, zorder=5)
    ax.set(xscale='log', yscale='log', xlim=(.85, .0005), ylim=(4, 120_000), xlabel='Mistakes of the worse model (% of examples)', ylabel='Test examples')
    log_ticks(ax.yaxis, [10, 100, 1000, 10_000])
    ax.set_xticks([.5, .2, .1, .05, .02, .01, .005, .002, .001], ['50', '20', '10', '5', '2', '1', '0.5', '0.2', '0.1'])
    ax.minorticks_off()

    y, w, h = 3.36, 1.02, .92
    P.title('B', 'One ratio', 0, 3.23)
    ax = P.axes(.41, y, w, h)
    r = pd.read_csv(store.RESULTS / 'figures/ratio.csv').set_index(['study', *mistakes.PAIR])
    grid = 1 + np.geomspace(.05, 60, 500)                                              # the axis shows the ratio, spaced by how far it lies above 1
    line = np.array([limit.mistakes(q, .005) for q in grid])
    ax.fill_between(grid - 1, line / 2, 2 * line, color=BAND, lw=0, zorder=0)
    ax.plot(grid - 1, line, color=INK, lw=1, zorder=4)
    for n, _, color, mark, s in FIELDS:
        k = got[n][0]
        k = k[k.case]
        t = r.loc[n].reindex(k.index)
        told, seen = np.array([limit.mistakes(q, .005) for q in t.ratio]), (k['observed_0.005'] * k.mistakes).to_numpy(float)
        f = np.isfinite(told) & np.isfinite(seen)
        ax.scatter(t.ratio[f] - 1, seen[f], s=.7 * s, marker=mark, color=color, alpha=.75 if mark == 'o' else .95, lw=.2, ec='white', zorder=3, clip_on=False)
    ax.set(xscale='log', yscale='log', xlim=(.05, 60), ylim=(1, 100))
    log_ticks(ax.yaxis, [1, 10, 100])
    ax.set_xticks([.1, 1, 9], ['1.1', '2', '10'])
    ax.minorticks_off()
    ax.set_xlabel('Ratio of Eq. (5)')
    ax.set_ylabel('Safe size (mistakes)', labelpad=0)

    P.title('C', 'Thirty suffice', 1.6, 3.23)
    ax = P.axes(1.95, y, w, h)
    ax.axvline(mistakes.SAFE, color=INK, lw=.7, ls=(0, (3, 2)))
    for n, _, color, mark, _ in FIELDS:
        k, c, _ = got[n]
        q = c.groupby(np.digitize(c.held, STEPS))['bad'].agg(['mean', 'size'])
        q = q[(q.index > 0) & (q.index < len(STEPS)) & (q['size'] >= max(20, .1 * len(k)))]                       # a bin with few pairs says nothing
        ax.plot(np.sqrt(STEPS[q.index - 1] * STEPS[q.index]), 100 * q['mean'], color=color, lw=1.1, marker=mark, ms=2.4 if mark == 'o' else 2.8, mew=0, clip_on=False)
    ax.set(xscale='log', xlim=(1, 64), ylim=(0, None), yticks=[0, 10, 20], xlabel='Mistakes in the test')
    ax.set_ylabel('Need more (%)', labelpad=1)
    log_ticks(ax.xaxis, [1, 3, 10, 30])

    P.title('D', 'Three suffice', 3.1, 3.23)
    ax = P.axes(3.43, y, w, h)
    ax.axhline(mistakes.NOMINAL, color=INK, lw=.7, ls=(0, (3, 2)))
    for n, _, color, mark, _ in FIELDS:
        t = got[n][2]
        t = t[(t.alpha == .05) & t.case]
        m = t.assign(wrong=100 * t.wrong / t.draws).groupby(['least', 'size']).wrong.mean().unstack('size')
        worst = m[list(campaigns.REPAIRED if n == 'campaigns' else (10, 20, 50))].max(axis=1)
        ax.plot(range(6), worst.loc[:5], color=color, lw=1.1, marker=mark, ms=3 if mark == 'o' else 3.2, mew=0, clip_on=False, zorder=3)
    ax.set(xlim=(-.2, 5.2), ylim=(0, None), xticks=[0, 1, 3, 5], yticks=[0, 4, 8])
    ax.set_xlabel("Winner's mistakes")
    ax.set_ylabel('Worse wins (%)', labelpad=1)
    save(P, 'mistakes')


DRAW = {'opening': lambda: moved('opening'), 'sizes': sizes, 'studies': studies, 'mistakes': chart}

if __name__ == '__main__':
    for name in sys.argv[1:] or DRAW:
        DRAW[name]()
