"""Two maps of single pairs for the supplement: every pair of census models on every data set, and every pair of networks that outline skin lesions.

python figures/pairs.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
from census import SILENT, STATES, TASKS, results, sides_key, tile  # noqa: E402
from look import GREY_TINT, INK, PAGE, SIDES, Page, Polygon, key_row, width  # noqa: E402
from masks import MIDDLE  # noqa: E402
from smallsets import analyse, data, skin  # noqa: E402
from smallsets.__main__ import gather  # noqa: E402


def census():
    pairs, counts = results()
    s, g, x0, y0 = 1.02, .08, 1.02, .56
    P = Page(PAGE, y0 + 3 * s + 2 * g + .04)
    top = P.canvas(z=5)
    x = sides_key(P, x0, .1, w=.6)
    key_row(top, x + .16, .1, [('undecided', SILENT, 'bar')])
    for k, (words, corners) in enumerate((('as trained', ((0, 0), (0, 1), (1, 1))), ('recalibrated', ((0, 0), (1, 0), (1, 1))))):
        x = (x0, x0 + .82)[k]
        top.add_patch(Polygon([(x + .1 * u, .235 + .1 * v) for u, v in corners], fc=INK, clip_on=False))
        top.text(x + .15, .289, words, size=8, va='center')
    top.plot([x0 + 1.84, x0 + 1.96, x0 + 1.96, x0 + 1.84, x0 + 1.84], [.225, .225, .345, .345, .225], color=INK, lw=.8, ls=(0, (2, 1.5)))
    top.text(x0 + 2.02, .289, 'development data', size=8, va='center')
    for c, t in enumerate(TASKS.values()):
        P.text(x0 + c * (s + g) + s / 2, y0 - .06, t, size=8, ha='center')
    for r, (state, words) in enumerate(STATES.items()):
        P.text(x0 - .1, y0 + r * (s + g) + s / 2, words, size=8, ha='right', va='center')
        for c, task in enumerate(TASKS):
            ax = P.axes(x0 + c * (s + g), y0 + r * (s + g), s, s)
            tile(ax, pairs, counts, f'{task}-{state}')
            if f'{task}-{state}' in data.USED:
                for e in ax.spines.values():
                    e.set(color=INK, lw=.8, ls=(0, (2, 1.5)))
    P.save('census-pairs')


def networks():
    pairs, tests, models = (gather('masks', k) for k in ('pairs', 'tests', 'models'))
    clear = pairs[pairs.z_blocks >= analyse.CLEAR_BLOCKS].set_index(skin.KEY).index
    tests = tests[tests.set_index(skin.KEY).index.isin(clear) & (tests.alpha == .005) & (tests.n == MIDDLE)]
    side, y0 = 2.75, .5
    P = Page(PAGE, y0 + side + .04)
    top = P.canvas(z=5)
    for score, words, left in (('distance', 'Surface distance', 1.62), ('overlap', 'Overlap', 4.22)):
        order = models[models.score == 'distance'].sort_values('loss').model.tolist()
        w = 2.5
        m = np.full((len(order), len(order)), np.nan)
        for test, flip in (('t-test', False), ('Wilcoxon', True)):
            t = tests[(tests.test == test) & (tests.score == score)]
            for a, b, v in zip(t.worse, t.better, analyse.share(t)):
                i, j = sorted((order.index(b), order.index(a)))
                m[(j, i) if flip else (i, j)] = v
        ax = P.axes(left, y0, w, side)
        ax.set_facecolor(GREY_TINT)
        ax.imshow(np.ma.masked_invalid(m), cmap=SIDES, vmin=0, vmax=1, interpolation='nearest', aspect='auto')
        ax.plot([-.5, len(order) - .5], [-.5, len(order) - .5], color='white', lw=1.6)
        ax.set(xticks=[], yticks=[])
        for s in ax.spines.values():
            s.set_visible(False)
        if score == 'distance':
            for k, n in enumerate(order):
                P.text(left - .06, y0 + (k + .5) * side / len(order), n, size=8, ha='right', va='center')
        P.title('A' if score == 'distance' else 'B', words, left, y0 - .08)
    x = key_row(top, 1.62, .1, [('better named', SIDES(0.), 'bar'), ('worse named', SIDES(1.), 'bar'), ('no clear order', GREY_TINT, 'bar')]) + .16
    for words, corners in (('test of the mean', ((0, 0), (1, 0), (1, 1))), ('test of ranks', ((0, 0), (0, 1), (1, 1)))):
        top.add_patch(Polygon([(x + .1 * u, .05 + .1 * v) for u, v in corners], fc=INK, clip_on=False))
        top.text(x + .15, .104, words, size=8, va='center')
        x += .15 + width(words) + .16
    P.save('network-pairs')


if __name__ == '__main__':
    census()
    networks()
