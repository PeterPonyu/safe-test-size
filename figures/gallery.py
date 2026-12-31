"""Every affected pair as its own small map: test-set size across, observed difference up, red where that difference names the worse model."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from census import SHORT, TASKS, sides_key  # noqa: E402
from look import INK, PAGE, SIDES, Page, log_ticks, tell  # noqa: E402
from smallsets import resample, store  # noqa: E402

ACROSS = 7
NAMES = {**SHORT, 'neural net': 'net', 'nearest neighbours': 'kNN', 'naive Bayes': 'Bayes'}                # short enough for a map's width


def where(name):
    if name.startswith('air-'):
        return f'Beijing {int(name[4:]) + 1}'
    task, state = name.split('-')
    return f'{TASKS[task]} {state.upper()}'


def key(P, x, y, h):
    """How to read a map, in the empty corner of the last row."""
    top = P.canvas(z=5)
    sides_key(P, x, y + .02)
    for k, (words, lw, ls) in enumerate((('p < .05', .5, '-'), ('p < .005', 1.2, '-'), ('d*', .7, (0, (4, 2))))):
        top.plot([x + .98 * k, x + .98 * k + .26], [y + .26, y + .26], color=INK, lw=lw, ls=ls, solid_capstyle='butt')
        top.text(x + .98 * k + .32, y + .264, words, size=8, va='center')
    P.text(x, y + .47, 'Across: test examples. Up: observed difference (SD).', size=8, va='center')


def draw():
    z = np.load(store.RESULTS / 'figures' / 'gallery.npz')
    pairs, maps, n, e = z['pairs'], z['maps'], z['sizes'], z['edges']
    down = -(-len(pairs) // ACROSS)
    w, h, gx, gy, x0, y0 = .855, .5, .07, .375, .27, .56
    P = Page(PAGE, y0 + down * (h + gy) - gy + .22)
    P.title('', 'Demanding pairs', .02, .13)
    edges = np.r_[n[0] - .5, np.sqrt(n[1:] * n[:-1]), n[-1] * 1.04]
    m = np.geomspace(4, 1280, 120)
    curves = [[resample.cutoffs(v, (a,))[0] / v ** .5 for v in m] for a in (.05, .005)]
    for k, ((data, worse, better), counts) in enumerate(zip(pairs, maps)):
        r, c = divmod(k, ACROSS)
        x, y = x0 + c * (w + gx), y0 + r * (h + gy)
        ax = P.axes(x, y, w, h)
        wrong, right = counts[:, 0, 1:-1].astype(float), counts[:, 1, 1:-1].astype(float)
        total = wrong + right
        ax.pcolormesh(edges, e, np.where(total >= 40, wrong / np.maximum(total, 1), np.nan).T, cmap=SIDES, vmin=0, vmax=1, rasterized=True, lw=0)
        for v, lw in zip(curves, (.4, .9)):
            ax.plot(m, v, color=INK, lw=lw)
        if np.isfinite(z['d_star'][k]):
            ax.axhline(z['d_star'][k], color=INK, lw=.5, ls=(0, (4, 2)))
        ax.set(xscale='log', yscale='log', xlim=(edges[0], 1280), ylim=(.07, 5.5))
        log_ticks(ax.xaxis, [10, 100])
        log_ticks(ax.yaxis, [.1, 1])
        if c:
            ax.set_yticklabels([])
        if k + ACROSS < len(pairs):
            ax.set_xticklabels([])
        P.text(x + w / 2, y - .16, where(data), size=8, ha='center')
        P.text(x + w / 2, y - .045, f'{NAMES[worse]} / {NAMES[better]}', size=8, ha='center')
    key(P, x0 + (len(pairs) % ACROSS + .75) * (w + gx), y0 + (down - 1) * (h + gy), h)
    P.save('gallery')
    tell('gallery', pairs=len(pairs), smallest=float(np.nanmin(z['size'])), largest=float(np.nanmax(z['size'])), sizes=[round(float(v), 1) for v in z['size']])


if __name__ == '__main__':
    draw()
