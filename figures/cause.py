"""Why the worse model wins: it promises the smaller loss, and making a model surer of itself is enough to bring the wrong winner about."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kept import kept  # noqa: E402
from look import RIGHT_TINT, SOFT, WRONG, WRONG_TINT, Page, key_row, log_ticks, soft_grid, tell, width  # noqa: E402
from checks import DOTS, RAMP, SIZES, bad, pick  # noqa: E402
from smallsets import data, promise, store  # noqa: E402
from smallsets.__main__ import gather  # noqa: E402

promise.losses = kept(promise.losses)                                                # the promised losses are saved with the figures

def apart(y, least):
    """Moves label positions as little as needed so that neighbours keep a distance."""
    order, y = np.argsort(y), np.array(y, float)
    for _ in range(400):
        for a, b in zip(order, order[1:]):
            short = least - (y[b] - y[a])
            if short > 1e-6:
                y[a] -= short / 2
                y[b] += short / 2
    return y


def story(k):
    """The pairs of one data set whose order differs between the promised and the real loss"""
    name = str(np.load(store.RESULTS / 'figures/story.npz')['pair'][0])
    q, crossing = k[(k.data == name) & k.case], k[(k.data == name) & (k.promised_worse < k.promised_better)]
    return dict(data=name, false_winners=sorted(set(q.worse)), beaten=sorted(set(q.better)), affected=len(q), crossing=len(crossing), crossing_affected=int(crossing.case.sum()))


def pairs_panel(P, x, y, w, h, k):
    """Every clear pair of the test data sets: difference in promised against difference in real loss."""
    ax, promised, real = P.axes(x, y, w, h), k.promised_worse - k.promised_better, k.real_worse - k.real_better
    ax.axvspan(-.2, 0, color=WRONG_TINT, lw=0, zorder=0)
    ax.axvspan(0, .34, color=RIGHT_TINT, lw=0, alpha=.55, zorder=0)
    for group, color, z in ((~k.case, '#8f98a1', 2), (k.case, WRONG, 3)):
        ax.plot(promised[group], real[group], 'o', ms=3, color=color, mec='white', mew=.35, zorder=z)
    ax.set(xlim=(-.2, .34), yscale='log', ylim=(.0027, .4), xticks=[-.1, 0, .1, .2, .3])
    log_ticks(ax.yaxis, [.01, .1])
    ax.set_xlabel('Promised, worse – better')
    ax.set_ylabel('Real, worse – better')
    a, n, b, m = promise.found(k)
    return dict(affected=n, affected_promising_less=a, others=m, others_promising_less=b)


def surer_panel(P, x, y, w, h):
    """Recalibrated models against copies made surer or less sure of themselves; every data set counts once."""
    p, c = gather('slopes', 'pairs'), gather('slopes', 'counts')
    s = {v: bad(pick(p, slope=v), pick(c, slope=v)) for v in sorted(p.slope.unique())}
    ax = P.axes(x, y, w, h)
    soft_grid(ax)
    ax.axvspan(.22, 1, color=WRONG_TINT, lw=0, zorder=0)
    for i in range(len(SIZES)):
        ax.plot(list(s), [v[0][i] for v in s.values()], color=RAMP[i], lw=1.3, marker='o', ms=DOTS[i], mec='white', mew=.35, zorder=3)
    ax.set(xscale='log', xlim=(.22, 2.3), ylim=(0, None), yticks=[0, 20, 40, 60, 80])
    log_ticks(ax.xaxis, [.25, .5, 1, 2])
    ax.set_xlabel('Calibration slope')
    ax.set_ylabel('Demanding pairs (%)')
    return {f'{v:g}': [round(float(q), 5) for q in r[0]] + [r[1], r[2]] for v, r in s.items()}


def away():
    """Which model promises itself the smaller loss, in the other states. -> None as long as not every model was tested in the other states"""
    if len(list((store.RESULTS / 'shift').glob('*.counts.csv'))) < len(data.UNUSED):
        return None
    a, n, b, m = promise.found(promise.table(gather('shift', 'pairs'), gather('shift', 'counts')))
    return dict(affected=n, affected_promising_less=a, others=m, others_promising_less=b, holds=bool(n and m and 100 * a / n >= promise.MOST and 100 * b / m <= promise.FEW))


def draw():
    k = promise.table(gather('census', 'pairs'), gather('census', 'counts'))
    P = Page(4.9, 2.1)
    top, y, h = P.canvas(z=5), .56, 1.16
    P.title('A', 'All pairs', .02, .13)
    every = pairs_panel(P, .46, y, 1.85, h, k)
    zero = .46 + 1.85 * .2 / .54
    key_row(top, .46, .3, [('demanding', WRONG, 'dot'), ('other', '#8f98a1', 'dot')])
    top.text(zero - .07, .45, 'worse promises less', size=8, ha='right', va='center')
    top.text(zero + .07, .45, 'better promises less', size=8, ha='left', va='center')
    P.title('B', 'Made surer', 2.72, .13)
    slopes = surer_panel(P, 3.16, y, 1.7, h)
    x = 3.16
    for z, m in zip(DOTS, SIZES):
        top.plot([x + .03], [.3], 'o', ms=z, color=SOFT, mew=0)
        word = f'{m} examples' if m == SIZES[0] else f'{m}'
        top.text(x + .1, .304, word, size=8, va='center')
        x += .17 + width(word) + .05
    one = 3.16 + 1.7 * np.log(1 / .22) / np.log(2.3 / .22)
    top.text(one - .07, .45, 'too sure', size=8, ha='right', va='center')
    top.text(one + .07, .45, 'less sure', size=8, ha='left', va='center')
    P.save('cause')
    tell('cause', story=story(k), pairs=every, slopes=slopes, away=away())


if __name__ == '__main__':
    draw()
