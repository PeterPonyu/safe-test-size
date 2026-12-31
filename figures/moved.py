"""Models that are tested in another state than the one they were trained in: how often the wrong model wins, and what still protects."""
import sys
from pathlib import Path

from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from look import INK, JADE, PAGE, RIGHT, WRONG, Page, Polygon, key_row, log_ticks, soft_grid, tell, width  # noqa: E402
from census import STATES, TASKS, by_size  # noqa: E402
from checks import ALPHA, SIZES  # noqa: E402
from smallsets import data, score, store  # noqa: E402
from smallsets.__main__ import gather  # noqa: E402
from story import warned  # noqa: E402

HEAT = LinearSegmentedColormap.from_list('heat', ['#ffffff', '#f6d5d0', '#ea8d82', '#df6457'])          # black words stay readable on all of it
NONE = '#eef0f2'
DASH = (0, (2.4, 1.6))
TESTS = ('t-test', 'borrowed shape')


def moves(P, x0, y0, s, u, away):
    """One tile per move. Lower left: as trained; upper right: recalibrated at home. Per cent of clear pairs that are mostly wrong at ten examples."""
    a, said = P.canvas(z=2), {}
    share = {v: score.rule(*away, version=v)['by_set'].bad_10 for v in ('as trained', 'recalibrated')}
    top = max(v.max() for v in share.values())
    for i, words in enumerate(TASKS.values()):
        a.text(x0 - .06, y0 + (i + .5) * u, words, size=8, ha='right', va='center')
    for up, words in ((.27, 'trained in'), (.1, 'tested in')):
        a.text(x0 - .06, y0 - up, words, size=8, ha='right', va='center')
    for g, home in enumerate(STATES):
        left = x0 + g * (2 * s + .08)
        a.text(left + s, y0 - .27, STATES[home], size=8, ha='center', va='center')
        a.plot([left + .03, left + 2 * s - .03], [y0 - .19, y0 - .19], color=INK, lw=.6)
        for j, place in enumerate(w for w in STATES if w != home):
            a.text(left + (j + .5) * s, y0 - .1, place.upper(), size=8, ha='center', va='center')
            for i, task in enumerate(TASKS):
                name, x, y = f'{task}-{home} in {task}-{place}', left + j * s, y0 + i * u
                if name not in share['as trained']:
                    continue
                v = [float(share[w][name]) for w in share]
                said[name] = [round(q, 5) for q in v]
                b, c, d, e = (x + .012, y + .012), (x + s - .012, y + .012), (x + s - .012, y + u - .012), (x + .012, y + u - .012)
                for q, corners in zip(v, ([b, d, e], [b, c, d])):
                    a.add_patch(Polygon(corners, fc=NONE if q == 0 else HEAT(q / top), ec='white', lw=.7, zorder=2))
                a.text(x + .3 * s, y + .73 * u, f'{v[0]:.0f}', size=8, ha='center', va='center', zorder=3)
                a.text(x + .7 * s, y + .29 * u, f'{v[1]:.0f}', size=8, ha='center', va='center', zorder=3)
    return said


def sizes(ax, home, away):
    soft_grid(ax)
    said = {}
    for version, color in (('as trained', INK), ('recalibrated', JADE)):
        for where, t, line in (('at home', home, DASH), ('away', away, '-')):
            c = by_size(*t, 'log loss', version)
            said[f'{version}, {where}'] = {int(n): round(float(v), 5) for n, v in c.items()}
            ax.plot(c.index, c, color=color, lw=1.4, ls=line, zorder=3, dash_capstyle='butt')
    ax.set(xscale='log', xlim=(4.6, 420), ylim=(-.6, 28), yticks=[0, 10, 20])
    log_ticks(ax.xaxis, [5, 20, 100])
    ax.set_xlabel('Test examples')
    ax.set_ylabel('Demanding pairs (%)')
    return said


def warning(ax):
    """Demanding pairs that the calibration rows at home point out."""
    said = {}
    for i, (where, experiment) in enumerate((('at home', 'census'), ('away', 'shift'))):
        v = said[where] = warned(experiment=experiment)
        part = 100 * v['found'] / v['affected']
        ax.barh([i], [part], .56, color=RIGHT)
        ax.barh([i], [100 - part], .56, left=[part], color=WRONG)
    ax.set(xlim=(0, 100), ylim=(1.5, -.5), xticks=[0, 50, 100])
    ax.set_yticks([0, 1], list(said))
    ax.tick_params(axis='y', length=0)
    ax.set_xlabel('Pairs (%)')
    return said


def repaired():
    """The two tests with ten examples in the affected pairs that were tested away: every pair, and the averages. -> None until all runs are there"""
    if len(list((store.RESULTS / 'borrowing-away').glob('*.tests.csv'))) < 2 * len(data.UNUSED):
        return None
    pairs = score.rule(gather('shift', 'pairs'), gather('shift', 'counts'))['pairs'][['data', 'worse', 'better', 'case']]
    t = score._where(gather('borrowing-away', 'tests'))
    t = t[(t.alpha == ALPHA) & (t.n == SIZES[0]) & t.test.isin(TESTS)].merge(pairs, on=['data', 'worse', 'better'])
    t = t.assign(wrong=100 * t.wrong / t.draws, right=100 * t.right / t.draws)
    said = {}
    for test, q in t.groupby('test'):
        hit, other = q[q.case], q[~q.case]
        above = hit[hit.wrong > score.NOMINAL]
        said[test] = dict(wrong=hit.wrong.round(4).tolist(), right=hit.right.round(4).tolist(), mean=[float(hit.wrong.mean()), float(hit.right.mean())], mean_other=[float(other.wrong.mean()), float(other.right.mean())],
                          above=len(above), above_texan_insurance=int(above.data.str.startswith('coverage-tx').sum()), largest=float(hit.wrong.max()))
    return said


def draw(ready=repaired):
    home, away = ([gather(x, t) for t in ('pairs', 'counts')] for x in ('census', 'shift'))
    there = [score._where(t) for t in away]
    P = Page(PAGE, 1.98)
    top = P.canvas(z=5)
    P.title('A', 'Every move', .02, .13)
    x = 1.12
    for words, corners in (('as trained', [(0, 0), (0, 1), (1, 1)]), ('recalibrated', [(0, 0), (1, 0), (1, 1)])):
        top.add_patch(Polygon([(x + .1 * a, .05 + .1 * b) for a, b in corners], fc=INK))
        top.text(x + .15, .104, words, size=8, va='center')
        x += .15 + width(words) + .16
    tiles = moves(P, .74, .55, .4, .252, away)
    P.title('B', 'By size', 3.52, .13)
    key_row(top, 3.64, .28, [('as trained', INK, 'dot'), ('recalibrated', JADE, 'dot')], gap=.1)
    key_row(top, 3.64, .42, [('away', INK, '-'), ('at home', INK, DASH)], gap=.1)
    curves = sizes(P.axes(3.94, .55, 1.2, 1.08), home, there)
    P.title('C', 'Flagged at home', 5.3, .13)
    key_row(top, 5.82, .28, [('found', RIGHT, 'bar')])
    key_row(top, 5.82, .42, [('missed', WRONG, 'bar')])
    alarm = warning(P.axes(5.82, .55, .84, 1.08))
    said = ready()                                                                     # borrowed cut-offs in other states: quoted in the text and drawn with all studies in Figure 3
    P.save('moved')
    tell('moved', tiles=tiles, curves=curves, warned=alarm, repaired=said)


if __name__ == '__main__':
    draw()
