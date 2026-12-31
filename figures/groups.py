"""Units that are tested in groups of ten or fifty from one county, fleet or stretch of time.

A  the safe size with groups against the safe size with single units, one mark for each demanding pair of the failure records
B  wrong leaders at the tenth and at the thirtieth failure, one line for each table and the mean

python figures/groups.py          reads results/groups
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import look  # noqa: E402,F401
from look import AMBER, PLUM, SOFT, TEAL, Page, key_row, log_ticks, tell  # noqa: E402
from smallsets import store  # noqa: E402

KEY, MARK, STOP = ['data', 'worse', 'better'], {10: TEAL, 50: AMBER}, {10: PLUM, 30: TEAL}


def read(kind):
    return pd.concat([pd.read_csv(f) for f in sorted((store.RESULTS / 'groups').glob(f'*.{kind}.csv'))], ignore_index=True)


def compared(t):
    """-> {units in a group: table with the two sizes of every pair whose size with single units can be tested in such groups}"""
    one, out = t[t.group == 1].set_index(KEY), {}
    for m in MARK:
        q = t[t.group == m].set_index(KEY)
        out[m] = pd.DataFrame(dict(one=one.safe, groups=q.safe))[one.safe >= q.smallest]
    return out


def draw(W=4.49):
    P = Page(W, 1.95)
    top, y, h = P.canvas(z=5), .45, 1.1
    t, lead = read('sizes'), read('leaders')
    P.title('A', 'Same size', 0, .13)
    ax = P.axes(.52, y, 1.3, h)
    x = np.array([40, 4000])
    ax.fill_between(x, x / 1.25, x * 1.25, color='#eef0f2', lw=0, zorder=0)
    ax.plot(x, x, color=SOFT, lw=.6, zorder=1)
    said, c = {}, compared(t)
    for m, color in MARK.items():
        q = c[m]
        ax.plot(q.one, q.groups, 'o', ms=4.2, mfc=color, mec='white', mew=.5, zorder=3, clip_on=False)
        r = (q.groups / q.one).dropna()
        said[m] = dict(pairs=len(q), sizes=len(r), least=float(r.min()), middle=float(r.median()), most=float(r.max()), smallest=int(t[t.group == m].smallest.max()))
    ax.set(xscale='log', yscale='log', xlim=(40, 4000), ylim=(40, 4000))
    for axis in (ax.xaxis, ax.yaxis):
        log_ticks(axis, [100, 1000])
    ax.set_xlabel('Safe size, single units')
    ax.set_ylabel('Safe size, groups')
    key_row(top, .52, .3, [('tens', TEAL, 'dot'), ('fifties', AMBER, 'dot')])
    P.title('B', 'Wrong leaders', 2.3, .13)
    ax = P.axes(2.74, y, 1.68, h)
    mean = {}
    for k, color in STOP.items():
        v = lead[lead.failure == k].groupby(['group', 'data']).ahead.mean().unstack('data')
        ax.plot(v.index, v, color=color, lw=.5, alpha=.4, zorder=2)
        ax.plot(v.index, v.mean(axis=1), 'o-', color=color, lw=1.6, ms=4, mec='white', mew=.5, zorder=4, clip_on=False)
        mean[k] = {int(g): float(q) for g, q in v.mean(axis=1).items()}
    key_row(top, 2.74, .3, [(f'{k}th failure', c, 'dot') for k, c in STOP.items()], gap=.12)
    ax.set(xscale='log', xlim=(.85, 60), ylim=(0, 40), yticks=[0, 20, 40])
    ax.set_xticks([1, 10, 50], ['1', '10', '50'])
    ax.minorticks_off()
    ax.set_xlabel('Units in a group')
    ax.set_ylabel('Wrong leader (%)')
    P.save('groups')
    alike = t.drop_duplicates(KEY).alike
    tell('groups', sizes=said, leaders=mean, tables=int(lead.data.nunique()), clear=int(len(lead.drop_duplicates(KEY))), alike=dict(least=float(alike.min()), middle=float(alike.median()), most=float(alike.max()), pairs=len(alike)))


if __name__ == '__main__':
    draw()
