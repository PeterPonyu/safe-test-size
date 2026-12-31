"""What is compared and on what: every unit of four failure records, five other kinds of test data, and one comparison of two models for bridges, ended after 200 bridges and at the tenth failure.

python figures/objects.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
from look import AMBER, GREY, INK, JADE, PALE, PLUM, RIGHT, RIGHT_TINT, RULE, WRONG, WRONG_TINT, Page, Polygon, key_row, mpl, tell, width  # noqa: E402

from smallsets import data, failures, fetch, losses, more, stages, store  # noqa: E402
from wide import save  # noqa: E402

WIDTH = 6.3                                                                                 # the text width of the article, 16 cm
EXTERNAL = fetch.DATA
PAIR, TABLE, STOP, FAILURES = ('neural net', 'logistic regression'), 'bridges Texas', 200, 10
FLU = ('CU-ensemble', 'CMU-TimeSeries')


def units(name):
    """-> the recorded columns and the failure of every unit of a table"""
    z = np.load(failures.HOME / failures.listed()[name]['file'], allow_pickle=False)
    return {str(n): z['X'][:, k].astype(float) for k, n in enumerate(z['names'])}, z['y'].astype(bool)


def record(P, name, x, y, w, h):
    """Every unit of a table as a fine dot, placed by two things that are on record for it; the failed ones in purple. -> one failure in so many units, units"""
    c, f = units(name)
    rng = np.random.default_rng(11)
    shake = lambda: rng.uniform(-.42, .42, len(f))                                             # noqa: E731
    ax = P.axes(x, y, w, h)
    if name == 'bridges Texas':
        a, b = c['YEAR_BUILT_027'] + shake(), np.log10(np.maximum(c['STRUCTURE_LEN_MT_049'], 1) * np.exp(.04 * shake()))
        ax.set(xlim=(1918, 2025), ylim=(.72, 3.6), xticks=[1920, 1970, 2020], yticks=[1, 2, 3], xlabel='year built', ylabel='length (m)')
        ax.set_yticklabels(['10', '100', '1,000'])
        size = .9
    elif name == 'water Uganda':
        a, b = c['install_year'] + shake(), c['distance_to_town'] / 1e3
        ax.set(xlim=(1970, 2025), ylim=(0, 45), xticks=[1980, 2000, 2020], yticks=[0, 20, 40], xlabel='year installed', ylabel='way to a town (km)')
        size = .3
    else:
        day = pd.to_datetime(pd.read_csv(failures.HOME.parent / 'raw/collisions-2023.csv', usecols=['date']).date, format='%d/%m/%Y').dt.dayofweek.to_numpy()     # Monday: 0
        assert len(day) == len(f) and len(set(zip(day, c['day_of_week']))) == 7                # the table holds the days as codes
        a, b = c['hour'] + .5 + shake(), day + shake()
        ax.set(xlim=(0, 24), ylim=(6.55, -.55), xticks=[0, 8, 16, 24], yticks=range(7), xlabel='hour of the day')
        ax.set_yticklabels(['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'])
        size = .14
    ax.scatter(a[~f], b[~f], s=.16, c='#8f9ca7', lw=0, alpha=.5, zorder=1, rasterized=True)
    ax.scatter(a[f], b[f], s=size, c=PLUM, lw=0, alpha=.8, zorder=2, rasterized=True)
    ax.tick_params(length=2, pad=1.5)
    ax.xaxis.labelpad, ax.yaxis.labelpad = 1.5, 1
    return 1 / f.mean(), len(f)


def calendar(P, x, y, w, h):
    """Every failed drive of the fleet as one square above its day"""
    here = set(pd.read_csv(failures.HOME.parent / 'raw/drives-first-day.csv', usecols=['serial_number']).serial_number)
    days = json.loads((failures.HOME.parent / 'raw/drives-failed.json').read_text())
    n = [sum(s in here for s in days[d]) for d in sorted(days)]
    ax = P.axes(x, y, w, h)
    for k, v in enumerate(n):
        ax.plot([k] * v, np.arange(v), 's', ms=.92, color=PLUM, mew=0)
    ax.set(xlim=(-1, len(n)), ylim=(-.8, max(n) + 1), yticks=[], xticks=[0, 31, 60])
    ax.set_xticklabels(['Jan', 'Feb', 'Mar'], ha='left')
    ax.spines['left'].set_visible(False)
    ax.tick_params(length=2)
    return sum(n), len(here)


def flu(P, x, y, w, h):
    """Weekly admissions of one winter in the United States and what two teams expected two weeks ahead"""
    home = EXTERNAL / 'flusight-hub'
    t = pd.read_csv(home / 'target-data/target-hospital-admissions.csv', dtype={'location': str}, parse_dates=['date'])
    t = t[(t.location == 'US') & (t.date >= '2024-11-16') & (t.date <= '2025-05-03')].sort_values('date')
    ax = P.axes(x, y, w, h)
    shown = 0
    for team, color, shift in ((FLU[0], WRONG, -1.3), (FLU[1], RIGHT, 1.3)):
        for p in sorted((home / 'model-output' / team).glob('202[45]-*')):
            d = pd.Timestamp(p.name[:10])
            if d < pd.Timestamp('2024-11-23') or d > pd.Timestamp('2025-04-12'):
                continue
            q = pd.read_parquet(p) if p.suffix == '.parquet' else pd.read_csv(p, dtype=str)
            q = q[(q.target == 'wk inc flu hosp') & (q.output_type == 'quantile') & (q.location.astype(str) == 'US')]
            q = q[pd.to_numeric(q.horizon) == 2]
            v = {round(float(a), 3): float(b) for a, b in zip(q.output_type_id, q.value)}
            if .025 in v and .975 in v:
                at = d + pd.Timedelta(days=14 + shift)
                ax.plot([at, at], [v[.025] / 1e3, v[.975] / 1e3], color=color, lw=1.1, alpha=.85, solid_capstyle='butt', zorder=2)
                shown += 1
    ax.plot(t.date, t.value / 1e3, color=INK, lw=1.2, zorder=3)
    ax.set(xticks=[], yticks=[], ylim=(0, None))
    for s in ('left',):
        ax.spines[s].set_visible(False)
    return shown


def people(P, x, y, w, h, n=9):
    """People of the census table: covered by public insurance or not, and the chance that two models gave"""
    z = np.load(stages.prediction_file('coverage-tx'), allow_pickle=True)
    names = [str(v) for v in z['names']]
    a, b = (z['held|log loss'][:, names.index(k)] for k in ('nearest neighbours', 'extra trees'))
    y_ = z['y_held'].astype(bool)
    rng = np.random.default_rng(5)
    i = np.sort(rng.choice(len(y_), n, replace=False))
    c = P.canvas(x, y, w, h, z=3)
    gap = w / n
    c.plot([0, w], [h - .02] * 2, color=RULE, lw=.6)
    for k, j in enumerate(i):
        m = gap * (k + .5)
        face = INK if y_[j] else '#c3cbd2'
        c.plot([m], [.09], 'o', ms=4.2, color=face, mew=0)
        c.add_patch(mpl.patches.FancyBboxPatch((m - .035, .15), .07, .12, boxstyle='round,pad=0,rounding_size=.03', fc=face, ec='none'))
        for q, color, s in ((a[j], WRONG, -.02), (b[j], RIGHT, .02)):
            c.add_patch(mpl.patches.Rectangle((m + s - .017, h - .02 - (h - .36) * q), .034, (h - .36) * q, fc=color, ec='none'))
    return [int(y_[i].sum()), n]


def exam(P, x, y, w, h, models=('mistralai__Mistral-7B-v0.1', 'google__gemma-2b'), n=7):
    """Seven questions with four answers each: the chance two language models give to every answer; the frame marks the right one"""
    s = more.stored('questions')
    names = [str(v) for v in s['names']]
    use = [next(k for k, v in enumerate(names) if m.split('__')[1].lower() in v.lower().replace('/', '__')) for m in models]
    i = np.random.default_rng(2).choice(len(s['gold']), n, replace=False)
    c = P.canvas(x, y, w, h, z=3)
    cell = min(h / n, w / 9.4)
    for g, (m, cmap) in enumerate(zip(use, ('Reds', 'Blues'))):
        q = np.exp(s['logp'][i][:, m].astype(float))
        q /= q.sum(1, keepdims=True)
        for r in range(n):
            for o in range(4):
                left, up = g * cell * 5 + o * cell, r * cell
                c.add_patch(mpl.patches.Rectangle((left + .01, up + .01), cell - .02, cell - .02, fc=mpl.colormaps[cmap](.08 + .75 * q[r, o]), ec=INK if s['gold'][i[r]] == o else 'none', lw=.8))
    for g in range(2):
        for o in range(4):
            c.text(g * cell * 5 + (o + .5) * cell, n * cell + .1, 'ABCD'[o], size=8, ha='center')
    return [names[k] for k in use]


def lesions(P, x, y, w, h, n=6):
    """Outlines that physicians drew around skin lesions"""
    z = np.load(EXTERNAL / 'ham10000/read.npz')
    truth = z['truth']
    size = np.unpackbits(truth[::50], axis=1).mean(1)
    pick = np.arange(0, len(truth), 50)[(size > .1) & (size < .4)]
    i = np.random.default_rng(8).choice(pick, n, replace=False)
    c = P.canvas(x, y, w, h, z=3)
    cw, ch = w / 3, h / 2
    for k, j in enumerate(i):
        m = np.unpackbits(truth[j]).reshape(-1)
        rows = 450 if len(m) == 270000 else 0
        m = m.reshape(rows, -1) if rows else m
        ax = P.axes(x + k % 3 * cw + .02, y + k // 3 * ch + .02, cw - .04, ch - .04, zorder=4)
        ax.set_facecolor('#f6ece6')
        ax.contourf(m[::3, ::3], levels=[.5, 1.5], colors=['#b9795c'])
        ax.contour(m[::3, ::3], levels=[.5], colors=['#6b3420'], linewidths=.9)
        ax.set(xticks=[], yticks=[], ylim=ax.get_ylim()[::-1])
        for v in ax.spines.values():
            v.set_visible(False)
    c.axis('off')
    return len(truth)


def views(P, x, y, w, h, across=36, down=25):
    """Banner views in the order in which they came; purple: a purchase followed"""
    z = np.load(store.PREDICTIONS / 'campaigns.npz', mmap_mode='r')
    v = z['y'][1_000_000:1_000_000 + across * down]
    ax = P.axes(x, y, w, h)
    r, c = np.divmod(np.arange(len(v)), across)
    ax.plot(c, r, 's', ms=1.5, color='#c9d1d8', mew=0, rasterized=True)
    ax.plot(c[v == 1], r[v == 1], 's', ms=2, color=PLUM, mew=0)
    ax.set(ylim=(down, -1), xlim=(-1, across))
    ax.axis('off')
    return int(v.sum()), len(v)


def comparison(P, top, y):
    """One random order of the bridges in which the leader after 200 bridges is another one than at the tenth poor bridge"""
    d = np.load(stages.prediction_file(TABLE), allow_pickle=True)
    names = [str(v) for v in d['names']]
    a, b = (d['held|log loss'][:, names.index(k)].astype(float) for k in PAIR)
    f = d['y_held'].astype(bool)
    all_ = units(TABLE)[1]
    p = np.random.default_rng(3).permutation(len(all_))
    held = p[data.TRAIN + data.CALIBRATE:][:data.HELD]
    assert np.array_equal(all_[held], f)
    loss = lambda q: -np.log(np.clip(np.where(f, q, 1 - q), losses.CLIP, 1 - losses.CLIP))                 # noqa: E731
    gain = loss(a) - loss(b)                                                                 # above zero: the better model leads
    for seed in range(1000):
        o = np.random.default_rng(seed).permutation(len(f))
        end = int(np.flatnonzero(np.cumsum(f[o]) == FAILURES)[0]) + 1
        lead = np.cumsum(gain[o])
        if lead[STOP - 1] < 0 < lead[end - 1] and end > 500:
            break
    h, told = 1.62, dict(seed=seed, bridges=end, poor_at_stop=int(f[o[:STOP]].sum()))
    across, cell = 38, .0455
    w = across * cell
    r = pd.read_csv(store.RESULTS / failures.OUT / 'bridges-Texas.rarer.csv')
    r = r[np.isclose(r.rate, r.own) & (r.worse == PAIR[0]) & (r.better == PAIR[1])].iloc[0]
    told |= dict(wrong_after_units=float(r.units_200), wrong_at_failures=float(r.failures_10))
    for x, n, words, wrong in ((.02, STOP, f'{STOP} bridges, {["none", "one", "two", "three", "four", "five"][told["poor_at_stop"]]} of them poor', r.units_200), (WIDTH - w - .02, end, f'{end:,} bridges, {FAILURES} of them poor', r.failures_10)):
        ax = P.axes(x, y, w, h)                                                                # one square per bridge, in the order of the test
        i, bad = np.arange(n), f[o[:n]]
        col, row = i % across, i // across
        rest = np.arange(n, end)                                                                # not tested in the short comparison
        ax.plot(rest % across, rest // across, 's', ms=2.35, color='#e9edf0', mew=0, zorder=1)
        ax.plot(col[~bad], row[~bad], 's', ms=2.35, color='#8f9ca7', mew=0, zorder=2)
        ax.plot(col[bad], row[bad], 's', ms=4.2, color=PLUM, mec='white', mew=.4, zorder=3)
        ax.set(xlim=(-.6, across - .4), ylim=(h / cell - .6, -.8))
        ax.axis('off')
        top.text(x + w / 2, y - .06, words, size=8, ha='center')
        top.text(x + w / 2, y + h + .15, f'{PAIR[0]} leads', size=8, ha='center', color=INK)
        top.text(x + w / 2, y + h + .28, f'in {100 * wrong:.0f}% of such tests', size=8, ha='center')
    x0 = .02 + w + .42
    ax = P.axes(x0, y + .02, WIDTH - 2 * w - .72, h - .3)
    low, high = 1.45 * float(lead[:end].min()), 1.3 * float(lead[:end].max())
    ax.axhspan(low, 0, color=WRONG_TINT, lw=0, zorder=0)
    ax.axhspan(0, high, color=RIGHT_TINT, lw=0, zorder=0)
    ax.axhline(0, color=INK, lw=.7, zorder=1)
    ax.plot(np.arange(1, end + 1), lead[:end], color=INK, lw=1.3, zorder=3)
    k = np.flatnonzero(f[o[:end]])
    ax.plot(k + 1, lead[k], 'o', ms=4.6, color=PLUM, mec='white', mew=.5, zorder=4)
    ax.axvline(STOP, color=INK, lw=.8, ls=(0, (3, 2)), zorder=2)
    ax.set(xlim=(0, end + 8), ylim=(low, high), yticks=[], xticks=[0, STOP, end])
    ax.set_xticklabels(['0', f'{STOP}', f'{end:,}'])
    for up, words, tint in ((.215, f'{PAIR[1]} leads', RIGHT_TINT), (.075, f'{PAIR[0]} leads', WRONG_TINT)):
        key_row(top, x0, y - up, [(words, tint, dict(marker='s', ms=6.5, color=tint, mew=0))])
    ax.set_xlabel('Bridges tested')
    ax.set_ylabel('Lead')
    return told


def named(top, x, y, words):
    """The share of failures above a record, behind the purple dot of its failed units, centred at x"""
    key_row(top, x - (.1 + width(words)) / 2, y, [(words, PLUM, 'dot')])


def draw():
    P, told = Page(WIDTH, 6.28), {}
    top = P.canvas(z=6)
    P.title('A', 'Records of failures', .02, .13)
    y, h, w, line = .56, 1.16, 1.13, lambda v: f'1 in {v:,.0f}'
    for name, x, words, bad in (('bridges Texas', .47, 'bridges, Texas', 'poor'), ('water Uganda', 1.99, 'water points, Uganda', 'dry'), ('roads Great Britain', 3.55, 'collisions, Great Britain', 'severe')):
        one, n = record(P, name, x, y, w, h)
        top.text(x + w / 2, y - .2, words, size=8, ha='center')
        named(top, x + w / 2, y - .1, f'{line(one)} {bad}')
        told[name] = dict(units=n, one_in=float(one))
    x = 4.92
    n, fleet = calendar(P, x, y, WIDTH - x - .04, h)
    top.text((x + WIDTH) / 2, y - .2, 'hard drives', size=8, ha='center')
    named(top, (x + WIDTH) / 2, y - .1, f'{line(fleet / n)} fails in a quarter')
    told['drives'] = dict(failed=n, fleet=fleet)

    y0 = 2.34
    P.title('B', 'Other test data', .02, y0)
    y, h, w, step = y0 + .16, 1.0, 1.08, 1.3
    told['flu'] = flu(P, .02, y, w, h)
    told['people'] = people(P, .02 + step, y, w, h)
    told['exam'] = exam(P, .02 + 2 * step, y, w, h - .12)
    told['lesions'] = lesions(P, .02 + 3 * step, y, w, h)
    told['views'] = views(P, .02 + 4 * step, y, w, h)
    for k, words in enumerate(('flu admissions', 'people', 'exam questions', 'skin lesions', 'banner views')):
        top.text(.02 + k * step + w / 2, y + h + .14, words, size=8, ha='center')

    P.title('C', 'One comparison, two ways to end it', .02, 3.96)
    told['comparison'] = comparison(P, top, 4.32)
    save(P, 'objects')
    tell('objects', **told)


if __name__ == '__main__':
    draw()
