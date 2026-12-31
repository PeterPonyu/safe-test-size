"""Rare outcomes: the reversal ends at a number of events, not at a number of examples.

A  every pair whose small test sets name the wrong model, by how rare the outcome is
B  the same in theory: a model that wins a little on ordinary examples and loses much on an event

python figures/rare.py
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kept import kept  # noqa: E402
from look import AMBER, INK, JADE, PLUM, RIGHT, WRONG, Page, key_row, log_ticks, tell  # noqa: E402
from smallsets import law, store  # noqa: E402
from smallsets.__main__ import gather  # noqa: E402

BAND = (4, 15)                                                                       # events, from the theory for p < .005 (panel B)
RATIOS = (1.25, 1.5, 2., 3., 5.)                                                     # how much more the model loses on events than it wins on all the rest
RATES = ((.001, '0.1 %', PLUM), (.01, '1 %', JADE), (.05, '5 %', AMBER), (.2, '20 %', RIGHT))


@kept
def rates():
    """Share of the rarer outcome among the held-out rows of every data set."""
    out = {}
    for f in store.PREDICTIONS.glob('*.npz'):
        with np.load(f, allow_pickle=False) as z:
            if 'y_held' in z.files:
                m = float(z['y_held'].mean())
                out[f.stem] = min(m, 1 - m)
    if not out:
        raise FileNotFoundError('no model outputs in store/')
    return out


def found():
    """-> one row per pair with an observed last wrong size: study, share of the rarer outcome, that size"""
    r, rows = rates(), []
    for study, name in (('tables', 'tables'), ('census', 'census'), ('census', 'shift')):
        p = gather(name, 'pairs')
        p = p[(p.arm == 'log loss') & (p.version == 'as trained') & (p.score == 'log loss') & (p.z_blocks >= 3)]
        rows += [(study, r[t.split(' in ')[0]] if name != 'shift' else r.get(t, np.nan), v, w, d) for t, v, w, d in zip(p.tested, p['observed_0.005'], p['law_0.005'], p.data)]
    if any((store.RESULTS / 'campaigns').glob('ad_compare*.pairs.csv')):
        p = gather('campaigns', 'pairs')
        p = p[(p.arm == 'log loss') & (p.version == 'as trained') & (p.z_blocks >= 3)]
        rows += [('campaigns', a, v, w, 'campaigns') for a, v, w in zip(p.rate, p['observed_0.005'], p['law_0.005'])]
    return pd.DataFrame(rows, columns=['study', 'rate', 'size', 'computed', 'data'])


def last_events(ratio, rate, alpha=.005, grid=np.exp(np.linspace(np.log(.5), np.log(120), 140))):
    """Expected events up to which most significant results are wrong; rate None: the limit of ever rarer events, where their number is Poisson."""
    last, c = 0., stats.norm.ppf(1 - alpha / 2)
    for lam in grid:
        if rate is None:
            k = np.arange(int(lam + 12 * math.sqrt(lam) + 40))
            f = stats.poisson.pmf(k, lam)
            t = np.where(k > 0, (k - lam / ratio) / np.sqrt(np.maximum(k, 1e-12)), -np.inf)
            wrong, right = f[t < -c].sum(), f[t > c].sum()
        else:
            n = int(round(lam / rate))
            if n < 4:
                continue
            wrong, right = law.two_valued(1., ratio * (1 - rate) / rate, rate, n, alpha)
        if wrong > right:
            last = lam
    return last


def draw():
    d = found()
    assert d.rate.notna().all()
    P = Page(5.16, 2.78)
    top = P.canvas(z=5)
    P.title('A', 'Rare outcomes', 0, .13)
    ax = P.axes(.54, .58, 2.62, 1.82)
    x = np.geomspace(.002, .5, 100)
    ax.fill_between(x, BAND[0] / x, BAND[1] / x, color='#e4e7ea', lw=0, zorder=0)
    shown, numbers = d[np.isfinite(d['size'])], {}
    items = []
    for study, words, color, mark, z in (('census', 'census', AMBER, 'o', 10), ('tables', 'public tables', PLUM, 'o', 11), ('campaigns', 'banner views', WRONG, 'D', 18)):
        q = shown[shown.study == study]
        if len(q):
            ax.scatter(q.rate, q['size'], s=z, color=color, marker=mark, alpha=.75 if study != 'campaigns' else 1, lw=.3, ec='white', zorder=3)
            items.append((words, color, 'dot'))
            numbers[study] = dict(pairs=len(q), events=[float(v) for v in np.quantile(q['size'] * q.rate, [.1, .5, .9])], sizes=[float(v) for v in np.quantile(q['size'], [0, .5, 1])])
    key_row(top, .56, .3, items)
    key_row(top, .56, .44, [(f'{BAND[0]} to {BAND[1]} events', '#e4e7ea', 'field')])
    low = d.rate.min()
    ax.set(xscale='log', yscale='log', xlim=(.55, min(.0017, .8 * low) if low < .005 else .8 * low), ylim=(4, max(3000, 1.5 * shown['size'].max())))
    log_ticks(ax.yaxis, [v for v in (10, 100, 1000, 10000) if v < ax.get_ylim()[1]])
    ax.set_xticks([v for v in (.5, .2, .1, .05, .02, .01, .005, .002) if v > ax.get_xlim()[1]], [f'{100 * v:g}' for v in (.5, .2, .1, .05, .02, .01, .005, .002) if v > ax.get_xlim()[1]])
    ax.minorticks_off()
    ax.set_xlabel('Share of the rarer outcome (%)')
    ax.set_ylabel('Safe size (examples)')

    P.title('B', 'In theory', 3.44, .13)
    ax = P.axes(3.88, .58, 1.22, 1.82)
    ax.axhspan(*BAND, color='#e4e7ea', lw=0, zorder=0)
    theory = {'limit': [last_events(r, None) for r in RATIOS]}
    ax.plot(RATIOS, theory['limit'], color=INK, lw=1.2, zorder=2)
    for (rate, words, color), dx in zip(RATES, (.95, .985, 1.02, 1.055)):
        theory[words] = [last_events(r, rate) for r in RATIOS]
        ax.plot(np.array(RATIOS) * dx, theory[words], 'o', ms=3.6, color=color, mec='white', mew=.4, zorder=3)
    key_row(top, 3.7, .3, [(w.replace(' ', ''), c, 'dot') for _, w, c in RATES], gap=.09)
    key_row(top, 3.7, .44, [('limit', INK, '-')])
    ax.set(xscale='log', xlim=(1.12, 5.8), ylim=(0, 24), yticks=[0, 5, 10, 15, 20])
    ax.set_xticks([1.25, 2, 3, 5], ['1.25', '2', '3', '5'])
    ax.minorticks_off()
    ax.set_xlabel('Loses / wins')
    ax.set_ylabel('Expected events')
    P.save('rare-outcomes')
    rare = shown[(shown.rate < .1)]
    tell('rare-outcomes', studies=numbers, theory=theory, ratios=list(RATIOS), band=list(BAND), under_ten_per_cent=dict(pairs=len(rare), median=float(rare['size'].median()), largest=float(rare['size'].max()), events=float((rare['size'] * rare.rate).median())),
         inside_band=float(100 * ((shown['size'] * shown.rate).between(*BAND)).mean()), beyond=int(np.isinf(d['size']).sum()))


if __name__ == '__main__':
    draw()
