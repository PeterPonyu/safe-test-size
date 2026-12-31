"""Which public test sets are still large enough? The counting rule needs a published accuracy and nothing else.

One dot per test set: error of the second-best network in a published comparison, and the official test size. Lines of equal numbers of mistakes run across the chart.
Numbers: published/benchmarks.tsv, sources in published/README.md.       python figures/benchmarks.py
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from look import AMBER, COLUMN, GREY, INK, JADE, PLUM, SOFT, Page, log_ticks, tell, width  # noqa: E402
from smallsets import mistakes  # noqa: E402

KINDS = {'photographs': (GREY, 'photographs'), 'signs': (PLUM, 'faces, digits, signs'), 'medical': (JADE, 'medical'), 'satellite': (AMBER, 'satellite')}
NAMES = {'BreastMNIST': (6, -3), 'VesselMNIST3D': (6, -1), 'CIFAR-10': (-4, 8), 'GTSRB': (0, 9), 'ImageNet': (6, 2), 'PneumoniaMNIST': (8, 8), 'BloodMNIST': (0, -9), 'CIFAR-100': (6, 1), 'TissueMNIST': (-2, 8),
         'Food-101': (6, 0), 'EuroSAT': (6, 0), 'MNIST': (6, 1)}                                                                  # points from the dot
ASIDE = {'STL-10': 7600, 'Flowers-102': 5400, 'LFW': 3800}                                                                        # three dots that lie together: names to the right, with a line


def draw():
    t = pd.read_csv(Path(__file__).with_name('published') / 'benchmarks.tsv', sep='\t')
    t['error'], t['mistakes'] = 1 - t.second / 100, t.test * (1 - t.second / 100)
    P = Page(COLUMN, 3.05)
    ax = P.axes(.55, .36, 2.6, 2.28)
    x = np.geomspace(.0005, 1, 50)
    ax.fill_between(x, 1, mistakes.SAFE / x, color='#eff1f3', lw=0, zorder=0)
    limit = math.log(2 / .005)
    ax.plot(x, mistakes.SAFE / x, color=INK, lw=.7, ls=(0, (1, 1.6)), zorder=1)
    ax.plot(x, limit / x, color=INK, lw=.7, ls=(0, (3, 2)), zorder=1)
    for kind, (color, _) in KINDS.items():
        d = t[t.kind == kind]
        ax.scatter(d.error, d.test, s=17, color=color, ec='white', lw=.4, zorder=3)
    for name, (dx, dy) in NAMES.items():
        r = t[t.name == name].iloc[0]
        ax.annotate(name.replace('MNIST3D', '').replace('PneumoniaMNIST', 'Pneumonia').replace('BreastMNIST', 'Breast').replace('BloodMNIST', 'Blood').replace('TissueMNIST', 'Tissue'), (r.error, r.test), (dx, dy), textcoords='offset points',
                    size=8, ha='left' if dx > 0 and dy < 8 else 'center', va='center', color=INK if r.mistakes < mistakes.SAFE else SOFT, zorder=4)
    for name, y in ASIDE.items():
        r = t[t.name == name].iloc[0]
        ax.plot([r.error, .0021], [r.test, y], color=SOFT, lw=.5, zorder=2)
        ax.text(.0020, y, name, size=8, va='center', bbox=dict(fc='#eff1f3', ec='none', pad=.5), zorder=2)
    ax.set(xscale='log', yscale='log', xlim=(.8, .00055), ylim=(60, 90000), xlabel='Mistakes of the second-best network (%)', ylabel='Test set (images)')
    ax.set_xticks([.5, .1, .02, .01, .002, .001], ['50', '10', '2', '1', '0.2', '0.1'])
    log_ticks(ax.yaxis, [100, 1000, 10000])
    ax.minorticks_off()
    (a, b), (c, d) = np.log10(ax.get_xlim()), np.log10(ax.get_ylim())
    along = math.degrees(math.atan((2.28 / (d - c)) / (2.6 / (a - b))))
    for m, at, words in ((mistakes.SAFE, .0145, f'{mistakes.SAFE} mistakes'), (limit, .0145, f'{limit:.0f} mistakes')):
        ax.text(at, m / at * 1.13, words, size=8, rotation=along, rotation_mode='anchor', ha='center', va='bottom')
    top = P.canvas(z=5)
    at = .3
    for color, words in KINDS.values():
        top.plot([at + .04], [.2], 'o', ms=4.4, color=color, mec='white', mew=.4)
        top.text(at + .1, .204, words, size=8, va='center')
        at += .2 + width(words, 7)
    P.save('benchmarks')
    few = t[t.mistakes < mistakes.SAFE].sort_values('mistakes')
    tell('benchmarks', sets=len(t), medical=int((t.kind == 'medical').sum()), safe=mistakes.SAFE, limit=limit, few={r['name']: float(r.mistakes) for _, r in few.iterrows()}, next={r['name']: float(r.mistakes) for _, r in t[t.mistakes >= mistakes.SAFE].nsmallest(3, 'mistakes').iterrows()},
         middle=float(t.mistakes.median()), largest=float(t.mistakes.max()))


if __name__ == '__main__':
    draw()
