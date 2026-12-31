"""How sure would published language models have to be before small test sets name the wrong one? Exploratory:
it asks why the base models of `questions` have only two demanding pairs.

Like `stages.slopes`: every model recalibrated against a copy of every other model whose recalibrated log-likelihoods are divided by the slope. The copy ranks
the four options of every question as before; below 1 it is too sure, above 1 not sure enough.
"""
import numpy as np

from . import more
from .analyse import tables
from .losses import CLIP
from .resample import tournament

CODE = {'surer': ('surer', 'more', 'resample', 'law', 'analyse')}


def surer(name, values, sizes=(10, 20, 50), calibrate=.25, clip=CLIP, draws=200_000, seed=3):
    """Same questions, same split and same recalibration as `more.answers`."""
    s = more.stored(name)
    z, gold, names = s['logp'].astype(float), s['gold'].astype(int), [str(n) for n in s['names']]
    cal, held = np.split(np.random.default_rng(seed).permutation(len(gold)), [round(calibrate * len(gold))])
    K, r = len(names), np.arange(len(gold))
    fixed = z * np.array([more.temperature(z[cal, k], gold[cal]) for k in range(K)])[:, None]
    loss = lambda slope: -np.log(np.clip(more.softmax(fixed / slope)[r, :, gold], clip, 1 - clip))          # noqa: E731
    pairs, counts, one = [], [], loss(1.)
    for slope in values:
        L = np.hstack([one, loss(slope)])
        both = [*names, *(f'{m} *' for m in names)]                                                         # * marks the changed copy
        found = tables(L[held], L[cal], both, s['block'][held], tournament(L[held], sizes, draws=lambda n: draws), only=lambda i, j: (i < K) != (j < K))
        for t, keep in zip(found, (pairs, counts)):
            keep.append(t.assign(data=name, arm='language models', version='slope', slope=slope))
    return {'pairs': more.stack(pairs), 'counts': more.stack(counts)}
