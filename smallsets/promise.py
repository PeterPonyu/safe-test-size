"""The loss a model promises: what it would lose on average if its own probabilities were right. Needs no labels."""
import numpy as np
import pandas as pd

from . import score, store
from .losses import CLIP, log_loss

MOST, FEW = 90., 15.                              # per cent of affected pairs at least, of other pairs at most


def promised(p, clip=CLIP):
    """Mean log loss of each column if the probabilities were true, capped like the loss itself."""
    q = np.clip(np.asarray(p, float), clip, 1 - clip)
    return -(q * np.log(q) + (1 - q) * np.log1p(-q)).mean(0)


def losses(name, arm, pool):
    """Promised and real loss of every model on the rows of one place, and the promise on the calibration rows at home."""
    z = np.load(store.PREDICTIONS / f'{name}.npz', allow_pickle=False)
    p, y = z[f'{pool}|{arm}'], z[f'y_{pool}']
    return pd.DataFrame({'promised': promised(p), 'home': promised(z[f'calibrate|{arm}']), 'real': log_loss(p, y).mean(0)}, index=[str(m) for m in z['names']])


def table(pairs, counts, arm='log loss'):
    """Every clear pair of the models as trained, with promised, home and real loss of the worse and the better one, and whether it is affected."""
    pairs, counts = (t[(t.arm == arm) & (t.version == 'as trained')] for t in (pairs, counts))
    place = {score._where(t).data.iloc[0]: where for where, t in pairs.groupby(['data', 'tested'])}
    k = score.rule(pairs, counts, arm)['pairs']
    parts = []
    for d, g in k.groupby('data'):
        home, tested = place[d]
        v = losses(home, arm, 'held' if tested == home else tested)
        parts.append(g[['data', 'worse', 'better', 'case']].assign(**{f'{loss}_{side}': v[loss].loc[g[side]].to_numpy() for loss in v for side in ('worse', 'better')}))
    return pd.concat(parts, ignore_index=True)


def found(k, column='promised'):
    """-> affected pairs whose worse model promises less, affected pairs, other pairs whose worse model does, other pairs"""
    less = k[f'{column}_worse'] < k[f'{column}_better']
    return int((less & k.case).sum()), int(k.case.sum()), int((less & ~k.case).sum()), int((~k.case).sum())


def verdict(name, pairs, counts, say=print):
    """The two criteria for models tuned for log loss (CRITERIA.md); the other lines are for information. -> 0 if both are met"""
    k = table(pairs, counts)
    a, n, b, m = found(k)
    first, second = n > 0 and 100 * a / n >= MOST, m > 0 and 100 * b / m <= FEW
    say(f'{name}: does the false winner promise the smaller loss? {k.data.nunique()} places of testing, {len(k)} clear pairs\n')
    say(f'1. at least {MOST:g} % of affected pairs:     {"met" if first else "missed"}   {a} of {n}')
    say(f'2. at most {FEW:g} % of other clear pairs:   {"met" if second else "missed"}   {b} of {m}')
    say('\nBeside the criteria')
    a, n, b, m = found(k, 'home')
    say(f'  promise taken from the calibration rows at home: {a} of {n} affected, {b} of {m} others')
    for arm in [v for v in pairs.arm.unique() if v != 'log loss']:
        a, n, b, m = found(table(pairs, counts, arm))
        say(f'  models tuned for {arm}: {a} of {n} affected, {b} of {m} others')
    return 0 if first and second else 1
