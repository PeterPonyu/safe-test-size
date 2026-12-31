"""The steps an experiment is made of. Each takes parameters and returns tables; `jobs.py` runs and records them.

fit      models once per data set -> predictions for every calibration and held-out row
compare  paired t-tests on small test sets, for every clear pair of models
judge    the other tests, wrong and right detections
slopes   each model against a more, or less, confident copy of itself and of the others
"""
import itertools

import numpy as np
import pandas as pd

from . import data, decide, models, store
from .analyse import clear_pairs, tables
from .losses import CLIP, SCORES, log_loss, recalibrate, with_slope
from .resample import SIZES, tournament

CODE = {'fit': ('data', 'models', 'losses'), 'compare': ('losses', 'resample', 'law', 'analyse'),
        'judge': ('losses', 'resample', 'decide', 'analyse'), 'slopes': ('losses', 'resample', 'law', 'analyse')}
VERSIONS = ('as trained', 'recalibrated')


def prediction_file(name):
    return store.PREDICTIONS / f'{name}.npz'


def fit(name, others=(), tries=models.TRIES):
    """Fit and predict once. -> arrays for the predictions file, and the settings that were chosen."""
    from . import toy
    load = toy.load if name.startswith('toy') else data.load
    d, more = load(name), [load(o) for o in others]
    p, chosen = models.predict(d, [m.held for m in more], tries)
    a = dict(names=np.array(models.NAMES), y_calibrate=d.calibrate.y, y_held=d.held.y, block_held=d.held.block)
    for arm, (cal, held, *rest) in p.items():
        a[f'calibrate|{arm}'], a[f'held|{arm}'] = cal, held
        for o, q in zip(others, rest):
            a[f'{o}|{arm}'] = q
    for o, m in zip(others, more):
        a[f'y_{o}'], a[f'block_{o}'] = m.held.y, m.held.block
    rate = {'rows': {k: len(getattr(d, k)) for k in ('train', 'calibrate', 'held')}, 'share positive': round(float(d.held.y.mean()), 4)}
    return a, {'settings': chosen, 'data': rate}


def probabilities(name, arm, version, pool='held'):
    """-> names, calibration probabilities, held-out probabilities, labels of both, blocks, calibration slopes. `pool` may name another data set."""
    z = np.load(prediction_file(name), allow_pickle=False)
    names, cal, held = [str(n) for n in z['names']], z[f'calibrate|{arm}'], z[f'{pool}|{arm}']
    y_cal, y, block = z['y_calibrate'], z[f'y_{pool}'], z[f'block_{pool}']
    if version == 'as trained':
        return names, cal, held, y_cal, y, block, recalibrate(cal, y_cal, cal)[1]
    fixed, slopes = recalibrate(cal, y_cal, held)
    return names, recalibrate(cal, y_cal, cal)[0], fixed, y_cal, y, block, slopes


def _losses(p, y, score, clip):
    return SCORES[score](p, y, clip) if score == 'log loss' else SCORES[score](p, y)


def compare(name, score='log loss', clip=CLIP, arms=models.ARMS, versions=VERSIONS, pools=('held',), sizes=SIZES, draws=None):
    pairs, counts, extra = [], [], []
    for arm, version, pool in itertools.product(arms, versions, pools):
        names, p_cal, p, y_cal, y, block, slopes = probabilities(name, arm, version, pool)
        L, L_cal = _losses(p, y, score, clip), _losses(p_cal, y_cal, score, clip)
        res = tournament(L, sizes, **({'draws': lambda n: draws} if draws else {}))
        tag = dict(data=name, tested=name if pool == 'held' else pool, score=score, arm=arm, version=version)
        P, C = tables(L, L_cal, names, block, res)
        for t, keep in ((P, pairs), (C, counts)):
            for k, v in reversed(tag.items()):
                t.insert(0, k, v)
            keep.append(t)
        extra += [tag | dict(model=m, loss=L[:, k].mean(), error=SCORES['error rate'](p[:, k], y).mean(), slope=slopes[k]) for k, m in enumerate(names)]
    return {'pairs': pd.concat(pairs, ignore_index=True), 'counts': pd.concat(counts, ignore_index=True), 'models': pd.DataFrame(extra)}


def judge(name, arms=('log loss',), versions=VERSIONS, sizes=(10, 20, 50, 100), draws=200_000, slow_draws=10_000, resamples=1999, reference_rows=None, pool='held'):
    rows = []
    for arm, version in itertools.product(arms, versions):
        names, p_cal, p, y_cal, y, block, _ = probabilities(name, arm, version, pool)
        L, L_cal = log_loss(p, y), log_loss(p_cal, y_cal)[:reference_rows]
        for q in clear_pairs(L, names, block):
            x, ref = L[:, q['i']] - L[:, q['j']], L_cal[:, q['i']] - L_cal[:, q['j']]
            for n in sizes:
                for test, (W, B) in decide.judge(x, n, ref, draws=draws, slow_draws=slow_draws, resamples=resamples).items():
                    rows += [dict(data=name, tested=name if pool == 'held' else pool, arm=arm, version=version, worse=q['worse'], better=q['better'], z_blocks=q['z_blocks'],
                                  test=test, n=n, alpha=a, draws=B, wrong=W[k, 0], right=W[k, 1]) for k, a in enumerate((.05, .005))]
    return {'tests': pd.DataFrame(rows)}


def slopes(name, arm='log loss', values=(.25, .35, .5, .7, .85, 1.2, 1.5, 2.), sizes=(10, 20, 50, 112, 224, 448), draws=200_000):
    """Every model recalibrated (slope 1), and the same model with its log-odds divided by each slope. Same ranking of examples, other confidence."""
    names, p_cal, p, y_cal, y, block, _ = probabilities(name, arm, 'as trained')
    K, one, pairs, counts = len(names), log_loss(with_slope(p_cal, y_cal, p, 1.), y), [], []
    one_cal = log_loss(with_slope(p_cal, y_cal, p_cal, 1.), y_cal)
    for s in values:
        L = np.hstack([one, log_loss(with_slope(p_cal, y_cal, p, s), y)])
        L_cal = np.hstack([one_cal, log_loss(with_slope(p_cal, y_cal, p_cal, s), y_cal)])
        both = [*names, *(f'{m} *' for m in names)]                          # * marks the changed copy
        P, C = tables(L, L_cal, both, block, tournament(L, sizes, draws=lambda n: draws), only=lambda i, j: (i < K) != (j < K))
        for t, keep in ((P, pairs), (C, counts)):
            t.insert(0, 'slope', s)
            t.insert(0, 'version', 'slope')
            t.insert(0, 'arm', arm)
            t.insert(0, 'data', name)
            keep.append(t)
    return {'pairs': pd.concat(pairs, ignore_index=True), 'counts': pd.concat(counts, ignore_index=True)}
