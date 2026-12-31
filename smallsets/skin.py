"""Outlining skin lesions with 24 networks. Would a test set of the usual size have named the right one, by overlap and by distance?

outlines   scores of every network on every photograph -> two arrays, photographs x networks
masks      paired t-tests on small sets of photographs, and the size formula
maskfix    the t-test against other ways to decide, at the sizes people use

The scores come from `sources/run_masks.py`, which needs a graphics card. What counts: CRITERIA.md.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from . import decide, more
from .analyse import CLEAR_BLOCKS, clear_pairs, share, tables
from .resample import SIZES, tournament

CODE = {'outlines': ('skin',), 'masks': ('skin', 'more', 'resample', 'law', 'analyse'), 'maskfix': ('skin', 'more', 'decide', 'analyse', 'resample')}
PREPARES = ('outlines',)
SCORES = ('overlap', 'distance')                         # 1 - Dice; Hausdorff distance in pixels, 95 % version
USUAL = (25, 62, 223)                                    # quarter, middle and three quarters of 347 papers (arXiv 2505.04720)
DECIDE = (25, 62)
MOSTLY_WRONG, WITHIN, ENOUGH, NOMINAL = 5., 2., .8, 2.5
TAG = dict(data='skin', tested='skin', arm='networks', version='as trained')
KEY = ['score', 'worse', 'better']


def outlines(name, folder):
    """One file per network and one with the split; every file lists the same photographs in the same order."""
    split = np.load(Path(folder) / 'split.npz')
    files = sorted(p for p in Path(folder).glob('*.npz') if p.name != 'split.npz')
    keep = split['part'] > 0                                                                    # the photographs that did not train
    got = [np.load(f) for f in files]
    if any((g['photo'] != split['photo'][keep]).any() for g in got):
        raise ValueError('the networks were measured on different photographs')
    a = {s: np.stack([g[s] for g in got], 1).astype(np.float32) for s in SCORES}
    if any(not np.isfinite(v).all() for v in a.values()):
        raise ValueError('a score is missing')
    lesion = np.unique(split['lesion'][keep], return_inverse=True)[1].astype(np.int32)
    return dict(names=np.array([f.stem for f in files]), **a, calibration=split['part'][keep] == 1, lesion=lesion, empty=np.array([(g['area'] == 0).sum() for g in got])), \
        {'networks': len(files), 'photographs': int(keep.sum()), 'calibrate': int((split['part'] == 1).sum()), 'lesions': int(lesion.max() + 1)}


def masks(name, score, draws=None):
    s = more.stored(name)
    names, cal, L = [str(n) for n in s['names']], s['calibration'], s[score].astype(float)
    t = tables(L[~cal], L[cal], names, s['lesion'][~cal], tournament(L[~cal], tuple(sorted({*SIZES, *USUAL})), **({'draws': lambda n: draws} if draws else {})))
    tag = TAG | {'score': score}
    extra = [tag | dict(model=m, loss=L[~cal, k].mean(), typical=float(np.median(L[~cal, k])), empty=int(s['empty'][k])) for k, m in enumerate(names)]
    return dict(zip(('pairs', 'counts', 'models'), [*(q.assign(**tag)[[*tag, *q.columns]] for q in t), pd.DataFrame(extra)]))


def maskfix(name, score, part=0, of=1, draws=200_000):
    s = more.stored(name)
    names, cal, L, rows = [str(n) for n in s['names']], s['calibration'], s[score].astype(float), []
    for q in clear_pairs(L[~cal], names, s['lesion'][~cal])[part::of]:
        x, ref = (L[k, q['i']] - L[k, q['j']] for k in (~cal, cal))
        for n in USUAL:
            for test, (W, B) in decide.judge(x, n, ref, draws=draws if n < 100 else draws // 4, slow_draws=0).items():
                rows += [TAG | dict(score=score, worse=q['worse'], better=q['better'], z_blocks=q['z_blocks'], test=test, n=n, alpha=a, draws=B, wrong=W[k, 0], right=W[k, 1])
                         for k, a in enumerate((.05, .005))]
    return {'tests': pd.DataFrame(rows)}


def mostly_wrong(t, alpha=.005, sizes=DECIDE):
    """-> one row per pair, one column per size: do most significant results name the worse network?"""
    q = t[(t.alpha == alpha) & t.n.isin(sizes)].copy()
    q['bad'] = share(q) > .5
    return q.pivot_table(index=KEY, columns='n', values='bad', aggfunc='first').astype(bool)


def verdict(pairs, counts, tests, say=print):
    """The five criteria for the skin images (CRITERIA.md). -> how many are not met"""
    p = pairs[pairs.z_blocks >= CLEAR_BLOCKS]
    clear = p.set_index(KEY).index
    bad, ranks = mostly_wrong(counts), mostly_wrong(tests[tests.test == 'Wilcoxon'])
    bad, ranks = (b[b.index.isin(clear)] for b in (bad, ranks))
    per = {s: 100 * bad.loc[s].mean() if s in bad.index.get_level_values(0) else pd.Series(0., index=DECIDE) for s in SCORES}
    cases = bad[bad.any(axis=1)].index
    ratio = (lambda k: k['law_0.005'] / k['observed_0.005'])(p.set_index(KEY).loc[cases]) if len(cases) else pd.Series(dtype=float)
    fits = int(((ratio > 1 / WITHIN) & (ratio < WITHIN)).sum())
    q = tests[(tests.alpha == .05) & tests.set_index(KEY).index.isin(clear)]
    q = q.assign(wrong=100 * q.wrong / q.draws, right=100 * q.right / q.draws, kind=np.where(q.set_index(KEY).index.isin(cases), 'affected', 'other'))
    mean = q.groupby(['kind', 'test', 'n'])[['wrong', 'right']].mean()
    for s in SCORES:
        n = int((p.score == s).sum())
        say(f'{s}: {n} clear pairs; mostly wrong at ' + ', '.join(f'{k}: {v:.1f} %' for k, v in per[s].items()))
    say('\nper cent of test sets, p < .05\n' + mean.unstack('n').round(2).to_string() + '\n')

    def line(test, side, kind='affected'):
        return mean.loc[(kind, test)][side] if (kind, test) in mean.index.droplevel('n') else pd.Series(np.nan, index=USUAL)
    a, b, t, o = line('borrowed shape', 'wrong'), line('borrowed shape', 'right'), line('t-test', 'right'), line('borrowed shape', 'wrong', 'other')
    if len(cases):
        repaired, how = bool((a <= NOMINAL).all() and (b >= t).all() and (o.isna() | (o <= NOMINAL)).all()), f'wrong {a.max():.2f} % at most, other pairs {o.max():.2f} %; right at least as often as the t-test: {"yes" if (b >= t).all() else "no"}'
    else:
        repaired, how = False, 'nothing to repair'
    w, m = int(ranks.any(axis=1).sum()), len(cases)
    out = [(per['overlap'].max() < MOSTLY_WRONG, f'overlap, t-test: fewer than {MOSTLY_WRONG:g} % of the clear pairs mostly wrong at 25 and at 62 photographs', f'{per["overlap"].max():.1f} % at most'),
           (per['distance'].max() >= MOSTLY_WRONG, f'distance, t-test: at least {MOSTLY_WRONG:g} % at 25 or 62', f'{per["distance"].max():.1f} % at most'),
           (w > m, 'Wilcoxon: more pairs mostly wrong than with the t-test, both scores together', f'{w} against {m}'),
           (m > 0 and fits >= ENOUGH * m, f'size formula within a factor of {WITHIN:g} for at least {100 * ENOUGH:g} % of the affected pairs', f'{fits} of {m}'),
           (repaired, f'borrowed cut-offs at 25, 62 and 223: at most {NOMINAL} % wrong, and right at least as often as the t-test', how)]
    for k, (ok, words, found) in enumerate(out, 1):
        say(f'{"met   " if ok else "missed"}  {k}. {words}:  {found}')
    winners = pd.Series([c[1] for c in cases]).value_counts()
    say('\nWrongly winning, number of pairs: ' + (', '.join(f'{k} {v}' for k, v in winners.items()) or 'none'))
    loose = mostly_wrong(counts, .05)
    loose = loose[loose.index.isin(clear)]
    say('Beside the criteria: at p < .05 mostly wrong at 25 / 62: ' + '; '.join(f'{s} ' + ' / '.join(f'{100 * v:.1f} %' for v in loose.loc[s].mean()) for s in SCORES if s in loose.index.get_level_values(0)))
    return sum(not k[0] for k in out)
