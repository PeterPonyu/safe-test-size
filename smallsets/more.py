"""Later experiments, built from results other people have published. The files are not on this disk yet: `sources/*.json` lists them, `fetch.py` gets them.

collect    answers of open language models to multiple-choice questions -> one array of log-likelihoods
answers    paired t-tests between language models on small sets of questions
intervals  95 % prediction intervals of the M4 forecasting competition -> one score per series and method
series     paired t-tests between forecasting methods on small sets of series

`collect` and `intervals` write to the store like `fit`; the other two write tables like `compare`.
"""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import score, store
from .analyse import CLEAR_BLOCKS, tables
from .losses import CLIP
from .readers import read_answers, read_steps, unpack
from .resample import SIZES, tournament

CODE = {'collect': ('more', 'readers'), 'answers': ('more', 'resample', 'law', 'analyse'), 'intervals': ('more', 'readers'), 'series': ('more', 'resample', 'law', 'analyse')}
PREPARES = ('collect', 'intervals')
VERSIONS = ('as trained', 'recalibrated')


def stack(parts):
    """Tables under each other. A version without a single clear pair is empty and must not turn whole numbers into decimals."""
    return pd.concat([t for t in parts if len(t)] or parts[:1], ignore_index=True)


def stored(name):
    return np.load(store.PREDICTIONS / f'{name}.npz', allow_pickle=False)


# ---------------------------------------------------------------- multiple-choice questions

def collect(name, folder, options=4):
    """Folder: one sub-folder per model with one file per subject. Only questions that every model answered are kept."""
    models = sorted(p for p in Path(folder).iterdir() if p.is_dir())
    each = {p.name.replace('__', '/'): pd.concat([read_answers(f) for f in sorted(p.glob('*.parquet'))], ignore_index=True).set_index('key') for p in models}
    common = sorted(set.intersection(*(set(t.index) for t in each.values())))
    first = next(iter(each.values())).loc[common]
    keep = first.logp.map(len).to_numpy() == options
    for m, t in each.items():
        if (t.loc[common, 'gold'].to_numpy() != first.gold.to_numpy()).any():
            raise ValueError(f'{m} was scored against other right answers')
    common, first = np.array(common)[keep], first[keep]
    subjects = sorted(first.subject.unique())
    a = dict(names=np.array(list(each)), logp=np.stack([np.stack(t.loc[common, 'logp'].to_numpy()) for t in each.values()], 1).astype(np.float32), gold=first.gold.to_numpy(np.int8),
             block=first.subject.map({s: i for i, s in enumerate(subjects)}).to_numpy(np.int16), subjects=np.array(subjects))
    return a, {'models': len(each), 'questions': len(common), 'dropped': {m: len(t) - len(common) for m, t in each.items()}, 'subjects': len(subjects)}


def softmax(z):
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def temperature(z, gold, steps=80):
    """The factor on the log-likelihoods with the smallest log loss (1 / temperature). Below one: the model was overconfident."""
    lo, hi, r = np.log(1e-2), np.log(1e2), np.arange(len(gold))
    for _ in range(steps):                                                  # the log loss is convex in the factor, so its slope changes sign once
        b = np.exp((lo + hi) / 2)
        slope = ((softmax(b * z) * z).sum(1) - z[r, gold]).mean()
        lo, hi = (np.log(b), hi) if slope < 0 else (lo, np.log(b))
    return float(np.exp((lo + hi) / 2))


def answers(name, sizes=SIZES, versions=VERSIONS, calibrate=.25, clip=CLIP, draws=None, seed=3):
    """Log loss of the right option. A quarter of the questions calibrates, the rest stands in for the truth; a subject is a block."""
    s = stored(name)
    names, z, gold = [str(n) for n in s['names']], s['logp'].astype(float), s['gold'].astype(int)
    p = np.random.default_rng(seed).permutation(len(gold))
    cal, held = np.split(p, [round(calibrate * len(p))])
    pairs, counts, extra = [], [], []
    factor = [temperature(z[cal, k], gold[cal]) for k in range(len(names))]
    for version in versions:
        P = np.stack([softmax((factor[k] if version == 'recalibrated' else 1.) * z[:, k]) for k in range(len(names))], 1)
        right = P[np.arange(len(gold)), :, gold]
        L = -np.log(np.clip(right, clip, 1 - clip))
        t = tables(L[held], L[cal], names, s['block'][held], tournament(L[held], sizes, **({'draws': lambda n: draws} if draws else {})))
        tag = dict(data=name, tested=name, score='log loss', arm='language models', version=version)
        for q, keep in zip(t, (pairs, counts)):
            keep.append(q.assign(**tag)[[*tag, *q.columns]])
        extra += [tag | dict(model=m, loss=L[held, k].mean(), error=float((P[held, k].argmax(1) != gold[held]).mean()), slope=factor[k]) for k, m in enumerate(names)]
    return {'pairs': stack(pairs), 'counts': stack(counts), 'models': pd.DataFrame(extra)}


# ---------------------------------------------------------------- forecast intervals

SEASON = {'Yearly': 1, 'Quarterly': 4, 'Monthly': 12, 'Weekly': 1, 'Daily': 1, 'Hourly': 24}
WIDTHS = np.geomspace(.4, 6, 40)                                            # candidate factors on the half-width


def interval_score(low, high, y, alpha=.05):
    """Mean over the steps: width of the interval, plus 2 / alpha times any miss (Winkler score)."""
    s = (high - low) + 2 / alpha * np.maximum(low - y, 0) + 2 / alpha * np.maximum(y - high, 0)
    return np.nanmean(np.where(np.isnan(y), np.nan, s), axis=-1)


def seasonal_step(train, season):
    """Mean absolute change over one season within the known part of each series: the competition's yardstick."""
    v = train.to_numpy(float)
    return np.nanmean(np.abs(v[:, season:] - v[:, :-season]), axis=1)


def intervals(name, folder, calibrate=.25, seed=3):
    """One score per series and method, as published and with every method's widths rescaled on a quarter of the series.
    The factor is chosen per method and frequency for the smallest mean score, the interval's own version of recalibration."""
    folder = Path(folder)
    later = {f: read_steps(folder / 'Dataset/Test' / f'{f}-test.csv') for f in SEASON if (folder / 'Dataset/Test' / f'{f}-test.csv').exists()}
    ids = np.concatenate([t.index for t in later.values()])
    kind = np.repeat(list(later), [len(t) for t in later.values()])
    steps = max(t.shape[1] for t in later.values())
    y = np.vstack([np.pad(t.to_numpy(float), ((0, 0), (0, steps - t.shape[1])), constant_values=np.nan) for t in later.values()])
    unit = np.concatenate([seasonal_step(read_steps(folder / 'Dataset/Train' / f'{f}-train.csv').loc[t.index], SEASON[f]) for f, t in later.items()])
    info = pd.read_csv(folder / 'Dataset/M4-info.csv').set_index('M4id').loc[ids]
    block = pd.factorize(info['category'].astype(str) + ' ' + kind)[0]
    ok = unit > 0
    p = np.random.default_rng(seed).permutation(len(ids))
    cal = np.zeros(len(ids), bool)
    cal[p[:round(calibrate * len(p))]] = True
    names, plain, wide, factors, notes = [], [], [], [], {}
    for rar in sorted((folder / 'Prediction Intervals').glob('*.rar')):
        with tempfile.TemporaryDirectory() as tmp:
            low, high = (read_steps(f).reindex(ids).to_numpy(float)[:, :steps] for f in unpack(rar, tmp))
        low, high = (np.pad(v, ((0, 0), (0, steps - v.shape[1])), constant_values=np.nan) for v in (low, high))
        gaps = (np.isnan(low) | np.isnan(high)) & ~np.isnan(y)
        method = rar.stem.removeprefix('PIs-')
        method = f'entry {method}' if method.isdigit() else method                 # a bare 009 would come back from a table as the number 9
        if gaps.any(1).mean() > .001 or (high < low).any():
            notes[method] = f'left out: {int(gaps.any(1).sum())} series without a full interval, {int((high < low).any(1).sum())} with crossed limits'
            continue
        mid, half = (low + high) / 2, (high - low) / 2
        best, factor = np.empty(len(ids)), {}
        for f in later:
            here = kind == f
            r = [interval_score((mid - w * half)[here & cal & ok], (mid + w * half)[here & cal & ok], y[here & cal & ok]) / unit[here & cal & ok] for w in WIDTHS]
            factor[f] = float(WIDTHS[int(np.argmin([np.nanmean(v) for v in r]))])
            best[here] = interval_score((mid - factor[f] * half)[here], (mid + factor[f] * half)[here], y[here])
        names.append(method)
        factors.append([factor[f] for f in later])
        plain.append(interval_score(low, high, y) / unit)
        wide.append(best / unit)
    a, b = np.array(plain).T, np.array(wide).T
    ok &= np.isfinite(a).all(1) & np.isfinite(b).all(1)
    return (dict(names=np.array(names), plain=a[ok].astype(np.float32), rescaled=b[ok].astype(np.float32), calibration=cal[ok], block=block[ok].astype(np.int16), kind=kind[ok].astype('U9'),
                 kinds=np.array(list(later)), factors=np.array(factors)),
            {'methods': len(names), 'series': int(ok.sum()), 'left out': notes, 'series without a usable score': int((~ok).sum())})


def series(name, sizes=SIZES, versions=VERSIONS, draws=None):
    s = stored(name)
    names, cal = [str(n) for n in s['names']], s['calibration']
    pairs, counts, extra = [], [], []
    for version in versions:
        L = s['plain' if version == 'as trained' else 'rescaled'].astype(float)
        t = tables(L[~cal], L[cal], names, s['block'][~cal], tournament(L[~cal], sizes, **({'draws': lambda n: draws} if draws else {})))
        tag = dict(data=name, tested=name, score='interval score', arm='forecasts', version=version)
        for q, keep in zip(t, (pairs, counts)):
            keep.append(q.assign(**tag)[[*tag, *q.columns]])
        extra += [tag | dict(model=m, loss=L[~cal, k].mean(), slope=float(np.exp(np.log(s['factors'][k]).mean()))) for k, m in enumerate(names)]
    return {'pairs': stack(pairs), 'counts': stack(counts), 'models': pd.DataFrame(extra)}


def judged(p, c, version='as trained', without=None):
    """`score.rule`, or None where no pair has a clear order."""
    left = p[(p.version == version) & (p.z_blocks >= CLEAR_BLOCKS) & (p.worse != without) & (p.better != without)]
    return score.rule(p, c, version=version, without=without) if len(left) else None


def verdict(name, pairs, counts, say=print):
    """The two rules of the census for competitors that other groups published, and a third one, because here every pair comes from one data set:
    the first rule must also hold without the competitor that wins wrongly most often. -> 0 if all three hold"""
    p, c = (t.assign(arm='log loss', score='log loss') for t in (pairs, counts))                    # `score.rule` looks for these labels
    r, fixed = judged(p, c), judged(p, c, 'recalibrated')
    if r is None:
        say(f'{name}: no pair has a clear order')
        return 1
    k, h = r['pairs'], r['cases']
    winners = h.worse.value_counts()
    others = judged(p, c, without=winners.index[0]) if len(winners) else None
    rest = others['mean'].max() if others else 0.
    tests = [(r['common'], f'at least {score.MOSTLY_WRONG:g} % of clear pairs mostly wrong at one size up to 50', ', '.join(f'{v:.1f} % at {n[4:]}' for n, v in r['mean'].items())),
             (r['predicted'], f'size law within a factor of {score.WITHIN:g} for at least {100 * score.ENOUGH:g} % of them', f'{r["hits"]} of {len(h)}'),
             (bool(rest >= score.MOSTLY_WRONG), 'the first rule holds without the most frequent false winner', f'{rest:.1f} % at most' + (f', without {winners.index[0]}' if len(winners) else ''))]
    say(f'{name}: {len(k)} clear pairs of {len(set(k.worse) | set(k.better))} competitors; {len(h)} affected, '
        + (f'{len(fixed["cases"])} of {len(fixed["pairs"])} after recalibration\n' if fixed else 'no clear pair is left after recalibration\n'))
    for i, (ok, words, found) in enumerate(tests, 1):
        say(f'{i}. {words}:  {"met" if ok else "missed"}   {found}')
    ok = all(t[0] for t in tests)
    say('\nWrongly winning, number of pairs: ' + (', '.join(f'{m} {v}' for m, v in winners.items()) or 'none'))
    return 0 if ok else 1
