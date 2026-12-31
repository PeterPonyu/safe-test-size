"""Public tables from the standard benchmark suites, all read in the same way. Which ones: `sources/tables.json`, made by `sources/make_tables.py`.

table    nine model families once per table -> predictions for every calibration and held-out row (the same models and searches as in the census)
"""
import os
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, models

CODE = {'table': ('public', 'data', 'models', 'losses')}
PREPARES = ('table',)
HOME = Path(os.environ.get('DATA_FOLDER', 'data')) / 'openml-tables'
SOURCE = Path(__file__).parent / 'sources/tables.json'
LEAST, WIDEST, STRETCHES = 20_000, 200, 200                    # rows, columns; the file is cut into this many stretches of neighbouring rows, each a block
CENSUS = r'adult|census|^acs|folktables'                         # the census has its own experiment
TWICE = {'california': 'houses'}                                 # the same data under a second name


def listed():
    return {t['name']: t for t in json.loads(SOURCE.read_text())['tables']} if SOURCE.exists() else {}


def choose(facts):
    """facts: [(number, name, version, rows, columns, suites, address, target, md5)]. One version per name, the one with the most rows; the lower number on a tie."""
    ok = [f for f in facts if f['rows'] >= LEAST and f['columns'] <= WIDEST and not re.search(CENSUS, f['name'], re.I) and f['name'] not in TWICE]
    best = {}
    for f in sorted(ok, key=lambda f: (-f['rows'], f['number'])):
        best.setdefault(re.sub(r'[^a-z0-9]', '', f['name'].lower()), f)
    return sorted(best.values(), key=lambda f: f['name'].lower())


def binary(v):
    """Two values: the rarer one is the event. More classes: the most frequent one against all others. Numbers: above the median. -> events, in words"""
    kinds = v.nunique()
    if kinds > 2 and pd.api.types.is_numeric_dtype(v) and not isinstance(v.dtype, pd.CategoricalDtype):
        return (v > v.median()).to_numpy(np.int8), 'above the median'
    c = v.astype(str).value_counts()
    event = c.index[1] if kinds == 2 else c.index[0]
    return (v.astype(str) == event).to_numpy(np.int8), f'{event} against the rest' if kinds > 2 else str(event)


def load(name, seed=3):
    t = listed()[name]
    d = pd.read_parquet(HOME / f'{t["number"]}.pq')
    d = d[d[t['target']].notna()].reset_index(drop=True)
    y, _ = binary(d[t['target']])
    left_out = [t['target'], *t.get('ignore', [])]
    d = d.drop(columns=[c for c in left_out if c in d.columns])
    d = d.loc[:, d.nunique() > 1]
    codes = [i for i, c in enumerate(d.columns) if not pd.api.types.is_numeric_dtype(d[c]) or d[c].dtype == bool]
    X = np.empty(d.shape)
    p = np.random.default_rng(seed).permutation(len(y))
    for i, c in enumerate(d.columns):
        v = pd.factorize(d[c].astype(str).where(d[c].notna()))[0].astype(float) if i in codes else d[c].to_numpy(float, na_value=np.nan)
        known = v[p[:data.TRAIN]][np.isfinite(v[p[:data.TRAIN]])]
        X[:, i] = np.where(np.isfinite(v), v, np.median(known) if len(known) else 0.)      # a missing number becomes the median of the training rows; a missing category is a code of its own
    block = np.arange(len(y)) * STRETCHES // len(y)
    cut = np.cumsum([0, data.TRAIN, data.CALIBRATE, data.HELD])
    parts = [data.Part(X[i], y[i], block[i]) for i in (p[a:b] for a, b in zip(cut, cut[1:]))]
    return data.DataSet(name, tuple(d.columns), tuple(codes), *parts)


def table(name, tries=models.TRIES):
    d = load(name)
    p, chosen = models.predict(d, (), tries)
    a = dict(names=np.array(models.NAMES), y_calibrate=d.calibrate.y, y_held=d.held.y, block_held=d.held.block)
    for arm, (cal, held) in p.items():
        a[f'calibrate|{arm}'], a[f'held|{arm}'] = cal, held
    return a, {'settings': chosen, 'data': {'rows': {k: len(getattr(d, k)) for k in ('train', 'calibrate', 'held')}, 'columns': len(d.features), 'share positive': round(float(d.held.y.mean()), 4)}}


def verdict(pairs, counts, say=print):
    """The three criteria for the public tables (CRITERIA.md): those of the census, and the first one also without the family that wins wrongly most often. -> 0 if all are met"""
    from . import score
    score.show('tables', pairs, counts, say)
    r = score.rule(pairs, counts)
    most = r['cases'].worse.value_counts()
    left = score.rule(pairs, counts, without=most.index[0]) if len(most) else r
    third = bool(left['mean'].max() >= score.MOSTLY_WRONG)
    say(f'\nthe three criteria\n  1. {"met" if r["common"] else "missed"}   2. {"met" if r["predicted"] else "missed"}   3. {"met" if third else "missed"} ({left["mean"].max():.1f} % at most, without {most.index[0] if len(most) else "nobody"})')
    say(f'  it happens in {r["cases"].data.nunique()} of {r["pairs"].data.nunique()} tables')
    go = r['common'] and r['predicted'] and third
    return 0 if go else 1
