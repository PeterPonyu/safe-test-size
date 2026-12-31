"""The reader of public tables, on made-up files."""
import json

import numpy as np
import pandas as pd
import pytest

from smallsets import data, public


def fact(number, name, rows=30_000, columns=10):
    return dict(number=number, name=name, version=1, rows=rows, columns=columns, suites=[], address='', target='y')


def test_the_rule_keeps_the_largest_version_and_drops_what_it_says():
    kept = public.choose([fact(1, 'Wine'), fact(2, 'wine', rows=40_000), fact(3, 'small', rows=19_999), fact(4, 'wide', columns=201), fact(5, 'adult'), fact(6, 'california'), fact(7, 'houses')])
    assert [f['number'] for f in kept] == [7, 2]


def test_outcomes():
    y, what = public.binary(pd.Series(['no'] * 7 + ['yes'] * 3))
    assert y.sum() == 3 and what == 'yes'                                                # the rarer of two
    y, what = public.binary(pd.Series(list('aaaabbbccd'), dtype='category'))
    assert y.sum() == 4 and what.startswith('a')                                         # the most frequent of several
    y, _ = public.binary(pd.Series([1, 2, 3, 4, 100]))
    assert y.tolist() == [0, 0, 0, 1, 1]                                                 # a number: above the median
    y, _ = public.binary(pd.Series(pd.Categorical([1, 1, 1, 2, 2, 3])))
    assert y.sum() == 3                                                                  # class labels written as numbers are classes


@pytest.fixture
def folder(tmp_path, monkeypatch):
    rng, n = np.random.default_rng(0), 21_000
    x = rng.normal(size=n)
    d = pd.DataFrame({'x': x, 'whole': rng.integers(0, 9, n).astype(np.uint8), 'kind': pd.Categorical(rng.choice(list('abc'), n)), 'flag': rng.random(n) < .5, 'same': 1., 'row': np.arange(n), 'y': np.where(x + rng.normal(size=n) > 0, 'up', 'down')})
    d.loc[rng.choice(n, 500, False), 'x'] = np.nan
    d.loc[rng.choice(n, 500, False), 'kind'] = np.nan
    d.to_parquet(tmp_path / '12.pq')
    (tmp_path / 'tables.json').write_text(json.dumps({'tables': [fact(12, 'made up') | {'ignore': ['row']}]}))
    monkeypatch.setattr(public, 'HOME', tmp_path)
    monkeypatch.setattr(public, 'SOURCE', tmp_path / 'tables.json')
    return d


def test_a_table_is_split_once_and_leaks_nothing(folder):
    d = public.load('made up')
    assert d.features == ('x', 'whole', 'kind', 'flag') and d.categorical == (2, 3)       # no outcome, no row number, no constant column
    assert [len(p) for p in (d.train, d.calibrate, d.held)] == [data.TRAIN, data.CALIBRATE, 12_000]
    assert np.isfinite(np.vstack([d.train.X, d.calibrate.X, d.held.X])).all()
    assert set(np.unique(d.train.X[:, 2])) == {-1, 0, 1, 2}
    assert len(np.unique(d.held.block)) == public.STRETCHES


def test_models_run_on_it(folder):
    a, notes = public.table('made up', tries=1)
    assert a['held|log loss'].shape == (12_000, 9) and np.isfinite(a['held|log loss']).all()
    assert ((a['held|log loss'][:, 1] > .5) == a['y_held']).mean() > .7
    assert notes['data']['columns'] == 4
