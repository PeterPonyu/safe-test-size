"""The study of failure data on a made-up table"""
import json

import numpy as np
import pandas as pd
import pytest

from smallsets import failures as F, stages, store


@pytest.fixture
def table(tmp_path, monkeypatch):
    """12,000 units, one in twelve fails; two features tell something, one is a code, one has gaps"""
    r = np.random.default_rng(0)
    n = 12_000
    a, b, c = r.normal(size=n), r.normal(size=n), r.integers(0, 4, n).astype(float)
    y = (r.random(n) < 1 / (1 + np.exp(2.9 - 1.2 * a - .6 * (c == 2)))).astype(np.int8)
    b[r.random(n) < .1] = np.nan
    np.savez(tmp_path / 'made-up.npz', X=np.column_stack([a, b, c]), y=y, block=np.arange(n) // 60, codes=np.array([2]), names=np.array(['a', 'b', 'c']))
    monkeypatch.setattr(F, 'HOME', tmp_path)
    monkeypatch.setattr(F, 'SOURCE', [tmp_path / 'list.json'])
    (tmp_path / 'list.json').write_text(json.dumps(dict(tables=[dict(name='made up', field='made', file='made-up.npz', failed=float(y.mean()))])))
    monkeypatch.setattr(store, 'PREDICTIONS', tmp_path / 'store')
    monkeypatch.setattr(store, 'RESULTS', tmp_path / 'results')
    return y


def test_the_split_and_the_gaps(table):
    d = F.load('made up')
    assert [len(p) for p in (d.train, d.calibrate, d.held)] == [6000, 3000, 3000] and d.categorical == (2,) and np.isfinite(d.train.X).all() and np.isfinite(d.held.X).all()
    assert abs(d.train.y.mean() - table.mean()) < .02


def test_one_table_from_start_to_verdict(table, monkeypatch):
    names = ('base rate', 'logistic regression', 'nearest neighbours')                     # the engine with three quick families in place of nine

    def quick(d, others=(), tries=2):
        r, out = np.random.default_rng(1), {}
        s = [1 / (1 + np.exp(2.9 - 1.2 * p.X[:, 0] - .6 * (p.X[:, 2] == 2))) for p in (d.calibrate, d.held)]
        for arm in ('log loss', 'accuracy', 'defaults'):
            out[arm] = tuple(np.column_stack([np.full(len(v), d.train.y.mean()), v, np.clip(v * np.exp(r.normal(0, 1.2, len(v))), 1e-4, .97)]).astype(np.float32) for v in s)
        return out, {}
    monkeypatch.setattr(F.models, 'predict', quick)
    monkeypatch.setattr(F.models, 'NAMES', names)
    F.run('made up', small=True)
    z = np.load(stages.prediction_file('made up'))
    assert z['held|log loss'].shape == (3000, 3)
    got = {k: F.gather(k) for k in ('pairs', 'counts', 'tests', 'ties', 'ahead', 'trust', 'rarer')}
    assert set(got['ahead'].data) == {'made up'} and got['ahead'].mistakes_worse.between(0, 1).all()
    v = F.verdict(*(got[k] for k in ('pairs', 'counts', 'tests', 'ties', 'ahead', 'trust', 'rarer')))
    assert list(v['statements']) == ['1 size', '2 count', '3 plans', '4 bound', '5 tie', '6 borrowed', '7 three mistakes'] and v['clear'] >= 2
    assert 0 <= v['plans']['made up']['200 units, rare'] <= 100
    F.judge()
    assert json.loads((store.RESULTS / 'verdicts/failures.json').read_text())['clear'] == v['clear']


def test_an_unfinished_study_is_not_read(table):
    with pytest.raises(SystemExit):
        F.judge()


def test_made_up_verdicts():
    """The criteria on tables written by hand: a wrong size, too many wrong leaders"""
    names = [('t', f'w{k}', f'b{k}') for k in range(4)]
    pairs = pd.DataFrame([dict(data=d, arm='log loss', version='as trained', score='log loss', worse=w, better=b, z_blocks=9., **{'law_0.005': 100., 'observed_0.005': 100. if k < 3 else 900.}) for k, (d, w, b) in enumerate(names)])
    counts = pd.DataFrame([dict(data=d, arm='log loss', version='as trained', score='log loss', worse=w, better=b, n=n, alpha=a, draws=1000, wrong=60 if n < 60 else 0, right=5 if n < 60 else 300)
                           for d, w, b in names for n in (10, 20, 50, 1000) for a in (.05, .005)])
    tests = pd.DataFrame([dict(data=d, worse=w, better=b, test=t, n=n, alpha=.05, draws=1000, wrong={'t-test': 60}.get(t, 10), right={'t-test': 20}.get(t, 50)) for d, w, b in names for n in (10, 20, 50) for t in ('t-test', 'borrowed shape', 'tie')])
    ahead = pd.DataFrame([dict(data=d, worse=w, better=b, mistakes_worse=.1, exponent=.1, root=1., draws=1000, ratio=2., leads_10=.1, fixed_50=.4, **{f'ever_{k}': .01 for k in (1, 2, 3, 5, 10, 20, 30)},
                               **{f'leads_{k}': .1 for k in (1, 2, 3, 5, 20, 30)}, **{f'fixed_{n}': .4 for n in (10, 200)}) for d, w, b in names])
    trust = pd.DataFrame([dict(data=d, worse=w, better=b, n=n, size=n, alpha=.05, draws=1000, least=m, wrong=60 if m == 0 else 5, right=20, mistakes_worse=.1) for d, w, b in names for n in (10, 20, 50) for m in (0, 3)])
    rare = pd.DataFrame([dict(data=d, worse=w, better=b, own=.1, rate=r, same_order=True, failures_10=.12, units_200=.1 if r == .1 else .6) for d, w, b in names for r in (.1, .001)])
    v = F.verdict(pairs, counts, tests, tests, ahead, trust, rare)
    assert v['demanding'] == 4 and v['within'] == 3 and v['middle_mistakes'] == 10
    assert v['statements'] == {'1 size': False, '2 count': True, '3 plans': True, '4 bound': True, '5 tie': True, '6 borrowed': True, '7 three mistakes': True}
    v = F.verdict(pairs, counts, tests, tests.assign(wrong=40), ahead, trust.assign(wrong=60), rare.assign(units_200=.1))
    assert not v['statements']['3 plans'] and not v['statements']['5 tie'] and not v['statements']['7 three mistakes']


def test_rarer_failures_against_a_direct_simulation():
    """One pair, rate 2 %: the program with its sums drawn beforehand against drawing every unit"""
    from smallsets import rarer as R
    r = np.random.default_rng(3)
    fail, one = np.log(r.lognormal(0, .8, 500)) + .25, r.normal(-.004, .02, 4000)
    some = R._sums(one, 32, 20_000, 1)
    U, K = R._plans(fail, one, some, R._sums(some, 32, 20_000, 2), .02, np.array([50, 1500]), np.array([3, 10]), 20_000, 5)
    B = 4000
    hit = r.random((B, 1500)) < .02
    x = np.where(hit, r.choice(fail, (B, 1500)), r.choice(one, (B, 1500))).cumsum(1)
    assert abs((x[:, 49] < 0).mean() - U[0]) < .03 and abs((x[:, -1] < 0).mean() - U[1]) < .03
    k = hit.cumsum(1)
    for c, m in enumerate((3, 10)):
        reached = k[:, -1] >= m
        at = (k >= m).argmax(1)
        assert reached.mean() > .99 and abs((x[np.arange(B), at] < 0)[reached].mean() - K[c]) < .03
    p = R.corrected(np.array([.2, .5]), .2, .05)
    assert np.allclose(p / (1 - p), np.array([.25, 1.]) * (.05 / .95) / (.2 / .8))
