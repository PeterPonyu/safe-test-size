"""Made-up banner views in the layout of the real file: nothing from after a purchase is used, the size formula holds for rare outcomes, and the whole path runs."""
import numpy as np
import pandas as pd
import pytest

from smallsets import campaign_files as files, campaigns, law, more, store
from smallsets.analyse import observed_size
from smallsets.resample import t_values


def log(path, n=120_000, seed=0, scramble=False):
    rng = np.random.default_rng(seed)
    t = pd.DataFrame({'timestamp': np.sort(rng.integers(0, 30 * 86400, n)), 'uid': rng.integers(0, n // 3, n), 'campaign': rng.choice(np.array([111, 222, 333, 444, 555, 666, 777]), n, p=[.3, .2, .2, .1, .1, .06, .04])})
    for k in range(1, 10):
        t[f'cat{k}'] = rng.zipf(1.6, n) % 5000 * 7 + k
    logit = -3.6 + t.campaign.map(dict(zip([111, 222, 333, 444, 555, 666, 777], [0, .8, -.9, .4, 1.4, -2, 0]))) + 1.2 * (t.cat1 % 3 == 1) - .9 * (t.cat2 % 5 == 2)
    t['conversion'] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    t['click'] = (rng.random(n) < .3).astype(int)
    t['cost'], t['time_since_last_click'] = rng.exponential(1e-4, n), np.where(rng.random(n) < .5, -1, rng.integers(1, 10**6, n))
    after = {'conversion_timestamp': np.where(t.conversion == 1, t.timestamp + 5, -1), 'conversion_id': np.where(t.conversion == 1, rng.integers(1, 10**6, n), -1), 'attribution': t.conversion, 'click_pos': t.conversion - 1, 'click_nb': t.conversion * 2 - 1, 'cpo': t.conversion * .2}
    for c, v in after.items():
        t[c] = rng.permutation(v) if scramble else v
    t.to_csv(path, sep='\t', index=False)
    return t


def test_only_what_was_known(tmp_path):
    raw = log(tmp_path / 'a.tsv.gz', 30_000)
    log(tmp_path / 'b.tsv.gz', 30_000, scramble=True)
    (a, notes), (b, _) = (files.views('campaigns', tmp_path / f'{k}.tsv.gz') for k in 'ab')
    assert all(np.array_equal(a[k], b[k]) for k in a) and a['codes'].shape == (30_000, 16) and notes['campaigns'] == 7
    assert (a['codes'].max(0) < a['sizes']).all() and np.array_equal(a['y'], raw.conversion)
    fit = np.isin(a['day'], campaigns.FIT)
    often = raw.cat3[fit].value_counts()
    assert a['sizes'][3] == (often >= files.SEEN).sum() + 1 and ((a['codes'][:, 3] == 0) == raw.cat3.map(often).fillna(0).lt(files.SEEN)).all()
    u = raw.uid.value_counts().index[0]
    k = np.flatnonzero(raw.uid == u)
    assert a['numbers'][k, 3].tolist() == list(range(len(k))) and a['numbers'][k, 4].tolist() == [0, *np.cumsum(raw.click[k])[:-1]]


def test_past_rates_know_only_earlier_days():
    codes, day = np.array([[0], [0], [1], [0], [1], [0]]), np.array([0, 0, 1, 1, 2, 3])
    y = np.array([1, 0, 1, 1, 0, 0])
    r = files.past_rates(codes, y, day, last=1, pull=2)[:, 0]
    start = 2 * (1 / 1000) / 2
    one = 2 * (2 / 1002)
    two = 2 * (4 / 1004)
    assert r == pytest.approx([start, start, one / 2, (1 + one) / 4, (1 + two) / 3, (2 + two) / 5], rel=1e-5)


def rare(n=1_500_000, rate=.004, sure=1.45, seed=1):
    """An honest model and one that knows as much but is too sure: loss differences, outcomes."""
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 1.1, n)
    odds = lambda a: a - np.log(1 / rate - 1)
    p = 1 / (1 + np.exp(-odds(z - .6)))
    y = (rng.random(n) < p).astype(int)
    q = 1 / (1 + np.exp(-(sure * (odds(z - .6) - odds(0)) + odds(-.95 * sure ** 2 / 1.45))))
    return np.where(y == 1, np.log(p / q), np.log1p(-p) - np.log1p(-q)), y


def test_formula_for_rare_outcomes():
    x, y = rare()
    assert x.mean() > 0
    sizes = [round(e / y.mean()) for e in (1, 2, 5, 10, 20, 40, 80)]
    t = [t_values(x, n, 40_000 if n < 5000 else 20_000, n) for n in sizes]
    from scipy import stats
    c = [stats.t.ppf(1 - .005 / 2, n - 1) for n in sizes]
    seen = observed_size(sizes, [(a < -b).sum() for a, b in zip(t, c)], [(a > b).sum() for a, b in zip(t, c)], [len(a) for a in t])
    d = campaigns.reversal(x, y)
    assert np.isfinite(seen) and .5 < law.size(d, .005) / seen < 2, (seen * y.mean(), law.size(d, .005) * y.mean())
    v, w = campaigns.squeeze(x, y)
    assert w.sum() == pytest.approx(1) and (v * w).sum() == pytest.approx(x.mean()) and len(v) < 1100


def test_formula_agrees_with_the_census_where_outcomes_are_common():
    rng = np.random.default_rng(3)
    x = np.where(rng.random(400_000) < .1, 1.6, -.12) + rng.normal(0, .05, 400_000)
    y = (x > .8).astype(int)
    assert campaigns.reversal(x, y) == pytest.approx(law.reversal(x), rel=.05)


@pytest.fixture(scope='module')
def trained(tmp_path_factory):
    home, old = tmp_path_factory.mktemp('ads'), (store.PREDICTIONS, files.BATCH)
    store.PREDICTIONS, files.BATCH = home, 500                                                                          # a hundred times fewer views than in the real file
    log(home / 'a.tsv.gz')
    store.save_arrays(home / 'campaigns.npz', **files.views('campaigns', home / 'a.tsv.gz')[0])
    chosen = {}
    for k, kind in enumerate(campaigns.KINDS):
        a, notes = files.train(f'campaigns-{k:02d}', 'campaigns', kind, tries=1, threads=4)
        store.save_arrays(home / f'campaigns-{k:02d}.npz', **a)
        chosen[kind] = notes['chosen']
    yield home, chosen
    store.PREDICTIONS, files.BATCH = old


def test_every_model_learns_something(trained):
    home, chosen = trained
    y, campaign, day, L, L_cal, y_cal, slope = campaigns.load('campaigns')
    m = dict(zip(campaigns.KINDS, L.mean(0)))
    assert set(np.unique(day)) == set(range(22, 30)) and len(y_cal) == len(L_cal)
    assert m['campaign rate'] < m['base rate'] and all(m[k] < m['base rate'] for k in campaigns.KINDS[2:]) and sum(m[k] < m['campaign rate'] for k in campaigns.KINDS[2:]) >= 5, m
    assert all(set(v) == {'log loss', 'AUC'} for v in chosen.values())
    again = campaigns.load('campaigns', version='recalibrated')
    assert np.allclose(again[6][1:], slope[1:]) and again[4].mean(0)[8] <= L_cal.mean(0)[8] + 1e-9                         # the line through the log-odds cannot make the calibrating days worse


def test_the_whole_path(trained):
    r = [campaigns.ad_compare('campaigns', a, v, draws=3000) for a in campaigns.ARMS for v in campaigns.VERSIONS]
    pairs, counts = (more.stack([x[k] for x in r]) for k in ('pairs', 'counts'))
    tests = more.stack([campaigns.ad_repair('campaigns', part=k, of=3, draws=3000)['tests'] for k in range(3)])
    sets = campaigns.ad_sets('campaigns', 'log loss', 'as trained')['sets']
    says = []
    bad = campaigns.verdict(pairs, counts, tests, sets, says.append)
    text = '\n'.join(says)
    assert bad == text.count('missed') and 'clear pairs of 10 models' in text and '4b.' in text, text
    s = sets[(sets.sets == 'campaign') & (sets.alpha == .05)].groupby(['worse', 'better']).number.sum()
    assert (s <= 7).all() and (s >= 5).all()
