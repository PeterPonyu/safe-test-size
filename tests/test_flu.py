"""Two made-up flu archives in the layout of the real ones: what is read, what is left out, and whether the rules see what was put in."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from smallsets import flu, flu_files, more, store

REGIONS = ['US National', *(f'HHS Region {k}' for k in range(1, 11))]


def network(path, seed=0, seasons=range(2010, 2018), rare=.07):
    """`calm` is honest. `sure` gains a little in most weeks and loses a lot in few: worse in the long run, better in most seasons. `weak` is plainly worse.
    `late` misses a season. The last season must not be used."""
    rng, rows = np.random.default_rng(seed), []
    weeks = [(0, w) for w in range(43, 53)] + [(1, w) for w in range(1, 19)]
    for s in seasons:
        for place in REGIONS:
            for h in (1, 2, 3, 4):
                base = -1.2 - .1 * h + rng.normal(0, .3, len(weeks))
                says = {'calm': base, 'sure': np.where(rng.random(len(weeks)) < rare, -np.inf, base + .3 + rng.normal(0, .05, len(weeks))), 'weak': base - .5 + rng.normal(0, .4, len(weeks))}
                if s != 2012:
                    says['late'] = base
                for m, v in says.items():
                    rows += [(m, s + up, w, f'{s}/{s + 1}', k, place, f'{h} wk ahead', x - .4, min(x, 0)) for k, ((up, w), x) in enumerate(zip(weeks, v))]
            rows += [(m, s, 43, f'{s}/{s + 1}', 0, place, 'Season onset', -1., -1.) for m in ('calm', 'sure', 'weak')]
    pd.DataFrame(rows, columns=['Model', 'Year', 'Epiweek', 'Season', 'Model Week', 'Location', 'Target', 'Score', 'Multi bin score']).to_csv(path, index=False)


def test_the_old_archive(tmp_path, monkeypatch):
    monkeypatch.setattr(store, 'PREDICTIONS', tmp_path / 'store')
    network(tmp_path / 'scores.csv')
    a, notes = flu_files.old_scores('flu-old', tmp_path / 'scores.csv')
    assert list(a['names']) == ['calm', 'sure', 'weak'] and notes['left out'] == {'late': 0.} and len(a['season']) == 77 and sorted(set(a['season'])) == list(range(2010, 2017))
    raw = pd.read_csv(tmp_path / 'scores.csv').query("Model == 'weak' and Season == '2013/2014' and Location == 'HHS Region 4' and Target == '2 wk ahead'")
    k = [i for i in range(77) if a['season'][i] == 2013 and a['place'][i] == 'HHS Region 4'][0]
    assert np.allclose(a['loss'][0, 1, k, :, 2], -raw['Multi bin score']) and np.allclose(a['loss'][1, 1, k, :, 2], -raw['Score']) and a['loss'].max() == 10            # in the order of the weeks
    store.save_arrays(tmp_path / 'store/flu-old.npz', **a)
    r = flu.seasons('flu-old')
    q = r['sets'].query("score == 'official' and alpha == .05").set_index(['data', 'worse', 'better', 'test'])
    one = ('flu-old 1', 'sure', 'calm')
    assert q.loc[(*one, 't-test'), 'wrong'] >= 8 > 3 >= q.loc[(*one, 't-test'), 'right'] and q.loc[(*one, 'mirror'), 'wrong'] < 3
    assert q.loc[(*one, 'borrowed from other seasons'), 'wrong'] <= 2 and q.loc[('flu-old 1', 'weak', 'calm', 't-test'), 'right'] > 70
    bad = flu.upside_down(r['sets'])
    assert bad.groupby(['worse', 'better']).sum().to_dict() == {('sure', 'calm'): 4, ('weak', 'calm'): 0} and not flu.upside_down(r['sets'], 'mirror').any()
    t = [flu.drawn('flu-old', h, part=k, of=2, sizes=(10, 20, 28, 50, 80, 160, 320), draws=4000) for h in (1, 2, 3, 4) for k in (0, 1)]
    pairs, counts = (more.stack([x[k] for x in t if len(x[k])]) for k in ('pairs', 'counts'))
    assert len(pairs) == len(r['comparisons']) >= 16
    says = []
    bad = flu.verdict('flu-old', r['sets'], pairs, counts, says.append)
    text = '\n'.join(says)
    assert all(f'met     {k}.' in text for k in ('1a', '1b', '3a', '3b', '4a', '4b', '4c')) and '4 of 4; of the others 0 of 4' in text, text
    assert bad == text.count('missed') == 1 and 'missed  1c.' in text                                                       # the only model that is wrongly ahead is left out


def test_seasons_that_differ_are_not_blamed_on_the_shape(tmp_path, monkeypatch):
    """One model is a little better in most seasons and regions and much worse in a few whole ones, with even scores inside each: upside down, but not in random sets of weeks."""
    monkeypatch.setattr(store, 'PREDICTIONS', tmp_path / 'store')
    rng = np.random.default_rng(4)
    place, season = np.tile([str(k) for k in range(11)], 7), np.repeat(np.arange(2010, 2017), 11)
    gap = np.where(np.arange(77) % 11 < 4, 1.6, -.3)                                                                      # what `moody` loses per week in each test set
    L = np.zeros((2, 4, 77, 30, 2), np.float32)
    L[..., 1] = gap[:, None] + rng.normal(0, .5, (2, 4, 77, 30))
    store.save_arrays(tmp_path / 'store/flu-old.npz', names=np.array(['calm', 'moody']), scores=np.array(['official', 'single bin']), horizons=np.arange(1, 5), season=season, place=place, loss=L)
    r = flu.seasons('flu-old')
    bad = flu.upside_down(r['sets'])
    assert len(bad) and bad.all()
    c = more.stack([flu.drawn('flu-old', h, sizes=(28,), draws=20_000)['counts'] for h in (1, 2, 3, 4)])
    assert not flu.by_chance_of_the_draw(c).any()


def test_nothing_upside_down_without_rare_failures(tmp_path, monkeypatch):
    monkeypatch.setattr(store, 'PREDICTIONS', tmp_path / 'store')
    network(tmp_path / 'scores.csv', rare=0.)
    store.save_arrays(tmp_path / 'store/flu-old.npz', **flu_files.old_scores('flu-old', tmp_path / 'scores.csv')[0])
    assert not flu.upside_down(flu.seasons('flu-old')['sets']).any()


def by_intervals(q, y):
    """The definition in the literature: median and 11 central intervals."""
    total = .5 * abs(y - q[11])
    for k in range(11):
        a, lo, hi = 2 * flu.LEVELS[k], q[k], q[22 - k]
        total += a / 2 * ((hi - lo) + 2 / a * max(lo - y, 0) + 2 / a * max(y - hi, 0))
    return total / 11.5


def test_interval_score():
    rng = np.random.default_rng(1)
    q = np.sort(rng.normal(size=(50, 23)), 1)
    y = rng.normal(size=50) * 2
    assert np.allclose(flu.interval_score(q, y), [by_intervals(*v) for v in zip(q, y)])


def test_window_score():
    """Against the exact answer for a forecast that is normal on the log scale, and by hand for a forecast of whole numbers with ties."""
    z = stats.norm.ppf(flu.LEVELS)
    y = np.array([60., 100., 101., 130., 180.])
    exact = stats.norm.cdf((np.log1p(y) + .1 - 4.6) / .3) - stats.norm.cdf((np.log1p(y) - .1 - 4.6) / .3)
    assert np.allclose(flu.window_score(np.expm1(4.6 + .3 * np.tile(z, (5, 1))), y), -np.log(exact), atol=.06)
    far = flu.window_score(np.expm1(4.6 + .3 * np.tile(z, (4, 1))), np.array([200., 300., 400., 1e6]))                        # beyond the last quantile the loss grows, up to the floor
    assert (np.diff(far) > 0).all() and far[-1] == 10
    q = np.r_[np.zeros(8), np.ones(8), 2, 2, 3, 3, 4, 5, 6][None]
    assert flu.window_score(q, np.array([0.])) == pytest.approx(-np.log(flu.LEVELS[7] + .05 * np.log(1.5) / np.log(2)), rel=1e-6)       # all that lies at zero, and the line towards one up to half a case
    inside = lambda x: float(flu.below(np.log1p(q), np.log1p(np.array([x])))[0])
    assert inside(1.) == pytest.approx(flu.LEVELS[15]) and inside(.999) < flu.LEVELS[8] and inside(5.) == pytest.approx(.975) and inside(6.) == pytest.approx(.99) and .99 < inside(7.) < 1


def hub(home, rng):
    """Eleven models, three places, three seasons of 22 weeks. `short` hands in too rarely, `narrow` only for one place."""
    places = {'US': 3e8, '01': 5e6, '02': 7e5}
    (home / 'target-data').mkdir(parents=True), (home / 'auxiliary-data').mkdir()
    pd.DataFrame({'abbreviation': ['US', 'AL', 'AK'], 'location': list(places), 'population': [int(v) for v in places.values()]}).to_csv(home / 'auxiliary-data/locations.csv', index=False)
    days = [d.strftime('%Y-%m-%d') for s in ('2023-11-18', '2024-11-23', '2025-11-22') for d in pd.date_range(s, periods=22, freq='7D')]
    ends = sorted({(pd.Timestamp(d) + pd.Timedelta(days=7 * h)).strftime('%Y-%m-%d') for d in days for h in range(4)})
    truth = {(p, d): float(rng.poisson(v / 1e6 * 20 + 3)) for p, v in places.items() for d in [*ends, '2024-06-01']}
    pd.DataFrame([(d, p, 'x', v, 0.) for (p, d), v in truth.items()], columns=['date', 'location', 'location_name', 'value', 'weekly_rate']).to_csv(home / 'target-data/target-hospital-admissions.csv', index=False)
    for m in (*(f'team{k}-m' for k in range(9)), 'short-m', 'narrow-m'):
        (home / 'model-output' / m).mkdir(parents=True)
        for n, d in enumerate(days):
            if m == 'short-m' and n % 2:
                continue
            rows = []
            for p in places if m != 'narrow-m' else ['US']:
                for h in range(-1, 4):
                    c, w = truth.get((p, (pd.Timestamp(d) + pd.Timedelta(days=7 * h)).strftime('%Y-%m-%d')), 9.), rng.uniform(.1, .5)
                    q = np.sort(np.maximum(0, np.round(c * np.exp(w * rng.normal(size=23)))))
                    rows += [(d, h, 'wk inc flu hosp', '', p, 'quantile', f'{a:g}', v) for a, v in zip(flu.LEVELS, q)] + [(d, h, 'wk inc flu hosp', '', p, 'quantile', '0.995', 1e9), (d, h, 'wk flu hosp rate change', '', p, 'pmf', 'stable', 1.)]
            t = pd.DataFrame(rows, columns=['reference_date', 'horizon', 'target', 'target_end_date', 'location', 'output_type', 'output_type_id', 'value'])
            if m == 'team3-m':
                t.to_parquet(home / 'model-output' / m / f'{d}-{m}.parquet')
            else:
                t.to_csv(home / 'model-output' / m / f'{d}-{m}.csv', index=False)
    return truth, days


def test_the_new_archive(tmp_path):
    truth, days = hub(tmp_path, np.random.default_rng(2))
    a, notes = flu_files.new_scores('flu-new', tmp_path)
    assert list(a['names']) == [f'team{k}-m' for k in range(9)] and a['loss'].shape == (3, 4, 9, 22, 9) and 'narrow-m' in notes['left out']
    assert notes['targets per season'] == {2023: 22 * 4 * 3 - 3, 2024: 22 * 4 * 3, 2025: 22 * 4 * 3}                    # 4 May 2024: reporting was voluntary, so the last date has no third week
    gone = np.argwhere(np.isnan(a['loss'][0, ..., 0]))
    assert [tuple(g[[0, 2]]) for g in gone] == [(3, 21)] * 3 and {int(a['season'][g[1]]) for g in gone} == {2023} and np.isfinite(a['loss']).sum() == 3 * 9 * (264 * 3 - 3)
    for m, ext in (('team0-m', 'csv'), ('team3-m', 'parquet')):
        d, h, p = days[25], 2, '01'
        f = tmp_path / 'model-output' / m / f'{d}-{m}.{ext}'
        t = (pd.read_csv(f, dtype=str) if ext == 'csv' else pd.read_parquet(f)).astype({'value': float, 'horizon': int})
        q = t[(t.location == p) & (t.horizon == h) & (t.output_type == 'quantile') & (t.output_type_id != '0.995')].value.to_numpy()
        y = truth[p, (pd.Timestamp(d) + pd.Timedelta(days=14)).strftime('%Y-%m-%d')]
        k = [i for i in range(9) if a['season'][i] == 2024 and a['place'][i] == p][0]
        got = a['loss'][:, 2, k, 3, list(a['names']).index(m)]
        assert got == pytest.approx([by_intervals(np.log1p(q), np.log1p(y)), by_intervals(q, y) / 5e6 * 1e5, flu.window_score(q[None], np.array([y]))[0]], rel=1e-5)
