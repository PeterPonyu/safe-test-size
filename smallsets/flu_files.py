"""Reads the two archives of flu forecasts. Which models and weeks count, and how they are scored, stands in `flu.py`.

old_scores   FluSight Network, 2010/11 to 2016/17: the published log scores -> losses by score, horizon, region and season, week and model
new_scores   CDC FluSight hub, 2023/24 to 2025/26: every published forecast, scored here -> the same kind of array
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .flu import COVERED, FLOOR, LEVELS, NEW_SEASONS, OLD_SEASONS, VOLUNTARY, complete, interval_score, window_score

CODE = {'old_scores': ('flu_files', 'flu'), 'new_scores': ('flu_files', 'flu')}
PREPARES = ('old_scores', 'new_scores')


def dense(t, names, scores, horizons):
    """t: one row per model, season, place, week and horizon, with one column of losses per score. -> arrays with nan where a model has no forecast.
    `week` counts within the season."""
    sets = t[['season', 'place']].drop_duplicates().sort_values(['season', 'place']).reset_index(drop=True)
    at = {(s, p): k for k, (s, p) in enumerate(zip(sets.season, sets.place))}
    A = np.full((len(scores), len(horizons), len(sets), int(t.week.max()) + 1, len(names)), np.nan, np.float32)
    where = t.horizon.map({h: k for k, h in enumerate(horizons)}).to_numpy(), np.array([at[k] for k in zip(t.season, t.place)]), t.week.to_numpy(), t.model.map({m: k for k, m in enumerate(names)}).to_numpy()
    for k, c in enumerate(scores):
        A[k][where] = t[c].to_numpy(np.float32)
    return dict(names=np.array(names), scores=np.array(scores), horizons=np.array(horizons), season=sets.season.to_numpy(np.int16), place=sets.place.to_numpy('U40'), loss=A)


def old_scores(name, path):
    """scores.csv of the FluSight Network. The official score adds up the probability of all values close to the truth (`Multi bin score`); the plain one is kept next to it."""
    t = pd.read_csv(path, dtype={'Season': str, 'Location': str, 'Target': str, 'Model': str})
    t = t.rename(columns={'Model': 'model', 'Location': 'place', 'Epiweek': 'epiweek', 'Year': 'year'})
    t['horizon'] = pd.to_numeric(t.Target.str.extract(r'^\s*([1-4])\s*wk ahead', flags=re.I)[0])
    t['season'] = pd.to_numeric(t.Season.str.extract(r'(\d{4})')[0])
    t = t[t.horizon.notna() & t.season.isin(OLD_SEASONS)].astype({'horizon': int, 'season': int})
    for c, new in (('Multi bin score', 'official'), ('Score', 'single bin')):
        v = pd.to_numeric(t[c], errors='coerce')
        if v.max() > 1e-6:
            raise ValueError(f'{c}: a log score above zero')
        t[new] = -v.clip(lower=-FLOOR)
    if t.place.nunique() != 11:
        raise ValueError(f'{t.place.nunique()} regions instead of 11')
    key = ['model', 'season', 'place', 'year', 'epiweek', 'horizon']
    twice = t.duplicated(key, keep=False)
    if twice.any() and (t[twice].groupby(key)[['official', 'single bin']].agg(np.ptp) > 1e-6).any(axis=None):
        raise ValueError(f'{int(twice.sum())} rows for the same forecast with different scores')
    t = t.drop_duplicates(key)
    order = t[['season', 'year', 'epiweek']].drop_duplicates().sort_values(['season', 'year', 'epiweek'])
    order['week'] = order.groupby('season').cumcount()
    t = t.merge(order, on=['season', 'year', 'epiweek'])
    t, names, notes = complete(t, ['official', 'single bin'])
    return dense(t, names, ['official', 'single bin'], [1, 2, 3, 4]), notes


def season_of(day):
    y, m = int(day[:4]), int(day[5:7])
    return y if m >= 8 else y - 1


def submitted(home):
    """-> {(model, reference date): file} of the three seasons, for dates on which at least ten models submitted"""
    found = {}
    for p in sorted(Path(home, 'model-output').glob('*/*')):
        m = re.match(r'(\d{4}-\d{2}-\d{2})-(.+?)\.(csv|parquet)$', p.name)
        if m and season_of(m[1]) in NEW_SEASONS:
            found[p.parent.name, m[1]] = p
    days = pd.Series([d for _, d in found]).value_counts()
    return {k: p for k, p in found.items() if days[k[1]] >= 10}


def forecasts(path):
    """The 23 quantiles of new hospital admissions, horizons 0 to 3. -> table with place, horizon and an array column, only complete forecasts"""
    t = pd.read_parquet(path) if path.suffix == '.parquet' else pd.read_csv(path, dtype=str)
    t = t[(t.target == 'wk inc flu hosp') & (t.output_type == 'quantile')].copy()
    t['horizon'], t['level'], t['value'] = (pd.to_numeric(t[c], errors='coerce') for c in ('horizon', 'output_type_id', 'value'))
    t = t[t.horizon.isin(range(4))]
    k = np.minimum(np.searchsorted(LEVELS, t.level.to_numpy() - 1e-6), 22)
    t = t.assign(k=k)[np.abs(LEVELS[k] - t.level.to_numpy()) < 1e-6]           # any other level is no part of the score
    t = t.drop(columns='level').rename(columns={'k': 'level'}).drop_duplicates(['location', 'horizon', 'level'], keep='last')
    w = t.pivot(index=['location', 'horizon'], columns='level', values='value').reindex(columns=range(23)).dropna()
    return w.index.get_level_values(0).astype(str), w.index.get_level_values(1).astype(int), w.to_numpy(float)


def new_scores(name, folder):
    """Every model of the hub with at least 75 % of the targets of each season, the hub's own rule. Official: scores on log(admissions + 1); next to it per 100,000 people, and a log score."""
    home, files = Path(folder), submitted(folder)
    truth = pd.read_csv(home / 'target-data/target-hospital-admissions.csv', dtype={'location': str}, parse_dates=['date'])
    people = pd.read_csv(home / 'auxiliary-data/locations.csv', dtype={'location': str}).set_index('location').population
    truth = truth[truth.location.isin(people.index) & truth.value.notna() & ~((truth.date > VOLUNTARY[0]) & (truth.date < VOLUNTARY[1]))]
    known = {(p, d): v for p, d, v in zip(truth.location, truth.date.dt.strftime('%Y-%m-%d'), truth.value.astype(float))}
    days = sorted({d for _, d in files})
    week = {d: k for s in NEW_SEASONS for k, d in enumerate(x for x in days if season_of(x) == s)}
    ends = {(d, h): (pd.Timestamp(d) + pd.Timedelta(days=7 * h)).strftime('%Y-%m-%d') for d in days for h in range(4)}
    due = pd.Series({d: sum((p, ends[d, h]) in known for h in range(4) for p in people.index) for d in days})             # targets of one date with a known outcome
    targets = due.groupby(season_of).sum().rename_axis('season')
    most = pd.Series({k: due[k[1]] for k in files}).groupby(lambda k: (k[0], season_of(k[1]))).sum()                       # the most a model can have, from its file names
    enough = {m for m in {k[0] for k in files} if all(most.get((m, s), 0) >= COVERED * targets[s] for s in targets.index)}
    rows = []
    for (m, d), path in files.items():
        if m not in enough:
            continue
        p, h, q = forecasts(path)
        y = np.array([known.get((a, ends[d, b]), np.nan) for a, b in zip(p, h)], float)
        ok = ~np.isnan(y)
        p, h, q, y = p[ok], h[ok], np.maximum(q[ok], 0), y[ok]
        rows.append(pd.DataFrame({'model': m, 'season': season_of(d), 'place': p, 'week': week[d], 'horizon': h, 'official': interval_score(np.log1p(q), np.log1p(y)),
                                  'per 100,000': interval_score(q, y) / people[p].to_numpy(float) * 1e5, 'log score': window_score(q, y)}))
    scores = ['official', 'per 100,000', 'log score']
    t, names, notes = complete(pd.concat(rows, ignore_index=True), scores, targets)
    return dense(t, names, scores, [0, 1, 2, 3]), notes
