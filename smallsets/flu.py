"""Flu forecasts, compared the way it is done in practice: one region, one season, one horizon, about 30 weeks.

seasons   paired tests on the test sets that exist: the weeks of one region in one season
drawn     paired t-tests on small sets of weeks drawn at random, as in every other study

What counts stands in CRITERIA.md; `flu_files.py` reads the archives. A *comparison* is a pair of models at one horizon.
"""
import itertools

import numpy as np
import pandas as pd
from scipy import stats

from . import more, score
from .analyse import CLEAR_BLOCKS, clear_pairs, tables
from .resample import SIZES, tournament

CODE = {'seasons': ('flu', 'analyse'), 'drawn': ('flu', 'more', 'resample', 'law', 'analyse')}
OLD_SEASONS, FLOOR = tuple(range(2010, 2017)), 10.                       # a log score below -10 counts as -10, as in the CDC's challenge
NEW_SEASONS, LEVELS = (2023, 2024, 2025), np.r_[.01, .025, np.arange(1, 20) / 20, .975, .99]
VOLUNTARY = (np.datetime64('2024-04-27'), np.datetime64('2024-11-01'))   # between these days hospitals were not obliged to report
COVERED, WEEKS, LEAST = .75, 20, 5                                       # share of targets a model must have; weeks a test set must have; wrong sets it takes to be upside down
STEADY = {'flu-old': 6, 'flu-new': 3}                                    # seasons in which the worse model must be the worse one
LAGS = 4                                                                 # weeks whose resemblance the Diebold-Mariano test allows for
ALIKE = 28                                                               # random sets of this many weeks stand next to the seasons


# ---------------------------------------------------------------- scoring

def complete(t, scores, targets=None):
    """The models that have at least three quarters of the targets in every season. t: one row per model, season, place, week and horizon.
    targets: how many there are per season (default: all rows any model has). -> their rows, their names, notes"""
    t = t[t[scores].notna().all(axis=1)]
    if targets is None:
        targets = t.drop_duplicates(['season', 'place', 'week', 'horizon']).groupby('season').size()
    have = t.groupby(['model', 'season']).size().unstack(fill_value=0).reindex(columns=targets.index, fill_value=0) / targets
    names = sorted(have.index[(have >= COVERED).all(axis=1)])
    return t[t.model.isin(names)], names, {'models': len(names), 'left out': {m: round(float(v), 2) for m, v in have.min(axis=1).items() if m not in names},
                                           'targets per season': {int(k): int(v) for k, v in targets.items()}}


def interval_score(q, y):
    """Weighted interval score of 23 quantiles: twice the mean quantile loss. q: ... x 23, y: ..."""
    y = np.asarray(y, float)[..., None]
    return (2 * np.where(y <= q, (1 - LEVELS) * (q - y), LEVELS * (y - q))).mean(-1)


def below(q, x):
    """Probability a forecast gives to values up to x: straight lines between its quantiles, exponential tails that continue the last two on either side."""
    k = (q <= x[..., None]).sum(-1)
    at = lambda i: np.take_along_axis(q, np.clip(i, 0, 22)[..., None], -1)[..., 0]
    a, b, i = at(k - 1), at(k), np.clip(k, 1, 22)
    inside = LEVELS[i - 1] + (LEVELS[i] - LEVELS[i - 1]) * (x - a) / np.maximum(b - a, 1e-12)
    fade = lambda gap, step: .01 * np.exp(-gap / np.maximum(step / np.log(2.5), .01))
    return np.where(k == 0, fade(q[..., 0] - x, q[..., 1] - q[..., 0]), np.where(k == 23, 1 - fade(x - q[..., 22], q[..., 22] - q[..., 21]), inside))


def window_score(q, y, near=.1):
    """Log score of the same forecasts: minus the log of the probability within 10 % of the truth, or half a case if that is more, at most 10. The old challenge scored in this way.
    q, y: counts"""
    y, q = np.asarray(y, float), np.log1p(q)
    lo, hi = np.minimum(np.log1p(y) - near, np.log1p(y - .5)), np.maximum(np.log1p(y) + near, np.log1p(y + .5))
    return -np.log(np.clip(below(q, hi) - below(q, lo), np.exp(-FLOOR), 1))


# ---------------------------------------------------------------- comparing

def comparisons(s, k, h, name):
    """Every pair of models with a clear order at one horizon: at least 5 standard errors over weeks, 3 with one region and season as one observation, and the same model
    ahead in nearly every season. -> dict of facts and the differences x (test sets x weeks), positive where the truly worse model loses"""
    A, names = s['loss'][k, h].astype(float), [str(n) for n in s['names']]
    block = np.repeat(np.arange(A.shape[0]), A.shape[1])
    for i, j in itertools.combinations(range(len(names)), 2):
        both = np.isfinite(A[:, :, i]) & np.isfinite(A[:, :, j])
        rows = both.ravel()
        L = A.reshape(-1, A.shape[2])[:, [i, j]][rows]
        for p in clear_pairs(L, [names[i], names[j]], block[rows]) if len(L) else ():
            x = np.where(both, A[:, :, [i, j][p['i']]] - A[:, :, [i, j][p['j']]], np.nan)
            by_season = [np.nanmean(x[s['season'] == y]) for y in np.unique(s['season']) if np.isfinite(x[s['season'] == y]).any()]
            p['steady'] = int(sum(v > 0 for v in by_season))
            if p['z_blocks'] >= CLEAR_BLOCKS and p['steady'] >= STEADY[name]:
                yield p, x, L, block[rows]


def dependent(x, lags=LAGS):
    """Variance of the mean of each row when neighbouring weeks resemble each other (Bartlett weights, as in the usual Diebold-Mariano test). x: test sets x weeks with nan"""
    n = np.isfinite(x).sum(1)
    e = np.where(np.isfinite(x), x - np.nanmean(x, 1, keepdims=True), 0.)
    v = (e ** 2).sum(1)
    for g in range(1, lags + 1):
        v = v + 2 * (1 - g / (lags + 1)) * (e[:, g:] * e[:, :-g]).sum(1)
    return np.maximum(v, 1e-18) / n / np.maximum(n - 1, 1)


def borrowed(t0, season, alpha):
    """Cut-offs for the sets of each season from the t statistics of the same pair in all other seasons, counted from their own mean. The k-th most extreme one of m sets is taken,
    k = alpha / 2 * (m + 1), rounded down, so that a new set of the same kind passes it with chance alpha / 2 at most. t0: function season -> centred statistics of the others"""
    lo, hi = np.empty(len(season)), np.empty(len(season))
    for y in np.unique(season):
        r = np.sort(t0(y))
        k = int(alpha / 2 * (len(r) + 1))
        lo[season == y], hi[season == y] = (r[k - 1], r[-k]) if k else (-np.inf, np.inf)
    return lo, hi


def verdicts(x, season, alphas=(.05, .005)):
    """What each test says about every real test set. -> {test: {alpha: (sets that name the worse model, sets that name the better one)}}, sets, weeks per set"""
    n = np.isfinite(x).sum(1)
    x, season, n = x[n >= WEEKS], season[n >= WEEKS], n[n >= WEEKS]
    m, long_run = np.nanmean(x, 1), np.nanmean(x)
    se = np.maximum(np.nanstd(x, 1, ddof=1), 1e-9) / np.sqrt(n)

    def others(y):
        r = season != y
        return (m[r] - (n[r] * m[r]).sum() / n[r].sum()) / se[r]
    stat = {'t-test': m / se, 'mirror': (2 * long_run - m) / se, 'Diebold-Mariano': m / np.sqrt(dependent(x)), 'mirror, Diebold-Mariano': (2 * long_run - m) / np.sqrt(dependent(x))}
    out = {}
    for a in alphas:
        c = stats.t.ppf(1 - a / 2, n - 1)
        for k, t in stat.items():
            out.setdefault(k, {})[a] = int((t < -c).sum()), int((t > c).sum())
        lo, hi = borrowed(others, season, a)
        out.setdefault('borrowed from other seasons', {})[a] = int((stat['t-test'] < lo).sum()), int((stat['t-test'] > hi).sum())
        for k, v in (('mean alone', m), ('mirror, mean alone', 2 * long_run - m)):
            out.setdefault(k, {})[a] = int((v < 0).sum()), int((v > 0).sum())
    return out, len(n), float(np.median(n))


def seasons(name):
    s, facts, rows = more.stored(name), [], []
    s = {k: s[k] for k in s.files}
    for k, kind in enumerate(s['scores']):
        for h, step in enumerate(s['horizons']):
            tag = dict(data=f'{name} {step}', horizon=int(step), score=str(kind))
            for p, x, _, _ in comparisons(s, k, h, name):
                said, sets, weeks = verdicts(x, s['season'])
                p.pop('i'), p.pop('j')
                facts.append(tag | p | dict(sets=sets, weeks=weeks))
                rows += [tag | dict(worse=p['worse'], better=p['better'], test=t, alpha=a, sets=sets, wrong=w, right=r) for t, v in said.items() for a, (w, r) in v.items()]
    return {'comparisons': pd.DataFrame(facts), 'sets': pd.DataFrame(rows),
            'models': pd.DataFrame([dict(score=str(c), horizon=int(b), model=str(m), loss=float(np.nanmean(s['loss'][k, h, :, :, i]))) for k, c in enumerate(s['scores']) for h, b in enumerate(s['horizons']) for i, m in enumerate(s['names'])])}


def few(n, most=200_000, work=5_000_000):
    """Test sets to draw at size n. Fewer than in the census, because there are many more comparisons; a size is still judged by at least 100 significant results up to 25 weeks."""
    return int(min(most, max(20_000, work // n)))


def drawn(name, horizon, part=0, of=1, sizes=SIZES, draws=None):
    """Weeks drawn at random from all regions and seasons. The scores alone are published, so there is nothing to recalibrate and no separate calibration set."""
    s, pairs, counts = more.stored(name), [], []
    s = {k: s[k] for k in s.files}
    h = [int(v) for v in s['horizons']].index(horizon)
    for k, kind in enumerate(s['scores']):
        tag = dict(data=f'{name} {horizon}', tested=f'{name} {horizon}', score=str(kind), arm='forecasts', version='as trained')
        for p, _, L, block in list(comparisons(s, k, h, name))[part::of]:
            two = [p['worse'], p['better']]
            L = L[:, [p['i'], p['j']]]
            for q, keep in zip(tables(L, L, two, block, tournament(L, sizes, draws=(lambda n: draws) if draws else few)), (pairs, counts)):
                keep.append(q.assign(**tag)[[*tag, *q.columns]])
    none = pd.DataFrame()
    return {'pairs': more.stack(pairs or [none]), 'counts': more.stack(counts or [none])}


# ---------------------------------------------------------------- judging

def upside_down(sets, test='t-test', alpha=.05, kind='official'):
    """Comparisons in which more test sets name the worse model significantly than the better one, and at least five do."""
    t = sets[(sets.test == test) & (sets.alpha == alpha) & (sets.score == kind)].set_index(['data', 'worse', 'better'])
    return (t.wrong > t.right) & (t.wrong >= LEAST)


def share(flags):
    """Per cent, each horizon with one vote."""
    return float(100 * flags.groupby('data').mean().mean()) if len(flags) else 0.


def without(flags, model):
    f = flags.rename('bad').reset_index()
    return f[(f.worse != model) & (f.better != model)].set_index(['data', 'worse', 'better']).bad


def by_chance_of_the_draw(counts, n=ALIKE, alpha=.05):
    """Comparisons that are mostly wrong in random sets of n weeks from all regions and seasons. Every such set has the same expected difference, so only the shape of the scores can do this."""
    c = counts[(counts.n == n) & (counts.alpha == alpha) & (counts.score == 'official')].set_index(['data', 'worse', 'better'])
    return c.wrong > c.right


def verdict(name, sets, pairs, counts, say=print):
    """The criteria for the flu forecasts (CRITERIA.md), each on its own. -> how many of this archive's are not met"""
    bad = upside_down(sets)
    first, shape = share(bad), by_chance_of_the_draw(counts).reindex(bad.index)
    if shape.isna().any():
        raise SystemExit(f'{name}: random sets are missing for {int(shape.isna().sum())} of {len(bad)} comparisons')
    shape = shape.astype(bool)
    say(f'{name}: {len(bad)} clear comparisons, {int(bad.sum())} upside down in the {int(sets.sets.median())} test sets that exist\n')
    p, c = (t[t.score == 'official'].assign(arm='log loss', score='log loss') for t in (pairs, counts))                       # the labels `score.rule` looks for
    r = score.rule(p, c)
    winners = bad[bad].reset_index().worse.value_counts()
    if name == 'flu-new':
        tests = [(first < 2, '2. fewer than 2 % of the clear comparisons are upside down', f'{first:.1f} %')]
    else:
        rest = share(without(bad, winners.index[0])) if len(winners) else 0.
        tests = [(first >= score.MOSTLY_WRONG, '1a. at least 5 % of the clear comparisons are upside down', f'{first:.1f} %'),
                 (bool(bad.any() and shape[bad].mean() >= .5), f'1b. at least half of these are mostly wrong in random sets of {ALIKE} weeks as well', f'{int(shape[bad].sum())} of {int(bad.sum())}; of the others {int(shape[~bad].sum())} of {int((~bad).sum())}'),
                 (rest >= score.MOSTLY_WRONG, '1c. 1a holds without the model that is wrongly ahead most often', f'{rest:.1f} %' + (f', without {winners.index[0]}' if len(winners) else '')),
                 (r['common'], '3a. random sets: at least 5 % mostly wrong at 10, 20 or 50 weeks (p < .005)', ', '.join(f'{v:.1f} % at {n[4:]}' for n, v in r['mean'].items())),
                 (r['predicted'], '3b. random sets: size formula within a factor of two for at least 80 % of them', f'{r["hits"]} of {len(r["cases"])}')]
        q = sets[(sets.alpha == .05) & (sets.score == 'official')].set_index(['data', 'worse', 'better'])
        q = q.assign(wrong=100 * q.wrong / q.sets, right=100 * q.right / q.sets, upside=bad.reindex(q.index).to_numpy())
        m = q.groupby(['upside', 'test'])[['wrong', 'right']].mean()
        new, old = 'borrowed from other seasons', 't-test'
        if bad.any():
            u = m.loc[True]
            tests += [(bool(u.loc[new, 'wrong'] <= score.NOMINAL), f'4a. repaired test, upside-down comparisons: names the wrong model in at most {score.NOMINAL} % of the sets', f'{u.loc[new, "wrong"]:.2f} %, t-test {u.loc[old, "wrong"]:.2f} %'),
                      (bool(u.loc[new, 'right'] >= u.loc[old, 'right']), '4b. the same: names the right one at least as often as the t-test', f'{u.loc[new, "right"]:.2f} % against {u.loc[old, "right"]:.2f} %')]
        if not bad.all():
            o = m.loc[False]
            tests.append((bool(o.loc[new, 'wrong'] <= score.NOMINAL), f'4c. repaired test, other comparisons: names the wrong model in at most {score.NOMINAL} % of the sets', f'{o.loc[new, "wrong"]:.2f} %, t-test {o.loc[old, "wrong"]:.2f} %'))
    for ok, words, found in tests:
        say(f'{"met   " if ok else "missed"}  {words}:  {found}')
    say('\nBeside the criteria')
    for kind in sets.score.unique():
        for t in sets.test.unique():
            say(f'  {kind:12s} {t:28s} ' + '; '.join(f'p < {a}: {share(upside_down(sets, t, a, kind)):.1f} % upside down, wrong in {100 * (g.wrong / g.sets).mean():.1f} % of sets, right in {100 * (g.right / g.sets).mean():.1f} %'
                                                 for a, g in sets[(sets.score == kind) & (sets.test == t)].groupby('alpha', sort=False)))
    if name == 'flu-new':
        say('  random sets: mostly wrong at 10 / 20 / 50 weeks: ' + ' / '.join(f'{v:.1f}' for v in r['mean']) + f' %; size formula within a factor of two for {r["hits"]} of {len(r["cases"])}')
    say('  by horizon: ' + ', '.join(f'{d.split()[-1]}: {int(v.sum())} of {len(v)}' for d, v in bad.groupby('data')))
    if len(winners):
        say('  wrongly ahead: ' + ', '.join(f'{k} {v}' for k, v in winners.items()))
        f = bad.reset_index(name='bad')
        teams = f[['worse', 'better']].apply(lambda c: c.str.split(r'[-_ ]', n=1, regex=True).str[0])                       # the name before the first dash
        gone = {t: f[~(teams == t).any(axis=1)] for t in sorted(set(teams.worse) | set(teams.better))}
        say('  upside down without one team at a time: ' + ', '.join(f'{t} {share(q.set_index(["data", "worse", "better"]).bad):.1f} %' for t, q in gone.items() if len(q)))
    return sum(not ok for ok, *_ in tests)
