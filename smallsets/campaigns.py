"""Advertising: which of two models predicts purchases better, judged on banner views with only a few purchases among them?

ad_compare   paired t-tests on random sets of views with 1 to 100 expected purchases
ad_repair    the same with cut-offs borrowed from two earlier days
ad_sets      the test sets that exist: one campaign in the test days, one campaign on one day

What counts stands in CRITERIA.md; `campaign_files.py` reads the data and trains the models.
"""
import math

import numpy as np
import pandas as pd
from numba import njit
from scipy import stats

from . import law, losses, store
from .analyse import clear_pairs, observed_size, share
from .decide import borrowed_cutoffs
from .resample import ALPHAS, cutoffs, t_values, tournament

CODE = {'ad_compare': ('campaigns', 'law', 'losses', 'analyse', 'resample'), 'ad_repair': ('campaigns', 'losses', 'analyse', 'decide', 'resample'), 'ad_sets': ('campaigns', 'losses', 'analyse')}
FIT, CHOOSE, CALIBRATE, HELD = tuple(range(19)), (19,), (20, 21), tuple(range(22, 31))               # days counted from 0: 1 to 19, 20, 21 and 22, 23 to the end
KINDS = ('base rate', 'campaign rate', 'logistic regression', 'factorization machine', 'plain network', 'wide and deep', 'DeepFM', 'deep and cross', 'boosting', 'boosting, past rates')
ARMS, VERSIONS = ('log loss', 'AUC'), ('as trained', 'recalibrated')                                 # what day 20 was asked for; with or without a line through the log-odds, fitted on days 21 and 22
TRIES, CLIP = 6, 1e-6                                                                                # settings per model; probabilities stay above this, because purchases are rare
EVENTS, FEW, REPAIRED = (1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 100), (1, 2, 3, 5, 7, 10), (1, 2, 5, 10, 20, 50)     # expected purchases per test set
MOSTLY_WRONG, WITHIN, ENOUGH, NOMINAL = 5., 2., .8, 2.5                                              # as in CRITERIA.md
LAST = (3, 30)                                                                                       # expected purchases between which the reversal should end


def few(n, most=200_000, work=100_000_000):
    return int(min(most, max(20_000, work // n)))


# ---------------------------------------------------------------- losses

def load(name, arm='log loss', version='as trained'):
    """-> outcome, campaign, day and losses of the test days; losses and outcome of the calibrating days; slope of every model on them"""
    z = np.load(store.PREDICTIONS / f'{name}.npz', allow_pickle=False)
    day, y, campaign = z['day'], z['y'].astype(int), z['campaign']
    cal, held = np.isin(day, CALIBRATE), np.isin(day, HELD)
    each = [np.load(store.PREDICTIONS / f'{name}-{k:02d}.npz', allow_pickle=False) for k in range(len(KINDS))]
    P, Q = (np.column_stack([e[f'{part}|{arm}'] for e in each]).astype(float) for part in ('calibrate', 'held'))
    slope = np.full(len(KINDS), np.nan)
    for k in range(len(KINDS)):
        if np.ptp(P[:, k]) > 0:
            a, b = losses._logistic(np.column_stack([np.ones(len(P)), losses.odds(P[:, k], CLIP)]), y[cal])
            slope[k] = b
            if version == 'recalibrated':
                P[:, k], Q[:, k] = (1 / (1 + np.exp(-(a + b * losses.odds(v[:, k], CLIP)))) for v in (P, Q))
    return y[held], campaign[held], day[held], losses.log_loss(Q, y[held], CLIP), losses.log_loss(P, y[cal], CLIP), y[cal], slope


# ---------------------------------------------------------------- the size formula for rare outcomes

def squeeze(x, y, bins=350, ends=75):
    """Weighted support like `law.compress`, with purchases and other views apart: together, the few purchases would share one or two bins."""
    v, w = [], []
    for s in (np.sort(x[y == 0]), np.sort(x[y == 1])):
        if len(s) <= bins + 2 * ends:
            v, w = [*v, s], [*w, np.ones(len(s))]
        else:
            bulk = np.array_split(s[ends:-ends], bins)
            v, w = [*v, s[:ends], [b.mean() for b in bulk], s[-ends:]], [*w, np.ones(ends), [len(b) for b in bulk], np.ones(ends)]
    return np.concatenate(v), np.concatenate(w) / len(x)


@njit(cache=True)
def _rate(v, w, r):
    """`law._rate` with a wider first grid: without a purchase in the set, the typical difference is a tiny part of the root mean square."""
    grid = .5 * np.log((w * v * v).sum()) + np.linspace(np.log(1e-5), np.log(4.), 40)
    f, t = np.empty(len(grid)), 1.
    for k in range(len(grid)):
        f[k], t = law._lowest(v, w, r, np.exp(grid[k]), t)
        if f[k] >= 0:
            return 0.
    k = int(np.argmax(f))
    lo, hi, gold = grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)], (np.sqrt(5.) - 1) / 2
    best = f[k]
    for _ in range(22):
        c, d = hi - gold * (hi - lo), lo + gold * (hi - lo)
        fc, t = law._lowest(v, w, r, np.exp(c), t)
        fd, t = law._lowest(v, w, r, np.exp(d), t)
        best = max(best, fc, fd)
        if fc > fd:
            hi = d
        else:
            lo = c
    return min(best, 0.)


def reversal(x, y, grid=np.geomspace(.001, .95, 70)):
    """d*: the smallest observed difference above which the wrong direction is the likelier one, as in `law.reversal`. nan if there is none."""
    v, w = squeeze(x, y)

    def wrong_ahead(r):
        return _rate(-v, w, r) > _rate(v, w, r)
    mean, before = float((w * v).sum() / math.sqrt((w * v * v).sum())), None
    for r in grid:
        if r > mean and wrong_ahead(r):
            if before is not None:
                a, b = before, r
                for _ in range(10):
                    mid = (a + b) / 2
                    a, b = (a, mid) if mid > mean and wrong_ahead(mid) else (mid, b)
                r = (a + b) / 2
            return float(r / math.sqrt(1 - r * r))
        before = r
    return math.nan


# ---------------------------------------------------------------- comparing

def ad_compare(name, arm, version, draws=None, events=EVENTS):
    y, campaign, _, L, L_cal, y_cal, slope = load(name, arm, version)
    rate = y.mean()
    sizes = {max(5, round(e / rate)): e for e in events}
    res = tournament(L, tuple(sizes), draws=(lambda n: draws) if draws else few)
    tag, pairs, counts = dict(data=name, arm=arm, version=version), [], []
    for p in clear_pairs(L, KINDS, campaign):
        i, j = p.pop('i'), p.pop('j')
        x, plan = L[:, i] - L[:, j], L_cal[:, i] - L_cal[:, j]
        p['d_star'], p['d_star_planned'], p['rate'] = reversal(x, y), reversal(plan, y_cal) if plan.mean() > 0 else math.nan, rate
        for q, a in enumerate(ALPHAS):
            w, r, B = (np.array(v) for v in zip(*((W[q, i, j], W[q, j, i], b) for W, b in res.values())))
            p[f'observed_{a}'], p[f'law_{a}'], p[f'planned_{a}'] = observed_size(list(sizes), w, r, B), law.size(p['d_star'], a), law.size(p['d_star_planned'], a)
            counts += [tag | dict(worse=p['worse'], better=p['better'], n=n, events=e, alpha=a, draws=int(b), wrong=int(u), right=int(v)) for (n, e), u, v, b in zip(sizes.items(), w, r, B)]
        pairs.append(tag | p)
    return {'pairs': pd.DataFrame(pairs), 'counts': pd.DataFrame(counts),
            'models': pd.DataFrame([tag | dict(model=m, loss=float(L[:, k].mean()), slope=float(slope[k])) for k, m in enumerate(KINDS)])}


def ad_repair(name, arm='log loss', version='as trained', part=0, of=1, draws=None, events=REPAIRED):
    y, campaign, _, L, L_cal, *_ = load(name, arm, version)
    rows = []
    for p in clear_pairs(L, KINDS, campaign)[part::of]:
        x, plan = (np.ascontiguousarray(v[:, p['i']] - v[:, p['j']]) for v in (L, L_cal))
        for e in events:
            n = max(5, round(e / y.mean()))
            B = draws or few(n)
            t, (lo, hi), c = t_values(x, n, B, seed=n), borrowed_cutoffs(plan, n, ALPHAS, B, seed=n + 1), cutoffs(n)
            rows += [dict(data=name, arm=arm, version=version, worse=p['worse'], better=p['better'], n=n, events=e, alpha=a, draws=B, test=k, wrong=int((t < u).sum()), right=int((t > v).sum()))
                     for q, a in enumerate(ALPHAS) for k, u, v in (('t-test', -c[q], c[q]), ('borrowed shape', lo[q], hi[q]))]
    return {'tests': pd.DataFrame(rows)}


def ad_sets(name, arm, version, least=20):
    """Every campaign, and every campaign on one day, with at least one purchase and 20 views. Wrong and right are counted against the order over all campaigns,
    and for single days also against the order within the campaign over all test days."""
    y, campaign, day, L, *_ = load(name, arm, version)
    rows = []
    group = {k: np.unique(g, return_index=True, return_inverse=True) for k, g in (('campaign', campaign.astype(np.int64)), ('campaign and day', campaign.astype(np.int64) * 64 + day))}
    for p in clear_pairs(L, KINDS, campaign):
        x = L[:, p['i']] - L[:, p['j']]
        whole = np.bincount(campaign, x) / np.maximum(np.bincount(campaign), 1)
        for kind, (_, first, k) in group.items():
            n, bought, m, s2 = np.bincount(k), np.bincount(k, y), np.bincount(k, x), np.bincount(k, x * x)
            ok = (n >= least) & (bought >= 1)
            own = whole[campaign[first]][ok] > 0
            n, bought, m, s2 = n[ok], bought[ok], (m / n)[ok], s2[ok]
            t = m / np.sqrt(np.maximum(s2 / n - m * m, 1e-18) / (n - 1))
            size = np.digitize(bought, (3, 11, 31, 101))
            for a in ALPHAS:
                c = stats.t.ppf(1 - a / 2, n - 1)
                for b, words in enumerate(('1 to 2', '3 to 10', '11 to 30', '31 to 100', 'over 100')):
                    q = size == b
                    rows.append(dict(data=name, arm=arm, version=version, worse=p['worse'], better=p['better'], z_blocks=p['z_blocks'], sets=kind, purchases=words, alpha=a, number=int(q.sum()),
                                     wrong=int((q & (t < -c)).sum()), right=int((q & (t > c)).sum()), wrong_own=int((q & (np.where(own, t, -t) < -c)).sum()), right_own=int((q & (np.where(own, t, -t) > c)).sum())))
    return {'sets': pd.DataFrame(rows)}


# ---------------------------------------------------------------- judging

PAIR = ['worse', 'better']


def judged(pairs, counts, arm='log loss', version='as trained'):
    """-> clear pairs with the sizes at which most significant results name the worse model, and which of them are affected"""
    p = pairs[(pairs.arm == arm) & (pairs.version == version) & (pairs.z_blocks >= 3)]
    c = counts[(counts.arm == arm) & (counts.version == version) & (counts.alpha == .005)]
    bad = c.assign(bad=share(c) > .5).pivot(index=PAIR, columns='events', values='bad')
    k = p.set_index(PAIR).join(bad)
    k['case'] = k[list(FEW)].any(axis=1)
    k['ratio'], k['last'] = k['law_0.005'] / k['observed_0.005'], k['observed_0.005'] * k.rate
    return k


def repaired(tests, k, alpha=.05):
    t = tests[(tests.alpha == alpha) & (tests.arm == 'log loss') & (tests.version == 'as trained')].join(k.case, on=PAIR, how='inner')
    t = t.assign(wrong=100 * t.wrong / t.draws, right=100 * t.right / t.draws, pairs=np.where(t.case, 'affected', 'other'))
    return t.groupby(['pairs', 'test', 'events'])[['wrong', 'right']].mean().unstack('events')


def verdict(pairs, counts, tests, sets, say=print):
    """The criteria for the banner views (CRITERIA.md). -> how many are not met"""
    k = judged(pairs, counts)
    h, common = k[k.case], 100 * k[list(FEW)].mean()
    hit, last = (h.ratio > 1 / WITHIN) & (h.ratio < WITHIN), h['last'].between(*LAST)
    say(f'{len(k)} clear pairs of {len(KINDS)} models; {len(h)} affected; {100 * k.rate.iloc[0]:.3g} % of the views led to a purchase\n')
    rules = [(bool(common.max() >= MOSTLY_WRONG), f'1. at least {MOSTLY_WRONG:g} % of the clear pairs are mostly wrong at one size with 1 to 10 expected purchases', ', '.join(f'{v:.0f} % at {e}' for e, v in common.items())),
             (bool(len(h) and hit.mean() >= ENOUGH), '2. size formula within a factor of two for at least 80 % of them', f'{int(hit.sum())} of {len(h)}, median ratio {h.ratio.median():.2f}'),
             (bool(len(h) and last.mean() >= ENOUGH), f'3. the last wrong size has {LAST[0]} to {LAST[1]} expected purchases for at least 80 % of them', f'{int(last.sum())} of {len(h)}: ' + ', '.join(f'{v:.1f}' for v in sorted(h["last"])))]
    r = repaired(tests, k)
    for letter, who in (('a', 'affected'), ('b', 'other')):
        if who in r.index.get_level_values(0):
            q = r.loc[who]
            new, old = q.loc['borrowed shape'], q.loc['t-test']
            rules.append((bool((new.wrong <= NOMINAL).all()), f'4{letter}. repaired test, {who} pairs: names the wrong model in at most {NOMINAL} % of the sets at every size', '/'.join(f'{v:.1f}' for v in new.wrong) + ' %, t-test ' + '/'.join(f'{v:.1f}' for v in old.wrong)))
            if who == 'affected':
                rules.append((bool((new.right >= old.right).all()), '4c. repaired test, affected pairs: names the right one at least as often as the t-test', '/'.join(f'{v:.1f}' for v in new.right) + ' %, t-test ' + '/'.join(f'{v:.1f}' for v in old.right)))
    for ok, words, found in rules:
        say(f'{"met   " if ok else "missed"}  {words}:  {found}')
    say('\nBeside the criteria')
    say('  affected: ' + '; '.join(f'{a} over {b}' for a, b in h.index))
    for arm in ARMS:
        for version in VERSIONS:
            if ((pairs.arm == arm) & (pairs.version == version)).any():
                q = judged(pairs, counts, arm, version)
                g = q[q.case]
                say(f'  chosen by {arm}, {version}: {len(q)} clear pairs, mostly wrong at 1/2/3/5/7/10 expected purchases: ' + '/'.join(f'{100 * v:.0f}' for v in q[list(FEW)].mean()) + f' %; formula {int(((g.ratio > .5) & (g.ratio < 2)).sum())} of {len(g)}')
    s = sets[(sets.arm == 'log loss') & (sets.version == 'as trained') & (sets.z_blocks >= 3) & (sets.alpha == .05)].join(k.case, on=PAIR, how='inner')
    for (kind, bought), g in s.groupby(['sets', 'purchases'], sort=False):
        v = g[['number', 'wrong', 'right', 'wrong_own', 'right_own']].sum()
        a = g[g.case][['number', 'wrong', 'right']].sum()
        if v.number:
            say(f'  one {kind}, {bought} purchases: all pairs wrong {100 * v.wrong / v.number:.1f} % right {100 * v.right / v.number:.1f} % (own order: {100 * v.wrong_own / v.number:.1f} / {100 * v.right_own / v.number:.1f})'
                + (f'; affected pairs wrong {100 * a.wrong / a.number:.1f} % right {100 * a.right / a.number:.1f} %' if a.number else ''))
    return sum(not ok for ok, *_ in rules)
