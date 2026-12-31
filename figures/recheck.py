"""Every number a caption quotes, worked out a second time with other code: plain CSV reading, textbook formulas and fresh draws.
Nothing of the engine is imported. Prints one line per number and stops with an error if one disagrees.

python figures/recheck.py [--numbers FOLDER] [figure ...]
"""
import argparse
import csv
import hashlib
import json
import math
import multiprocessing
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import integrate, optimize, special, stats

HOME = Path(__file__).resolve().parents[1]
ARGS = argparse.ArgumentParser(description='recount the numbers of all figures, or of the ones named')
ARGS.add_argument('--numbers', type=Path, default=HOME / 'figures/drawn/numbers')
ARGS.add_argument('figures', nargs='*')
ARGS = ARGS.parse_args()
NUMBERS = ARGS.numbers
RESULTS = HOME / 'results'
SIZES, bad, FLAGGED = (10, 20, 50), [], {}
TABLES = Path(os.environ.get('DATA_FOLDER', 'data')) / 'failures/tables'
ANSWERS = Path(os.environ.get('DATA_FOLDER', 'data')) / 'open-llm-leaderboard-mmlu'
EXAM = Path.home() / '.cache/huggingface/datasets/cais___mmlu/all/0.0.0/c30699e8356da336a370243923dbaf21066bb9fe/mmlu-test.arrow'      # the original exam, here for another project


def told(name):
    path = NUMBERS / f'{name}.json'
    return json.loads(path.read_text()) if path.exists() else None


def same(what, quoted, again, tol):
    ok = quoted == again if isinstance(quoted, (str, dict, list)) or tol == 0 else abs(quoted - again) <= tol
    print(f'  {"ok  " if ok else "OFF "} {what}: {quoted if isinstance(quoted, (str, dict, list)) else round(quoted, 3)} | again {again if isinstance(again, (str, dict, list)) else round(again, 3)}')
    if not ok:
        bad.append(what)


def t_of(x):
    """t statistics of the rows; a row without spread counts as infinitely significant."""
    m, s = x.mean(-1), x.std(-1, ddof=1)
    return np.where(s > 1e-12, m / np.maximum(s, 1e-300) * math.sqrt(x.shape[-1]), np.sign(m) * np.inf)


def read(folder, kind, start=''):
    for f in sorted((RESULTS / folder).glob(f'{start}*.{kind}.csv')):
        with f.open() as h:
            yield from csv.DictReader(h)


def exact():
    v = told('exact')
    a, rng = 1 - v['mean'], np.random.default_rng(11)
    f = lambda x: math.exp(-2 * (x + a)) * abs(x)          # noqa: E731    a thin wedge around the diagonal is as wide as its distance from zero
    left, right = integrate.quad(f, -a, 0)[0], integrate.quad(f, 0, 40)[0]
    same('exact, share wrong with ever stricter cut-offs', v['share_limit'], 100 * left / (left + right), 1e-6)
    x = rng.exponential(size=(8_000_000, 2)) - a
    t = x.sum(1) / np.abs(x[:, 0] - x[:, 1])
    same('exact, share wrong beyond 1', v['share_at_1'], 100 * (t < -1).sum() / (abs(t) > 1).sum(), .1)
    for r in csv.DictReader((RESULTS / 'figures/skewed.csv').open()):
        n, k = int(r['n']), 400_000                                                                                   # sums and squares in place of the t statistic of the engine
        s = [(d.sum(1), (d * d).sum(1)) for d in (rng.exponential(size=(k, n)) - a for _ in range(4))]
        m, q = (np.concatenate(c) / n for c in zip(*s))
        u = np.abs(m) / np.sqrt(q - m * m)
        far = u >= np.sort(u)[int(round(len(u) * (1 - float(r['issued']) / 100)))]
        same(f'exact, {n} examples, {r["issued"]}% significant', float(r['wrong']), 100 * float((m[far] < 0).mean()), .9 if r['issued'] == '2' else .4)


def rain(n):
    """Every number of rainy days with its binomial chance and an ordinary t-test. -> chance that the bold and the careful forecaster win at p < .005"""
    dry, wet, p = math.log(.85) - math.log(.99), math.log(.15) - math.log(.01), stats.binom.pmf(np.arange(n + 1), n, .15)
    out = [0., 0.]
    for k in range(n + 1):
        t = float(t_of(np.array([wet] * k + [dry] * (n - k))))
        if 2 * stats.t.sf(abs(t), n - 1) < .005:
            out[t > 0] += 100 * p[k]
    return out


def wrong_winner():
    v, z, rng = told('wrong-winner'), np.load(RESULTS / 'figures/story.npz'), np.random.default_rng(12)
    same('bold wins after ten days', v['small_wrong'], rain(10)[0], 1e-6)
    same('careful wins after ten days', v['small_right'], rain(10)[1], 1e-6)
    same('careful wins after 100 days', v['large_right'], rain(100)[1], 1e-6)
    x = z['x']
    for n, wall in zip(v['sizes'], v['wall']):
        t = np.concatenate([t_of(x[rng.integers(0, len(x), (20_000, n))]) for _ in range(5)])
        for (w, r), alpha in zip(wall, (.05, .005)):
            c = stats.t.ppf(1 - alpha / 2, n - 1)
            for got, p, side in ((w, (t < -c).mean(), 'worse'), (r, (t > c).mean(), 'better')):
                same(f'{side} model wins in 1,000 sets of {n}, p < {alpha}', float(got), 1000 * float(p), 4 * math.sqrt(1000 * p * (1 - p)) + 1)
    sets = x[rng.integers(0, len(x), (300_000, 10))]
    t, big = t_of(sets), sets.max(1)
    same('test sets of ten that are significant', v['significant'], 100 * float((abs(t) > 2.262157).mean()), .15)
    same('largest gap in a test set', v['largest_gap'], float(big.mean()), .01)
    same('and in one that names the worse model', v['largest_gap_wrong'], float(big[t < -2.262157].mean()), .003)
    q = x[np.random.default_rng(1).integers(0, len(x), (400_000, 10))]
    t = t_of(q)
    named = t[np.flatnonzero(abs(t) > 2.262157)[:v['shown']]]
    same('significant sets shown, worse and better', [v['shown_worse'], v['shown_better']], [int((named < 0).sum()), int((named > 0).sum())], 0)


def rate(x, r):
    """Shao 1997: exponential rate at which the self-normalised mean of x exceeds r. Brute force over its scale, convex in the other argument."""
    def inner(c):
        y = c * x - r * (x * x + c * c) / 2
        k = lambda s: math.log(np.exp(np.clip(s * y - (m := (s * y).max()), -700, 0)).mean()) + m          # noqa: E731
        return min(0., optimize.minimize_scalar(k, bounds=(0, 60 / max(y.std(), 1e-9)), method='bounded', options=dict(xatol=1e-6)).fun)
    best = max(np.geomspace(.02, 20, 60) * x.std(), key=inner)
    return -max(0. if (v := inner(c)) > 0 else v for c in np.linspace(best / 1.2, best * 1.2, 41))


def turns(job):
    """Is this test-set size below the safe one? Yes if here, or at a larger size, a difference that is just significant rather comes from the wrong side: the slower rate wins."""
    x, edges = job
    for k, edge in enumerate(edges):
        if x.mean() / math.sqrt((x * x).mean()) >= edge or k == 1 and (x ** 3).mean() < 0:                  # the right side is certain; no rare large losses of the worse model
            return False
        if rate(-x, edge) < rate(x, edge):
            return True
    return False


def warning(w, folder):
    """Pairs for which the calibration rows from home say that ten examples are too few. Nobody tells them which model is better."""
    clear, table = mostly_wrong([folder], 'log loss', 'as trained')
    c = [stats.t.ppf(1 - .005 / 2, n - 1) / math.sqrt(n - 1) for n in (w['n'], 14, 20, 28, 40, 80)]
    edges, loss, jobs = [v / math.sqrt(1 + v * v) for v in c], {}, {}
    pair = lambda k: (k[0].split(' in ')[0], *sorted(k[1:]))                          # noqa: E731
    for home, a, b in {pair(k) for k in clear} - set(FLAGGED):
        if home not in loss:
            p = np.load(HOME / 'store' / f'{home}.npz')
            q = np.clip(p['calibrate|log loss'].astype(float), .001, .999)
            loss[home] = [str(m) for m in p['names']], -np.log(np.where(p['y_calibrate'][:, None] == 1, q, 1 - q))
        names, L = loss[home]
        x = L[:, names.index(a)] - L[:, names.index(b)]
        jobs[home, a, b] = x / x.std() * (1 if x.mean() > 0 else -1), edges
    with multiprocessing.Pool(min(8, len(os.sched_getaffinity(0)))) as pool:
        FLAGGED.update(zip(jobs, pool.map(turns, jobs.values(), chunksize=4)))
    hit, wrong = {k for k in clear if FLAGGED[pair(k)]}, {k for k in clear if table[k][w['n']]}
    same(f'{folder}: affected at ten examples, flagged from the calibration rows, found, others', [w['affected'], w['flagged'], w['found'], w['others']], [len(wrong), len(hit), len(hit & wrong), len(clear) - len(wrong)], 0)


def turning_point():
    v, z = told('turning-point'), np.load(RESULTS / 'figures/story.npz')
    x = z['x'] / z['x'].std()
    gap = lambda d: rate(-x, d / math.sqrt(1 + d * d)) - rate(x, d / math.sqrt(1 + d * d))          # noqa: E731
    d = optimize.brentq(gap, .8 * v['d_star'], 1.25 * v['d_star'], xtol=1e-3)
    same('reversal effect size', v['d_star'], d, .01)
    for size, alpha in zip(v['sizes'], (.05, .005)):
        n = optimize.brentq(lambda m: stats.t.ppf(1 - alpha / 2, m - 1) / math.sqrt(m - 1) - v['d_star'], 3, 1e5)
        same(f'size at which the reversal stops, p < {alpha}', size, n, .02 * n)
    n, wrong, right, main = 0, 0, 0, []
    for r in affected(('census', 'rehearsal')):
        n += 1
        ratio = float(r['law_0.005'] or 'nan') / float(r['observed_0.005'])
        right += .5 < ratio < 2
        wrong += ratio != ratio
        if r['arm'] == 'log loss' and '-' in r['data'] and not r['data'].startswith('air') and r['data'] not in ('income-ny', 'income-tx'):
            main.append(.5 < ratio < 2)
    same('affected pairs in the size law', [v['cases'], v['within'], v['without_law']], [n, right, wrong], 0)
    same('of these, the ones that decide', [v['main_cases'], v['main_within']], [len(main), sum(main)], 0)
    ratio = [float(r['planned_0.005'] or 'nan') / float(r['observed_0.005']) for r in affected(('census', 'rehearsal'))]
    same('the same from calibration rows', [v['planned']['cases'], v['planned']['within'], v['planned']['without_law']], [len(ratio), sum(.5 < q < 2 for q in ratio), sum(q != q for q in ratio)], 0)
    warning(v['warned'], 'census')


def place(r):
    """Models tested in another state count as a data set of their own."""
    return r['data'] if r['tested'] == r['data'] else f'{r["data"]} in {r["tested"]}'


def mostly_wrong(folders, arm, version, alpha='0.005', start=''):
    """{(data, worse, better): {n: more than half of the significant results are wrong}} for pairs that are clear over blocks."""
    clear, out = {}, defaultdict(dict)
    for f in folders:
        for r in read(f, 'pairs', start):
            if (r['arm'], r['version'], r['score']) == (arm, version, 'log loss') and float(r['z_blocks']) >= 3:
                clear[place(r), r['worse'], r['better']] = r
        for r in read(f, 'counts', start):
            key = place(r), r['worse'], r['better']
            if (r['arm'], r['version'], r['score'], r['alpha']) == (arm, version, 'log loss', alpha) and key in clear:
                w, g, b = (int(float(r[k])) for k in ('wrong', 'right', 'draws'))
                out[key][int(r['n'])] = (w + g) >= 5e-4 * b and w > g
    return clear, out


def affected(folders):
    for arm in ('log loss', 'accuracy', 'defaults'):
        clear, table = mostly_wrong(folders, arm, 'as trained')
        for k, r in clear.items():
            if any(table[k].get(n) for n in SIZES) and math.isfinite(float(r['observed_0.005'] or 'nan')):
                yield r


def census():
    v = told('census')
    names = {'log loss': ('log loss', 'as trained'), 'accuracy': ('accuracy', 'as trained'), 'defaults': ('defaults', 'as trained'), 'recalibrated': ('log loss', 'recalibrated')}
    for words, (arm, version) in names.items():
        clear, table = mostly_wrong([v['main']], arm, version)
        for n in SIZES:
            by = defaultdict(list)
            for k in clear:
                by[k[0]].append(100. * table[k][n])
            same(f'{words}: clear pairs mostly wrong at {n}', v['curves'][words][str(n)], float(np.mean([np.mean(q) for q in by.values()])), 2e-5)
        pool = defaultdict(lambda: [0, 0])
        for r in read(v['main'], 'counts'):
            if (r['arm'], r['version'], r['n']) == (arm, version, '10') and (r['data'], r['worse'], r['better']) in clear:
                pool[r['alpha']][0] += int(r['wrong'])
                pool[r['alpha']][1] += int(r['right'])
        for k, a in enumerate(('0.05', '0.005')):
            same(f'{words}: wrong share of all results at p < {a}', v['stricter'][words][k], 100 * pool[a][0] / sum(pool[a]), 2e-5)
        if words == 'log loss':
            hit = [k for k in clear if any(table[k][n] for n in SIZES)]
            same('clear pairs, affected pairs, data sets', [v['clear'], v['cases'], v['sets']], [len(clear), len(hit), len(by)], 0)
            count = defaultdict(int)
            for k in hit:
                count[k[1]] += 1
            same('false winners', v['false_winners'], dict(sorted(count.items())), 0)
            rest = defaultdict(list)
            for k in clear:
                if 'neural net' not in k:
                    rest[k[0]].append(100. * table[k][10])
            pool = defaultdict(lambda: [0, 0])
            looser = {(r['data'], r['worse'], r['better']) for r in read(v['main'], 'counts') if (r['arm'], r['version'], r['n'], r['alpha']) == (arm, version, '10', '0.05')
                      and int(r['wrong']) > int(r['right']) and int(r['wrong']) + int(r['right']) >= 5e-4 * int(r['draws'])} & set(clear)
            same('pairs mostly wrong at p < .05 with ten examples', v['reversing'], len(looser), 0)
            for r in read(v['main'], 'counts'):
                if (r['arm'], r['version'], r['n']) == (arm, version, '10') and (r['data'], r['worse'], r['better']) in looser:
                    pool[r['alpha']][0] += int(r['wrong'])
                    pool[r['alpha']][1] += int(r['right'])
            for k, a in enumerate(('0.05', '0.005')):
                same(f'their wrong share at p < {a}', v['stricter']['reversing'][k], 100 * pool[a][0] / sum(pool[a]), 2e-5)
            same('without the neural net, at 10', v['without_net'][0], float(np.mean([np.mean(q) for q in rest.values()])), 2e-5)


def remedies(folder='remedies', home='census'):
    v = told('remedies')
    c, ref, rng = v['cutoffs'], np.load(RESULTS / 'figures/story.npz')['reference'], np.random.default_rng(14)
    same('usual cut-off', c['usual'], float(stats.t.ppf(.975, 9)), 1e-6)
    y = ref - ref.mean()
    t = np.concatenate([t_of(y[rng.integers(0, len(y), (100_000, 10))]) for _ in range(10)])
    same('t below the usual cut-off with equal models', c['beyond_low'], 100 * float((t < -c['usual']).mean()), .15)
    same('t above it', c['beyond_high'], 100 * float((t > c['usual']).mean()), .05)
    lo, hi = np.quantile(t, [.025, .975])
    same('borrowed cut-off, low', c['low'], float(lo), .06)
    same('borrowed cut-off, high', c['high'], float(hi), .03)
    clear, table = mostly_wrong([home], 'log loss', 'as trained')
    sums = defaultdict(list)
    for r in read(folder, 'tests'):
        k = r['data'], r['worse'], r['better']
        if (r['arm'], r['version'], r['alpha']) == ('log loss', 'as trained', '0.05') and k in clear and int(r['n']) in SIZES:
            group = 'affected' if any(table[k][n] for n in SIZES) else 'other'
            sums[group, r['test'], r['n']].append((100 * int(r['wrong']) / int(r['draws']), 100 * int(r['right']) / int(r['draws'])))
    same('borrowed shape: largest share of wrong winners of any pair', v['largest'], max(w for (_, test, _), q in sums.items() if test == 'borrowed shape' for w, _ in q), 2e-5)
    for group in ('affected', 'other'):
        for test in ('t-test', 'borrowed shape'):
            for n in ('10', '20', '50'):
                w, r = np.mean(sums[group, test, n], 0)
                same(f'{test}, {group} pairs, {n}: wrong', v[group][test][n][0], float(w), 2e-5)
                same(f'{test}, {group} pairs, {n}: right', v[group][test][n][1], float(r), 2e-5)
        rest = [np.abs(np.subtract(v[group][test][n], np.mean(sums[group, test, n], 0))).max() for test in v[group] for n in ('10', '20', '50')]
        same(f'all {len(v[group])} tests, {group} pairs: largest gap', float(max(rest)), 0., 2e-5)
    safe = [test for test in v['affected'] if all(np.mean(sums['affected', test, n], 0)[0] <= 2.5 for n in ('10', '20', '50'))]
    same('tests that stay below 2.5 % at every size: ' + ', '.join(safe), len(safe), 1, 0)


def portion(folder, keep, start='', name=lambda r: r['data']):
    """Mean over data sets of the per cent of clear pairs that are mostly wrong at p < .005, at 10, 20 and 50 examples."""
    clear, hit = set(), {}
    for r in read(folder, 'pairs', start):
        if keep(r) and float(r['z_blocks']) >= 3:
            clear.add((name(r), r['worse'], r['better']))
    for r in read(folder, 'counts', start):
        k = name(r), r['worse'], r['better']
        if keep(r) and r['alpha'] == '0.005' and k in clear and int(r['n']) in SIZES:
            w, g = int(r['wrong']), int(r['right'])
            hit[(*k, int(r['n']))] = w + g >= 5e-4 * int(r['draws']) and w > g
    sets = sorted({k[0] for k in clear})
    return [float(np.mean([100 * np.mean([hit[(*k, n)] for k in clear if k[0] == d]) for d in sets])) for n in SIZES]


def both(what, quoted, again):
    same(what, max(abs(a - b) for a, b in zip(quoted[:3], again)), 0., 2e-5)


def cause():
    v = told('cause')
    p, story = v['pairs'], v['story']
    clear, table = mostly_wrong(['census'], 'log loss', 'as trained')
    expects, loses = {}, {}                                                          # what each model expects to lose, by the entropy of its forecasts, and what it loses
    for d in sorted({k[0] for k in clear}):
        z = np.load(HOME / 'store' / f'{d}.npz')
        rain = z['y_held'] == 1
        for m, q in zip(z['names'], np.clip(z['held|log loss'].astype(float), .001, .999).T):
            expects[d, str(m)], loses[d, str(m)] = float(stats.bernoulli(q).entropy().mean()), float(-np.log(np.where(rain, q, 1 - q)).mean())
    hit = {k for k in clear if any(table[k][n] for n in SIZES)}
    less = {k for k in clear if expects[k[0], k[1]] < expects[k[0], k[2]]}
    same('affected pairs, those whose worse model promises less; the same for others', [p['affected'], p['affected_promising_less'], p['others'], p['others_promising_less']],
         [len(hit), len(hit & less), len(clear) - len(hit), len(less - hit)], 0)
    same('clear pairs whose worse model really loses more', len(clear), sum(loses[k[0], k[1]] > loses[k[0], k[2]] for k in clear), 0)
    here = {k for k in clear if k[0] == story['data']}
    same('pairs of the story\'s data: affected, changing order, both', [story['affected'], story['crossing'], story['crossing_affected']], [len(here & hit), len(here & less), len(here & hit & less)], 0)
    same('false winners and beaten models there', [len(story['false_winners']), len(story['beaten'])], [len({k[1] for k in here & hit} & set(story['false_winners'])), len({k[2] for k in here & hit} & set(story['beaten']))], 0)
    if v['away']:                                                                    # the prediction for the other states
        clear, table = mostly_wrong(['shift'], 'log loss', 'as trained')
        for d in {k[0] for k in clear}:
            home, other = d.split(' in ')
            z = np.load(HOME / 'store' / f'{home}.npz')
            for m, q in zip(z['names'], np.clip(z[f'{other}|log loss'].astype(float), .001, .999).T):
                expects[d, str(m)] = float(stats.bernoulli(q).entropy().mean())
        hit, less = {k for k in clear if any(table[k][n] for n in SIZES)}, {k for k in clear if expects[k[0], k[1]] < expects[k[0], k[2]]}
        a, n, b, m = len(hit & less), len(hit), len(less - hit), len(clear) - len(hit)
        same('the same in the other states', [v['away'][w] for w in ('affected_promising_less', 'affected', 'others_promising_less', 'others')], [a, n, b, m], 0)
        same('prediction (at least 90 % and at most 15 %) holds', int(v['away']['holds']), int(100 * a >= 90 * n and 100 * b <= 15 * m), 0)
    for slope, q in v['slopes'].items():
        both(f'slope {slope}, largest gap at 10, 20, 50', q, portion('slopes', lambda r: abs(float(r['slope']) - float(slope)) < 1e-9))


def checks():
    v = told('checks')
    trained = lambda r, arm='log loss': (r['arm'], r['version']) == (arm, 'as trained')          # noqa: E731
    both('log loss, used data', v['scores']['log loss'], portion('rehearsal', trained, 'compare'))
    both('wider cap', v['scores']['wider cap'], portion('clipping', trained))
    for name in ('Brier score', 'absolute error', 'error rate'):
        both(name, v['scores'][name], portion('controls', lambda r: r['score'] == name))
    clear, table = mostly_wrong(['rehearsal'], 'log loss', 'as trained')
    hit = {k for k in clear if any(table[k][n] for n in SIZES)}
    for rows, q in v['rows'].items():
        test, start = ('t-test', 'judge-100-') if rows == 't-test' else ('borrowed shape', f'judge-{rows.split()[0].replace(",", "")}-')
        got = defaultdict(list)
        for r in read('borrowing', 'tests', start):
            if (r['test'], r['alpha']) == (test, '0.05') and int(r['n']) in SIZES and (r['data'], r['worse'], r['better']) in hit:
                for side in ('wrong', 'right'):
                    got[side, int(r['n'])].append(100 * int(r[side]) / int(r['draws']))
        for side in ('wrong', 'right'):
            both(f'rows to borrow from: {rows}, {side}', q[side], [float(np.mean(got[side, n])) for n in SIZES])


def moved():
    v = told('moved')
    for folder, where in (('census', 'at home'), ('shift', 'away')):
        for i, version in enumerate(('as trained', 'recalibrated')):
            clear, table = mostly_wrong([folder], 'log loss', version)
            sets = {d: [k for k in clear if k[0] == d] for d in {k[0] for k in clear}}
            q = v['curves'][f'{version}, {where}']
            same(f'{version}, {where}: largest gap over {len(q)} sizes', max(abs(u - np.mean([100 * np.mean([table[k][int(n)] for k in g]) for g in sets.values()])) for n, u in q.items()), 0., 2e-5)
            if folder == 'shift':
                same(f'{version}: moves', len(v['tiles']), len(sets), 0)
                same(f'{version}: largest gap over the moves', max(abs(v['tiles'][d][i] - 100 * np.mean([table[k][10] for k in g])) for d, g in sets.items()), 0., 2e-5)
    warning(v['warned']['at home'], 'census')
    warning(v['warned']['away'], 'shift')
    if v['repaired']:                                                                # affected pairs come from `shift`, the test sets from the runs with borrowed cut-offs
        clear, table = mostly_wrong(['shift'], 'log loss', 'as trained')
        got = defaultdict(list)
        for r in read('borrowing-away', 'tests'):
            k = place(r), r['worse'], r['better']
            if (r['alpha'], r['n']) == ('0.05', '10') and k in clear:
                got[r['test'], any(table[k][n] for n in SIZES)].append((100 * int(r['wrong']) / int(r['draws']), 100 * int(r['right']) / int(r['draws']), k[0].startswith('coverage-tx')))
        for test, q in v['repaired'].items():
            hit, other = (np.array(got[test, w]) for w in (True, False))
            same(f'away, {test}: affected pairs', len(q['wrong']), len(hit), 0)
            for i, side in enumerate(('wrong', 'right')):
                same(f'away, {test}, {side}: largest gap over the pairs', float(np.abs(np.sort(q[side]) - np.sort(hit[:, i])).max()), 0., 1e-4)
                same(f'away, {test}, {side}: average of affected pairs', q['mean'][i], float(hit[:, i].mean()), 1e-6)
                same(f'away, {test}, {side}: average of the others', q['mean_other'][i], float(other[:, i].mean()), 1e-6)
            above = hit[hit[:, 0] > 2.5]
            same(f'away, {test}: pairs above 2.5 %, insurance models from Texas among them', [q['above'], q['above_texan_insurance']], [len(above), int(above[:, 2].sum())], 0)
            same(f'away, {test}: largest', q['largest'], float(hit[:, 0].max()), 1e-6)


def published():
    """The language models' answers, read again from the published files, with the answer key of the original exam. -> names, log-likelihoods, right options, subjects"""
    import pyarrow as pa
    import pyarrow.parquet as pq
    with pa.memory_map(str(EXAM)) as f:
        key = {(r['subject'], r['question'].strip() + ''.join(f'\n{a}. {c}' for a, c in zip('ABCD', r['choices'])) + '\nAnswer:'): r['answer'] for r in pa.ipc.open_stream(f).read_all().to_pylist()}
    said = {}
    for m in sorted(d.name for d in ANSWERS.iterdir()):
        said[m] = {}
        for p in (ANSWERS / m).glob('*.parquet'):
            subject, times = re.search(r'Test-([a-z_]+)', p.name)[1], Counter()
            t = pq.read_table(p, columns=['example', 'predictions'])
            for text, v in zip(t['example'].to_pylist(), t['predictions'].to_pylist()):
                text = text.strip()
                said[m][subject, text, times[text]] = json.loads(v) if isinstance(v, str) else v
                times[text] += 1
    common = sorted(set.intersection(*map(set, said.values())), key=lambda k: f'{hashlib.sha1((k[0] + chr(10) + k[1]).encode()).hexdigest()[:16]}-{k[2]}')       # the engine's order, so that both draw the same quarter
    return list(said), np.array([[said[m][k] for m in said] for k in common]), np.array([key[k[:2]] for k in common]), np.array([k[0] for k in common])


def small_tests(job):
    """Fresh test sets for one pair. x: loss of the worse model minus loss of the better one. -> {size: per cent that name the worse and the better one at p < .005}"""
    x, seed, some = job
    rng, out = np.random.default_rng(seed), {}
    for n, rounds in ((10, 40), (20, 20), (50, 10)):
        t = np.concatenate([t_of(x[rng.integers(0, len(x), (10_000, n))]) for _ in range(round(rounds * some))])
        c = stats.t.ppf(1 - .005 / 2, n - 1)
        out[n] = 100 * float((t < -c).mean()), 100 * float((t > c).mean())
    return out


def right_option_loss(z, gold):
    return -np.log(np.clip(np.exp(z[np.arange(len(gold)), :, gold] - special.logsumexp(z, axis=2)), .001, .999))


def in_order(A, B, names, others, block):
    """Every column of A against every column of B. -> {(worse, better): loss of the worse minus loss of the better} where the order is clear"""
    out, groups = {}, [np.flatnonzero(block == s) for s in sorted(set(block))]
    for i, a in enumerate(names):
        for j, b in enumerate(others):
            x = A[:, i] - B[:, j]
            m = x.mean()
            if a == b or abs(m) < 5 * x.std() / math.sqrt(len(x)):
                continue
            sums = np.array([(x[g] - m).sum() for g in groups])                                  # a subject counts as one unit
            if abs(m) * len(x) >= 3 * math.sqrt((sums ** 2).sum() * len(sums) / (len(sums) - 1)):
                out[(a, b) if m > 0 else (b, a)] = x if m > 0 else -x
    return out


def tested(pairs, some=1.):
    with multiprocessing.Pool(min(8, len(os.sched_getaffinity(0)))) as pool:
        return dict(zip(pairs, pool.map(small_tests, [(x, k, some) for k, x in enumerate(pairs.values())], chunksize=2)))


def mostly_wrong_at(tests):
    return {n: {k for k, r in tests.items() if sum(r[n]) >= .05 and r[n][0] > r[n][1]} for n in SIZES}


def language_models():
    """The whole experiment again. Pairs whose share is close to one half can fall on either side in fresh draws, so two of them may differ (three among the surer copies)."""
    v = told('language-models')
    names, z, gold, block = published()
    names = [m.replace('__', '/') for m in names]
    cal, held = np.split(np.random.default_rng(3).permutation(len(gold)), [round(.25 * len(gold))])
    factor = []
    for k in range(len(names)):
        u, g = z[cal, k], z[cal, k, gold[cal]]
        fit = lambda b: float((special.logsumexp(math.exp(b) * u, axis=1) - math.exp(b) * g).mean())          # noqa: E731
        factor.append(math.exp(optimize.minimize_scalar(fit, bounds=(-4.6, 4.6), method='bounded', options=dict(xatol=1e-7)).x))
    z, gold, block = z[held], gold[held], block[held]
    fixed = z * np.array(factor)[:, None]
    same('language models, questions', [v['competitors'], v['questions']], [len(names), len(gold)], 0)
    loss, p = right_option_loss(z, gold), special.softmax(z, axis=2)
    expects = -(p * np.log(np.clip(p, .001, .999))).sum(2).mean(0)
    same('promised and real losses, largest gap', max(abs(v['promised'][m] - expects[k]) + abs(v['loss'][m] - loss[:, k].mean()) for k, m in enumerate(names)), 0., 1e-5)          # the table keeps six digits
    for version, L in (('as trained', loss), ('recalibrated', right_option_loss(fixed, gold))):
        pairs = in_order(L, L, names, names, block)
        tests = tested(pairs)
        bad_at, t, m = mostly_wrong_at(tests), v['tiles'][version], len(pairs)
        affected = set.union(*bad_at.values())
        same(f'{version}: pairs with a clear order', t['clear'], m, 0)
        same(f'{version}: mostly wrong at ten questions', t['red'], len(bad_at[10]), 2)
        same(f'{version}: undecided at ten questions', t['silent'], sum(sum(r[10]) < .05 for r in tests.values()), 2)
        for n in SIZES:
            same(f'{version}: per cent of pairs mostly wrong at {n}', v['curves'][version][str(n)], 100 * len(bad_at[n]) / max(m, 1), 200 / max(m, 1) + 1e-4)
        same(f'{version}: affected pairs', v['cases'][version], len(affected), 2)
        if version == 'as trained':
            again = Counter(worse for worse, _ in affected)
            same('false wins that differ, over all models', sum(abs(again[m] - v['false_winners'].get(m, 0)) for m in {*again, *v['false_winners']}), 0, 2)
            same('distance of the median pair in standard deviations', v['apart']['here'], float(np.median([x.mean() / x.std() for x in pairs.values()])), 1e-4)
            for pair, size in v['sizes'].items():
                x = pairs[tuple(pair.split(' > '))]
                x = x / x.std()
                gap = lambda d: rate(-x, d / math.sqrt(1 + d * d)) - rate(x, d / math.sqrt(1 + d * d))          # noqa: E731
                near = stats.t.ppf(.9975, size - 1) / math.sqrt(size - 1)
                d = optimize.brentq(gap, .8 * near, 1.25 * near, xtol=1e-3)
                same(f'size computed for {pair}', size, optimize.brentq(lambda m: stats.t.ppf(.9975, m - 1) / math.sqrt(m - 1) - d, 3, 1e5), .02 * size)
    same('and in the census', v['apart']['census'], float(np.median([float(r['delta']) for r in mostly_wrong(['census'], 'log loss', 'as trained')[0].values()])), 1e-4)
    one = right_option_loss(fixed, gold)
    for slope in ('0.25', '0.5', '0.7'):
        pairs = in_order(right_option_loss(fixed / float(slope), gold), one, [f'{m} *' for m in names], names, block)
        bad_at, m = mostly_wrong_at(tested(pairs, .5)), len(pairs)
        same(f'copies at slope {slope}: pairs with a clear order', v['surer'][slope][3], m, 0)
        for k, n in enumerate(SIZES):
            same(f'copies at slope {slope}: per cent mostly wrong at {n}', v['surer'][slope][k], 100 * len(bad_at[n]) / m, 300 / m + 1e-4)


def gallery():
    v, sizes = told('gallery'), []
    clear, table = mostly_wrong(['census'], 'log loss', 'as trained')
    for k, r in clear.items():
        if any(table[k][n] for n in SIZES):
            sizes.append(float(r['law_0.005'] or 'nan'))
    same('pairs, smallest and largest size', [v['pairs'], round(v['smallest'], 1), round(v['largest'], 1)], [len(sizes), round(float(np.nanmin(sizes)), 1), round(float(np.nanmax(sizes)), 1)], 0)


FLU = Path(os.environ.get('DATA_FOLDER', 'data'))
CRITICAL = np.r_[np.nan, np.nan, stats.t.isf(.025, np.arange(1, 60))]                         # by number of weeks


def old_flu():
    """The published scores, read line by line. -> {weeks ahead: models x sets x weeks}, seasons of the sets; only models with three quarters of the targets in every season"""
    rows, days = {}, defaultdict(set)
    with (FLU / 'flusight-network/scores.csv').open() as h:
        for r in csv.DictReader(h):
            season = int(r['Season'][:4])
            if r['Target'].strip()[1:].startswith(' wk ahead') and 2010 <= season <= 2016 and r['Multi bin score'] not in ('', 'NA') and r['Score'] not in ('', 'NA'):
                day = int(r['Year']), int(r['Epiweek'])
                days[season].add(day)
                rows[r['Model'], int(r['Target'].strip()[0]), season, r['Location'], day] = min(10., -float(r['Multi bin score']))
    return cube(rows, {q: sorted(v) for q, v in days.items()}, Counter(k[1] for k in {k[1:] for k in rows}))


def cube(rows, days, targets):
    have = Counter((k[0], k[2]) for k in rows)
    models = sorted(m for m in {k[0] for k in rows} if all(have[m, q] >= .75 * n for q, n in targets.items()))
    sets, steps = sorted({k[2:4] for k in rows}), sorted({k[1] for k in rows})
    M, S, D = ({v: k for k, v in enumerate(a)} for a in (models, sets, {}))
    D = {q: {d: k for k, d in enumerate(v)} for q, v in days.items()}
    out = {h: np.full((len(models), len(sets), max(map(len, days.values()))), np.nan) for h in steps}
    for (m, h, q, p, d), v in rows.items():
        if m in M:
            out[h][M[m], S[q, p], D[q][d]] = v
    return models, out, np.array([q for q, _ in sets])


def flu_file(job):
    """One submission: twice the mean quantile loss of log(admissions + 1), for every place and horizon with all 23 quantiles"""
    path, day, truth = job
    if path.suffix == '.parquet':
        import pyarrow.parquet as pq
        lines = pq.read_table(path).to_pylist()
    else:
        with path.open() as h:
            lines = list(csv.DictReader(h))
    level = [.01, .025] + [k / 20 for k in range(1, 20)] + [.975, .99]
    got = defaultdict(dict)
    for r in lines:
        if r['target'] == 'wk inc flu hosp' and r['output_type'] == 'quantile' and int(float(r['horizon'])) in range(4):
            got[str(r['location']), int(float(r['horizon']))][round(float(r['output_type_id']), 4)] = max(float(r['value']), 0.)
    out = {}
    for (p, h), q in got.items():
        y = truth.get((p, h))
        if y is not None and all(a in q for a in map(lambda a: round(a, 4), level)):
            z = [math.log1p(q[round(a, 4)]) - math.log1p(y) for a in level]
            out[p, h] = 2 * sum((1 - a) * u if u >= 0 else -a * u for a, u in zip(level, z)) / 23
    return out


def new_flu():
    from datetime import date, timedelta
    home, season = FLU / 'flusight-hub', lambda d: int(d[:4]) - (int(d[5:7]) < 8)
    with (home / 'auxiliary-data/locations.csv').open() as h:
        places = {r['location'] for r in csv.DictReader(h)}
    with (home / 'target-data/target-hospital-admissions.csv').open() as h:
        known = {(r['location'], r['date']): float(r['value']) for r in csv.DictReader(h)
                 if r['value'] not in ('', 'NA') and r['location'] in places and not '2024-04-27' < r['date'] < '2024-11-01'}
    files = {(p.parent.name, p.name[:10]): p for p in (home / 'model-output').glob('*/*') if re.match(r'\d{4}-\d\d-\d\d-', p.name) and p.suffix in ('.csv', '.parquet') and season(p.name) in (2023, 2024, 2025)}
    many = Counter(d for _, d in files)
    files = {k: p for k, p in files.items() if many[k[1]] >= 10}
    truth = {d: {(p, h): known[p, e] for h in range(4) for e in [str(date.fromisoformat(d) + timedelta(7 * h))] for p in places if (p, e) in known} for d in {d for _, d in files}}
    targets, most = Counter(), Counter()
    for d, v in truth.items():
        targets[season(d)] += len(v)
    for m, d in files:
        most[m, season(d)] += len(truth[d])
    todo = [k for k in files if all(most[k[0], q] >= .75 * n for q, n in targets.items())]
    with multiprocessing.Pool(6) as pool:
        got = pool.map(flu_file, [(files[k], k[1], truth[k[1]]) for k in todo], chunksize=20)
    rows = {(m, h, season(d), p, d): v for (m, d), g in zip(todo, got) for (p, h), v in g.items()}
    return cube(rows, {q: sorted(d for d in truth if season(d) == q) for q in targets}, targets)


def flu_facts(models, steps, season, needed):
    """Every pair at every horizon with textbook formulas. -> what the figure quotes"""
    clear, bad, ways, ahead, used = 0, Counter(), defaultdict(list), Counter(), set()
    for h, A in steps.items():
        for i in range(len(models)):
            for j in range(i):
                d = A[i] - A[j]
                x = d[np.isfinite(d)]
                if not len(x) or x.std() == 0:
                    continue
                g = -1 if x.mean() < 0 else 1                                      # afterwards positive where the worse model loses
                d, x, k = g * d, g * x, np.isfinite(d).any(1).sum()
                per = np.nansum(d - x.mean(), 1)
                if x.mean() / x.std() * math.sqrt(len(x)) < 5 or x.mean() * len(x) / math.sqrt((per ** 2).sum() * k / (k - 1)) < 3 or sum(np.nanmean(d[season == q]) > 0 for q in set(season)) < needed:
                    continue
                clear += 1
                worse, better = (models[i], models[j]) if g > 0 else (models[j], models[i])
                used |= {worse, better}
                here = np.isfinite(d).sum(1) >= 20
                r, q, n = d[here], season[here], np.isfinite(d[here]).sum(1)
                mean, sem = np.nansum(r, 1) / n, np.maximum(np.nanstd(r, 1, ddof=1), 1e-9) / np.sqrt(n)
                e = np.nan_to_num(r - mean[:, None])
                var = (e * e).sum(1) + 2 * sum((1 - lag / 5) * (e[:, lag:] * e[:, :-lag]).sum(1) for lag in range(1, 5))
                z = mean / np.sqrt(np.maximum(var, 1e-18) / n / (n - 1))
                t, c = mean / sem, CRITICAL[n]
                borrowed = np.zeros(len(t))
                for one in set(q):
                    rest = q != one
                    past = sorted((mean[rest] - np.nansum(r[rest]) / n[rest].sum()) / sem[rest])
                    take = int(.025 * (len(past) + 1))
                    if take:
                        borrowed[~rest] = 1. * (t[~rest] > past[-take]) - 1. * (t[~rest] < past[take - 1])
                said = {'t-test': np.sign(t) * (abs(t) > c), 'mean alone': np.sign(mean), 'Diebold-Mariano': np.sign(z) * (abs(z) > c), 'borrowed from other seasons': borrowed}
                for w, u in said.items():
                    ways[w].append([100 * np.mean(np.array(u) == -1), 100 * np.mean(np.array(u) == 1)])
                w, r = (sum(u == q for u in said['t-test']) for q in (-1, 1))
                if w > r and w >= 5:
                    bad[str(h)] += 1
                    ahead[worse] += 1
    return dict(clear=clear, models=len(used), upside_down=sum(bad.values()), by_step=dict(bad), winners=dict(ahead)), {k: np.mean(q, 0) for k, q in ways.items()}


def flu_pairs(A, season, needed):
    """Differences of every clear pair at one horizon, sets x weeks, positive where the worse model loses"""
    for i in range(len(A)):
        for j in range(i):
            d = A[i] - A[j]
            x = d[np.isfinite(d)]
            if len(x) and x.std() > 0:
                g, k = (-1 if x.mean() < 0 else 1), np.isfinite(d).any(1).sum()
                d, x = g * d, g * x
                per = np.nansum(d - x.mean(), 1)
                if x.mean() / x.std() * math.sqrt(len(x)) >= 5 and x.mean() * len(x) / math.sqrt((per ** 2).sum() * k / (k - 1)) >= 3 and sum(np.nanmean(d[season == q]) > 0 for q in set(season)) >= needed:
                    yield d


def flu_early(models, steps, season, needed, k):
    share = []
    for A in steps.values():
        said = []
        for d in flu_pairs(A, season, needed):
            r = np.array([w[:k] for w in (row[np.isfinite(row)] for row in d) if len(w) >= k]).reshape(-1, k)               # none, if no season is that long
            t = r.mean(1) / np.maximum(r.std(1, ddof=1), 1e-9) * math.sqrt(k)
            w, b = (t < -CRITICAL[k]).sum(), (t > CRITICAL[k]).sum()
            said.append(w > b and w >= 5)
        share.append(100 * np.mean(said))
    return float(np.mean(share))


def flu_random(steps, season, needed, sizes, alpha=.05, draws=20_000):
    """Fresh draws with NumPy. Only comparisons near the border can fall on the other side, so the shares agree to about a point."""
    rng, out = np.random.default_rng(99), []
    for n in sizes:
        share = []
        for A in steps.values():
            said = []
            for d in flu_pairs(A, season, needed):
                x = d[np.isfinite(d)]
                t = t_of(x[rng.integers(0, len(x), (draws, n))])
                c = stats.t.ppf(1 - alpha / 2, n - 1)
                w, b = (t < -c).sum(), (t > c).sum()
                said.append(w > b and w + b >= 5e-4 * draws)
            share.append(100 * np.mean(said))
        out.append(float(np.mean(share)))
    return out


def flu():
    v = told('flu')
    gap = lambda a, b: float(np.abs(np.array(list(a), float) - np.array(list(b), float)).max())          # noqa: E731
    for name, read_again, needed in (('flu_old', old_flu, 6), ('flu_new', new_flu, 3)):
        models, steps, season = read_again()
        facts, ways = flu_facts(models, steps, season, needed)
        for k, q in facts.items():
            same(f'{name}: {k}', v[name][k], q, 0)
        for k, q in ways.items():
            same(f'{name}: {k}, wrong and right, largest gap', float(np.abs(q - v[name]['ways'][k]).max()), 0., 1e-3)
        same(f'{name}: judged after k weeks, largest gap', gap(v[name]['early'].values(), [flu_early(models, steps, season, needed, int(k)) for k in v[name]['early']]), 0., 1e-6)
        again = flu_random(steps, season, needed, (5, 10, 20))
        same(f'{name}: random sets of 5, 10 and 20 weeks, largest gap', gap([v[name]['random'][k] for k in ('5', '10', '20')], again), 0., 1.5)
        again = flu_random(steps, season, needed, (10, 20, 50), alpha=.005)
        same(f'{name}: overview, random sets of 10, 20 and 50 weeks, largest gap', gap(told('overview')[name.replace('_', '-')]['bad'], again), 0., 1.5)
        if name == 'flu_old':
            a, b, h = v['pair']
            d = steps[h][models.index(a)] - steps[h][models.index(b)]
            t = [stats.ttest_1samp(r[np.isfinite(r)], 0) for r in d]
            same('the pair shown: sets, wrong, right', [v['pair_sets'], v['pair_wrong'], v['pair_right']], [len(t), sum(q.pvalue < .05 and q.statistic < 0 for q in t), sum(q.pvalue < .05 and q.statistic > 0 for q in t)], 0)



# ---------------------------------------------------------------- banner views: from the stored forecasts of the ten models, with fresh draws

ADS = Path(os.environ.get('DATA_FOLDER', 'data')) / 'criteo-attribution/criteo_attribution_dataset.tsv.gz'
SHAPE, NAMES = {}, {}                                                # shared with the helper processes


def rate_of_rare(v, w, r):
    """`rate` for a weighted sample whose rare values are thousands of times larger than the usual ones."""
    lw = np.log(w / w.sum())

    def inner(c):
        y = c * v - r * (v * v + c * c) / 2
        top = y.max()
        if top <= 0:
            return -np.inf
        k = lambda s: float(special.logsumexp(s * y + lw))          # noqa: E731
        return min(0., optimize.minimize_scalar(k, bounds=(0, 40 / top), method='bounded', options=dict(xatol=1e-6 / top)).fun)
    grid = np.geomspace(1e-5, 20, 60) * math.sqrt((w * v * v).sum() / w.sum())
    near = grid[int(np.argmax([inner(c) for c in grid]))]
    return -max(0. if (q := inner(c)) > -1e-12 else q for c in np.geomspace(near / 1.35, near * 1.35, 25))


def coarse(x, digits=3):
    """The distinct values of x at three significant digits, and how often each occurs"""
    scale = 10. ** (np.floor(np.log10(np.maximum(abs(x), 1e-12))) - digits + 1)
    return np.unique(np.round(x / scale) * scale, return_counts=True)


def turning_of_rare(job):
    (i, j), told_d = job
    v, w = coarse(SHAPE['held'][:, i].astype(float) - SHAPE['held'][:, j], 2)
    gap = lambda d: rate_of_rare(-v, w, d / math.sqrt(1 + d * d)) - rate_of_rare(v, w, d / math.sqrt(1 + d * d))          # noqa: E731
    try:
        return float(optimize.brentq(gap, .85 * told_d, 1.18 * told_d, xtol=.004 * told_d))
    except ValueError:
        return math.nan


def drawn_again(job):
    """Shares of random sets of n views that name the worse and the better model: by Student's cut-off at .05 and .005, and at .05 by cut-offs from the calibrating days"""
    (i, j), n, draws, repair, seed = job
    rng, step = np.random.default_rng(seed), max(1, 4_000_000 // n)
    x, z = SHAPE['held'][:, i] - SHAPE['held'][:, j], SHAPE['cal'][:, i] - SHAPE['cal'][:, j]
    deal = lambda a: np.concatenate([t_of(a[rng.integers(0, len(a), (min(step, draws - k), n))].astype(float)) for k in range(0, draws, step)])          # noqa: E731
    t, out = deal(x), []
    for alpha in (.05, .005):
        c = stats.t.ppf(1 - alpha / 2, n - 1)
        out += [float((t < -c).mean()), float((t > c).mean())]
    if repair:
        lo, hi = np.quantile(deal(z - z.mean()), (.025, .975))
        out += [float((t < lo).mean()), float((t > hi).mean())]
    return out


def campaigns():
    v, store = told('campaigns'), HOME / 'store'
    z = np.load(store / 'campaigns.npz')
    day, y, group = z['day'], z['y'].astype(int), z['campaign']
    held, cal = day >= 22, (day == 20) | (day == 21)
    raw = os.popen(f"zcat {ADS} | awk -F'\\t' 'NR>1 && $1 >= 22 * 86400 {{n[$3]++; c[$3] += $4}} END {{for (i in n) print n[i], c[i]}}'").read()
    raw = sorted(tuple(map(int, r.split())) for r in raw.splitlines())
    size, first = np.unique(group[held], return_counts=True), np.argsort(group[held], kind='stable')
    bought = np.add.reduceat(y[held][first], np.r_[0, np.cumsum(size[1])[:-1]])
    same('views and purchases per campaign in the test days, against the file itself', len(raw), len(size[0]) if raw == sorted(zip(size[1].tolist(), bought.tolist())) else -1, 0)
    same('views that led to a purchase, test days (%)', v['rate'], 100 * y[held].mean(), 1e-5)                     # the tables keep six digits

    names, loss = [], {'held': [], 'cal': []}
    for k in range(10):
        q = np.load(store / f'campaigns-{k:02d}.npz')
        names.append(json.loads((store / f'campaigns-{k:02d}.json').read_text())['notes']['kind'])
        for part, key, truth in (('held', 'held|log loss', y[held]), ('cal', 'calibrate|log loss', y[cal])):
            f = np.clip(q[key].astype(float), 1e-6, 1 - 1e-6)
            loss[part].append(np.where(truth == 1, -np.log(f), -np.log1p(-f)).astype(np.float32))
    SHAPE.update({k: np.column_stack(a) for k, a in loss.items()})

    clear, N, starts = {}, int(held.sum()), np.r_[0, np.cumsum(size[1])[:-1]]
    for i in range(10):
        for j in range(i):
            x = SHAPE['held'][:, i].astype(float) - SHAPE['held'][:, j]
            m, per = x.mean(), None
            if abs(m) / x.std() * math.sqrt(N) >= 5:
                per = np.add.reduceat((x - m)[first], starts)
                if abs(m) * N / math.sqrt((per ** 2).sum() * len(per) / (len(per) - 1)) >= 3:
                    clear[(i, j) if m > 0 else (j, i)] = per
    same('clear pairs', v['clear'], len(clear), 0)

    engine = {}                                                                      # what the engine drew, read as plain text
    for r in read('campaigns', 'counts'):
        if r['arm'] == 'log loss' and r['version'] == 'as trained' and r['alpha'] == '0.005':
            engine[names.index(r['worse']), names.index(r['better']), int(r['events'])] = [float(r[k]) / float(r['draws']) for k in ('wrong', 'right')]
    mostly = lambda q: q[0] + q[1] >= 5e-4 and q[0] > q[1]          # noqa: E731
    few, many = (1, 2, 3, 5, 7, 10), (1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 100)
    hit = [p for p in clear if any(mostly(engine[(*p, e)]) for e in few)]
    same('affected pairs, from the engine\'s own counts', v['affected'], len(hit), 0)
    rate = y[held].mean()
    n = {e: max(5, round(e / rate)) for e in many}
    jobs = [(p, n[e], int(min(20_000, max(2_500, 4e7 // n[e]))), p in hit and e in (1, 2, 5, 10, 20, 50), 1000 * a + e) for a, p in enumerate(clear) for e in many]
    law = {(names.index(r['worse']), names.index(r['better'])): r for r in read('campaigns', 'pairs') if r['arm'] == 'log loss' and r['version'] == 'as trained'}
    with multiprocessing.get_context('fork').Pool(min(8, len(os.sched_getaffinity(0)))) as pool:
        again = dict(zip([(*p, e) for p in clear for e in many], pool.map(drawn_again, jobs, chunksize=1)))
        stop = dict(zip(hit, pool.map(turning_of_rare, [(p, float(law[p]['d_star'])) for p in hit if law[p]['d_star']], chunksize=1)))
    told_too, gave = told('mistakes')['ratio'], {}                                     # a mistake: what happened had got a probability below one half
    for i in {i for p in hit for i in p}:
        q = np.load(store / f'campaigns-{i:02d}.npz')['held|log loss']
        gave[i] = np.where(y[held] == 1, q, 1 - q) < .5
    pair = {p: (SHAPE['held'][:, p[0]].astype(float) - SHAPE['held'][:, p[1]], gave[p[0]]) for p in hit}
    lam = {p: d[w].sum() / -d[~w].sum() for p, (d, w) in pair.items() if d[~w].sum() < 0}
    ahead = [100 * (d[w] < 0).mean() for d, w in pair.values()]
    same('mistakes on which the worse model is still ahead (%), lowest and highest pair, largest gap', max(abs(a - b) for a, b in zip(told_too['ahead']['campaigns'][::2], (min(ahead), max(ahead)))), 0., .05)
    same('pairs with a ratio', told_too['0.005']['campaigns']['ratio'], len(lam), 0)
    fresh = {p for p in clear if any(mostly(again[(*p, e)][2:4]) for e in few)}
    same('affected pairs with fresh draws', v['affected'], len(fresh), 2)
    same('clear pairs that are mostly wrong, largest gap over the sizes (points)', max(abs(v['bad'][str(e)] - 100 * np.mean([mostly(again[(*p, e)][2:4]) for p in clear])) for e in few), 0., 8.)
    pick = tuple(names.index(m) for m in v['pair'])
    same('the pair shown, largest gap (points)', max(abs(v[side][str(e)] - 100 * again[(*pick, e)][2 + k]) for e in many for k, side in enumerate(('wrong', 'right'))), 0., 1.6)
    if hit:
        last = []
        for p in hit:                                                                # where the share of wrong ones falls below one half, straight lines on a logarithmic scale
            u = [(e, a / (a + b)) for e in many for a, b in [engine[(*p, e)]] if a + b >= 5e-4]
            k = max(i for i, (_, q) in enumerate(u) if q > .5)
            last.append(math.inf if k == len(u) - 1 else math.exp(math.log(n[u[k][0]]) + (u[k][1] - .5) / (u[k][1] - u[k + 1][1]) * math.log(n[u[k + 1][0]] / n[u[k][0]])) * rate)
        same('last wrong sizes in purchases, largest relative gap', max(abs(a / b - 1) if b < math.inf else float(a != b) for a, b in zip(sorted(v['last']), sorted(last))), 0., 1e-3)
        same('reversal effect sizes, largest relative gap', max(abs(d / float(law[p]['d_star']) - 1) if d == d else 1. for p, d in stop.items()), 0., .1)                     # the engine's 350 steps are 8 % off for one pair; with 1,500 steps the two agree to 1 %
        cut = lambda m: stats.t.ppf(1 - .0025, m - 1) / math.sqrt(m - 1)          # noqa: E731
        ratio = [optimize.brentq(lambda m: cut(m) - d, 2.5, 1e7) * rate / q for (p, d), q in zip(stop.items(), last) if d == d]
        same('size formula within a factor of two', sum(.5 < r < 2 for r in v['ratio']), sum(.5 < r < 2 for r in ratio), 1)
        for k, test in ((0, 't-test'), (4, 'borrowed shape')):
            for s, side in enumerate(('wrong', 'right')):
                same(f'{test}, {side} in the affected pairs, largest gap (points)', max(abs(v['repaired'][test][side][str(e)] - 100 * np.mean([again[(*p, e)][k + s] for p in hit])) for e in (1, 2, 5, 10, 20, 50)), 0., .5)
    seen = defaultdict(lambda: [0, 0, 0])
    for i, j in hit or clear:                                                        # single campaigns, one ordinary t-test each
        x = (SHAPE['held'][:, i].astype(float) - SHAPE['held'][:, j])[first]
        for part, b in zip(np.split(x, starts[1:]), bought):
            if len(part) >= 20 and b >= 1:
                words = '1 to 2' if b < 3 else '3 to 10' if b < 11 else '11 to 30' if b < 31 else '31 to 100' if b < 101 else 'over 100'
                t, c = part.mean() / max(part.std(ddof=1), 1e-300) * math.sqrt(len(part)), stats.t.ppf(.975, len(part) - 1)
                seen[words] = [a + d for a, d in zip(seen[words], (1, t < -c, t > c))]
    same('single campaigns, largest gap (points)', max(abs(a - b) for w, q in v['campaigns'].items() for a, b in zip(q, [seen[w][0], *(100 * k / max(seen[w][0], 1) for k in seen[w][1:])])), 0., .02)


# ---------------------------------------------------------------- skin lesions: from the scores of the 24 networks on every photograph, with fresh draws

SKIN = Path(os.environ.get('DATA_FOLDER', 'data')) / 'ham10000/outputs'


def outlined_again(job):
    """One pair of networks -> shares of random sets that name the worse and the better one, by size: Student at .05 and .005, borrowed cut-offs at .05, Wilcoxon at .005"""
    kind, i, j, seed, *sizes = job
    rng = np.random.default_rng(seed)
    x, z = SHAPE[kind][0][:, i] - SHAPE[kind][0][:, j], SHAPE[kind][1][:, i] - SHAPE[kind][1][:, j]
    out = {}
    for n in sizes or (25, 62, 223):
        d = x[rng.integers(0, len(x), (40_000, n))]
        t, null = t_of(d), t_of((z - z.mean())[rng.integers(0, len(z), (40_000, n))])
        c = [stats.t.ppf(1 - a / 2, n - 1) for a in (.05, .005)]
        lo, hi = np.quantile(null, (.025, .975))
        r = stats.rankdata(np.where(d[:6000] == 0, np.nan, abs(d[:6000])), axis=1, nan_policy='omit')          # zeros are left out, ties share their ranks
        r = np.where(d[:6000] == 0, 0., np.nan_to_num(r))
        plus, m = (r * (d[:6000] > 0)).sum(1), (d[:6000] != 0).sum(1)
        w = (plus - m * (m + 1) / 4) / np.sqrt(np.maximum((r ** 2).sum(1), 1e-9) / 4)
        b = stats.norm.ppf(1 - .0025)
        out[n] = [float(q.mean()) for q in (t < -c[0], t > c[0], t < -c[1], t > c[1], t < lo, t > hi, w < -b, w > b)]
    return out


def masks():
    v, split = told('masks'), np.load(SKIN / 'split.npz')
    part, lesion = split['part'], np.unique(split['lesion'], return_inverse=True)[1]
    same('no lesion in two parts', 1, int(max(len(set(part[lesion == k])) for k in np.flatnonzero(np.bincount(lesion) > 1))), 0)
    names = sorted(f.stem for f in SKIN.glob('*.npz') if f.stem != 'split')
    got, there = [np.load(SKIN / f'{m}.npz') for m in names], part[part > 0]
    for kind in ('overlap', 'distance'):
        a = np.column_stack([g[kind] for g in got]).astype(np.float32).astype(float)
        SHAPE[kind] = a[there == 2], a[there == 1]
    group = np.unique(lesion[part == 2], return_inverse=True)[1]
    G, N = group.max() + 1, len(group)
    same('photographs that judge', v['photographs'], N, 0)
    same('photographs on which a network found nothing', v['misses'], int(sum((g['area'] == 0).sum() for g in got)), 0)
    clear = {}
    for kind in ('overlap', 'distance'):
        for i in range(len(names)):
            for j in range(i):
                x = SHAPE[kind][0][:, i] - SHAPE[kind][0][:, j]
                m, per = x.mean(), np.bincount(group, x - x.mean(), G)
                if x.std() > 0 and abs(m) / x.std() * math.sqrt(N) >= 5 and abs(m) * N / math.sqrt((per ** 2).sum() * G / (G - 1)) >= 3:
                    clear[(kind, i, j) if m > 0 else (kind, j, i)] = None
    same('clear pairs', v['clear'], {k: sum(c[0] == k for c in clear) for k in ('overlap', 'distance')}, 0)
    with multiprocessing.get_context('fork').Pool(min(8, len(os.sched_getaffinity(0)))) as pool:
        again = dict(zip(clear, pool.map(outlined_again, [(*c, k) for k, c in enumerate(clear)], chunksize=4)))
    mostly = lambda q: q[0] + q[1] >= 5e-4 and q[0] > q[1]          # noqa: E731
    drawn = {tuple(r[k] for k in ('score', 'worse', 'better', 'n')): [float(r[k]) / float(r['draws']) for k in ('wrong', 'right')] for r in read('masks', 'counts') if r['alpha'] == '0.005'}
    hit = [c for c in clear if any(mostly(drawn[c[0], names[c[1]], names[c[2]], n]) for n in ('25', '62'))]
    same('affected pairs, from the engine\'s own counts', v['affected'], {k: sum(c[0] == k for c in hit) for k in ('overlap', 'distance')}, 0)
    for kind in ('overlap', 'distance'):
        for test, at, tol in (('t-test', 2, 2.), ('Wilcoxon', 6, 4.)):
            mine = [100 * np.mean([mostly(again[c][n][at:at + 2]) for c in clear if c[0] == kind]) for n in (25, 62, 223)]
            same(f'{kind}, {test}: mostly wrong at 25, 62 and 223, largest gap (points)', max(abs(v['mostly_wrong'][kind][test][str(n)] - q) for n, q in zip((25, 62, 223), mine)), 0., tol)
        D = [SHAPE[kind][0][:, i] - SHAPE[kind][0][:, j] for k, i, j in clear if k == kind]
        same(f'{kind}: clear pairs in which the worse network is closer on more photographs', v['ahead'][kind], [sum(int((d < 0).sum() > (d > 0).sum()) for d in D), len(D)], 0)
    o, few = told('overview')['masks'], (10, 20, 50)
    hit = [c for c in clear if any(mostly(drawn[c[0], names[c[1]], names[c[2]], str(n)]) for n in few)]
    size = {(r['score'], r['worse'], r['better']): float(r['law_0.005']) for r in read('masks', 'pairs') if r['law_0.005']}
    size = {c: size[c[0], names[c[1]], names[c[2]]] for c in hit}
    with multiprocessing.get_context('fork').Pool(min(8, len(os.sched_getaffinity(0)))) as pool:
        small = dict(zip(clear, pool.map(outlined_again, [(*c, 1000 + k, *few) for k, c in enumerate(clear)], chunksize=4)))
        sides = pool.map(safe_size_between, [(*c, .85 * size[c], 1.15 * size[c]) for c in hit], chunksize=1)
    same('overview: clear pairs, affected at 10, 20 or 50 photographs', [o['clear'], o['affected']], [len(clear), len(hit)], 0)
    same('overview: pairs whose computed size a brute-force search confirms within 15 %', len(hit), sum(sides), 0)
    same('overview: mostly wrong at 10, 20 and 50, largest gap (points)', max(abs(a - 100 * np.mean([mostly(small[c][n][2:4]) for c in clear])) for a, n in zip(o['bad'], few)), 0., 1.)
    for test, at in (('t-test', 0), ('borrowed shape', 4)):
        for s, side in enumerate(('wrong', 'right')):
            same(f'overview: {test}, {side} in the affected pairs, largest gap (points)', max(abs(a - 100 * np.mean([small[c][n][at + s] for c in hit])) for a, n in zip(o['repair'][test][side], few)), 0., .6)
    pick = 'distance', names.index(v['pair'][0]), names.index(v['pair'][1])
    d = SHAPE['distance'][0][:, pick[1]] - SHAPE['distance'][0][:, pick[2]]
    same('the pair shown: closer on, farther on (%), mean and median (pixels)', [round(v[k], 3) for k in ('pair_ahead', 'pair_behind', 'pair_mean', 'pair_median')], [round(float(q), 3) for q in (100 * (d < 0).mean(), 100 * (d > 0).mean(), d.mean(), np.median(d))], 0)
    for test, at, tol in (('t-test', 2, .5), ('Wilcoxon', 6, 1.8)):
        same(f'the pair shown, {test}, largest gap (points)', max(abs(v['pair_wins'][test][side][str(n)] - 100 * again[pick][n][at + k]) for n in (25, 62, 223) for k, side in enumerate(('wrong', 'right'))), 0., tol)
    for kind in ('overlap', 'distance'):
        for test, at in (('t-test', 0), ('borrowed shape', 4)):
            for s, side in enumerate(('wrong', 'right')):
                same(f'{kind}, {test}, {side}, largest gap (points)', max(abs(v['repaired'][kind][test][side][str(n)] - 100 * np.mean([again[c][n][at + s] for c in clear if c[0] == kind])) for n in (25, 62, 223)), 0., 1.)


def safe_size_between(job):
    """Does the brute-force rate put the safe size between two numbers of photographs? Rates within 0.5 % of each other are a tie: for one pair they stay within 0.2 % from 13 to 19 photographs, and rounding decides where they cross."""
    kind, i, j, low, high = job
    x = SHAPE[kind][0][:, i] - SHAPE[kind][0][:, j]
    x = x / x.std()
    below, above = ((rate(-x, r), rate(x, r)) for r in ((lambda v: v / math.sqrt(1 + v * v))(stats.t.ppf(1 - .0025, n - 1) / math.sqrt(n - 1)) for n in (low, high)))
    return below[0] < below[1] and above[0] > .995 * above[1]


# ---------------------------------------------------------------- image classifiers: from their raw outputs, with fresh draws

SIGHT = Path(os.environ.get('DATA_FOLDER', 'data')) / 'image-classifiers/outputs'


def seen_again(path):
    """One classifier -> log loss of every photograph as published, its mistakes, and the factor on its outputs that fits the calibrating quarter best"""
    with np.load(path) as a:
        z, gold, classes = a['z'].astype(np.float64), a['gold'].astype(int), a['classes']
    z -= z.max(1, keepdims=True)
    rows, cal = np.arange(len(gold)), np.random.default_rng(3).permutation(len(gold))[:round(len(gold) / 4)]
    of = lambda b, r: b * z[r, gold[r]] - special.logsumexp(b * z[r], axis=1)          # noqa: E731
    f = optimize.minimize_scalar(lambda b: -of(b, cal).mean(), bounds=(.05, 5), method='bounded', options=dict(xatol=1e-4)).x
    p = np.delete(np.exp(z - special.logsumexp(z, axis=1, keepdims=True)), cal, 0)                                          # the loss it expects for itself, on the photographs that do not calibrate
    return -np.log(np.clip(np.exp(of(1., rows)), .001, .999)), z.argmax(1) != gold, float(f), classes[gold] // 10, np.sort(cal), float(-(p * np.log(np.clip(p, .001, .999))).sum() / len(p))


def picked_again(job):
    """Student at .005 and .05 and borrowed cut-offs at .05 for one pair: shares of random sets of 10, 20 and 50 that name the worse and the better one"""
    kind, i, j, repair, seed = job
    rng, out = np.random.default_rng(seed), {}
    x, z = (part[:, i] - part[:, j] for part in SHAPE[kind])
    for n in (10, 20, 50):
        t = t_of(x[rng.integers(0, len(x), (20_000, n))])
        out[n] = [float(q.mean()) for c in (stats.t.ppf(1 - .0025, n - 1), stats.t.ppf(.975, n - 1)) for q in (t < -c, t > c)]
        if repair:
            lo, hi = np.quantile(t_of((z - z.mean())[rng.integers(0, len(z), (40_000, n))]), (.025, .975))
            out[n] += [float((t < lo).mean()), float((t > hi).mean())]
    return out


def photos():
    v = told('photos')
    mostly = lambda q: q[0] + q[1] >= 5e-4 and q[0] > q[1]          # noqa: E731
    for kind, folder in (('photos', 'imagenet-v2'), ('photos-hard', 'imagenet-a')):
        files = sorted((SIGHT / folder).glob('*.npz'))
        names = [f.stem for f in files]
        with multiprocessing.Pool(min(6, len(os.sched_getaffinity(0)))) as pool:
            got = pool.map(seen_again, files, chunksize=2)
        cal, block = got[0][4], got[0][3]
        rest = np.setdiff1d(np.arange(len(block)), cal)
        L, wrong, slope, promise = np.column_stack([g[0] for g in got]), np.column_stack([g[1] for g in got]), np.array([g[2] for g in got]), np.array([g[5] for g in got])
        SHAPE[kind] = L[rest], L[cal]
        group = np.unique(block[rest], return_inverse=True)[1]
        G, N, error = group.max() + 1, len(rest), wrong[rest].mean(0)
        same(f'{kind}: classifiers too sure, middle slope', [v['too_sure'][kind], round(v['slope'][kind], 2)], [int((slope < 1).sum()), round(float(np.median(slope)), 2)], 0)
        same(f'{kind}: fewest and most mistakes, largest gap (points)', max(abs(a - 100 * b) for a, b in zip(v['mistakes'][kind], (error.min(), error.max()))), 0., .01)
        clear = []
        for i in range(len(names)):
            for j in range(i):
                x = L[rest, i] - L[rest, j]
                m, per = x.mean(), np.bincount(group, x - x.mean(), G)
                if abs(m) / x.std() * math.sqrt(N) >= 5 and abs(m) * N / math.sqrt((per ** 2).sum() * G / (G - 1)) >= 3:
                    clear.append((i, j) if m > 0 else (j, i))
        same(f'{kind}: clear pairs', v['clear'][kind], len(clear), 0)
        engine = defaultdict(dict)
        for r in read(kind, 'counts'):
            if r['version'] == 'as trained' and r['alpha'] == '0.005':
                engine[names.index(r['worse']), names.index(r['better'])][int(r['n'])] = [float(r[k]) / float(r['draws']) for k in ('wrong', 'right')]
        hit = [c for c in clear if any(mostly(engine[c][n]) for n in (10, 20, 50))]
        same(f'{kind}: affected pairs, from the engine\'s own counts', v['cases'][kind], len(hit), 0)
        with multiprocessing.get_context('fork').Pool(min(8, len(os.sched_getaffinity(0)))) as pool:
            again = dict(zip(clear, pool.map(picked_again, [(kind, *c, kind == 'photos' and c in hit, 7 * k) for k, c in enumerate(clear)], chunksize=16)))
        same(f'{kind}: mostly wrong at 10, 20 and 50, largest gap (points)', max(abs(v['affected'][kind][str(n)] - 100 * np.mean([mostly(again[c][n]) for c in clear])) for n in (10, 20, 50)), 0., 1.)
        surer = lambda some: 100 * np.mean([slope[i] < slope[j] for i, j in some])          # noqa: E731
        i, j = (names.index(m) for m in v['pair'])
        x, w, q = L[rest, i] - L[rest, j], wrong[rest, i], v['pair_facts'][kind]
        same(f'{kind}: the pair shown, largest gap (points)', max(abs(a - b) for a, b in ((q['ahead'], 100 * (x < 0).mean()), (q['mistakes'], 100 * w.mean()), (q['ahead_when_right'], 100 * (x[~w] < 0).mean()), (q['ahead_when_mistaken'], 100 * (x[w] < 0).mean()))), 0., .05)
        if kind == 'photos-hard':
            same('hard: the worse one is surer (%)', v['surer']['hard'], surer(clear), .1)
            continue
        same('affected and other pairs: the worse one is surer (%), largest gap', max(abs(v['surer']['affected'] - surer(hit)), abs(v['surer']['others'] - surer([c for c in clear if c not in hit]))), 0., .2)
        less = lambda some: 100 * np.mean([promise[i] < promise[j] for i, j in some])          # noqa: E731
        same('affected and other pairs: the worse one promises the smaller loss (%), largest gap', max(abs(v['promises']['affected'] - less(hit)), abs(v['promises']['others'] - less([c for c in clear if c not in hit]))), 0., .2)
        last = []
        for c in hit:                                                                # last wrong size, counted in mistakes of the worse one
            u = [(n, a / (a + b)) for n, (a, b) in sorted(engine[c].items()) if a + b >= 5e-4]
            k = max(k for k, (_, q) in enumerate(u) if q > .5)
            last.append(error[c[0]] * math.exp(math.log(u[k][0]) + (u[k][1] - .5) / (u[k][1] - u[k + 1][1]) * math.log(u[k + 1][0] / u[k][0])) if k + 1 < len(u) else math.inf)
        same('last wrong size in mistakes: tenth, middle, ninth decile, largest gap', max(abs(a - b) for a, b in zip(v['last_in_mistakes'], np.quantile(last, (.1, .5, .9)))), 0., .01)
        same('most mistakes of a wrong winner (%)', v['most_mistakes'], 100 * max(error[i] for i, _ in hit), .01)
        for test, at in (('t-test', 2), ('borrowed shape', 4)):
            same(f'{test}, wrong and right in the affected pairs, largest gap (points)', max(abs(v['repaired'][test][side][str(n)] - 100 * np.mean([again[c][n][at + s] for c in hit])) for n in (10, 20, 50) for s, side in enumerate(('wrong', 'right'))), 0., .3)


# ---------------------------------------------------------------- counting mistakes: from the stored forecasts, with fresh draws

def stored(data):
    name = data.replace(' ', '-')                                                                            # the failure records have names with a space
    return next(p for p in (HOME / 'store' / f'{name}.npz', HOME / 'store' / f'{data}.npz') if p.exists())


def forecasts_again(study, data):
    """-> loss and mistakes of every model on the rows that stand in for the truth"""
    with np.load(stored(data)) as z:
        names = [str(m) for m in z['names']]
        if study in ('failures', 'census', 'tables'):
            p = z['held|log loss'].astype(float)
            right = np.where(z['y_held'][:, None] == 1, p, 1 - p)
            return names, -np.log(np.clip(right, .001, .999)), right < .5
        if study == 'photos':
            left = ~z['calibration']
            return names, z['plain'][left].astype(float), z['wrong'][left]
        q, gold = z['logp'].astype(float), z['gold'].astype(int)
    left = np.random.default_rng(3).permutation(len(gold))[round(len(gold) / 4):]
    own = np.take_along_axis(q, gold[:, None, None], 2)[..., 0] - special.logsumexp(q, axis=2)
    mine, at = np.take_along_axis(q, gold[:, None, None], 2), np.arange(q.shape[2])
    beaten = ((q > mine) | ((q == mine) & (at < gold[:, None, None]))).any(2)                             # published likelihoods are coarse; of two equal first choices the earlier letter counts
    return names, -np.log(np.clip(np.exp(own), .001, .999))[left], beaten[left]


def asked_again(job):
    """One pair: shares of random sets of 10, 20 and 50 in which Student's test at .05 names the worse or the better model and that one made at least 0 to 5 mistakes"""
    key, i, j, seed, draws = job
    L, W = SHAPE[key]
    rng, out = np.random.default_rng(seed), []
    for n in (10, 20, 50):
        r = rng.integers(0, len(L), (draws, n))
        t = t_of(L[r, i] - L[r, j])
        c = stats.t.ppf(.975, n - 1)
        a, b = W[r, i].sum(1), W[r, j].sum(1)
        out.append([[float(((t < -c) & (a >= m)).mean()), float(((t > c) & (b >= m)).mean())] for m in range(6)])
    return out


WHERE = {'failures': ('log loss', 'log loss', 'failures'), 'census': ('log loss', 'log loss', 'remedies'), 'shift': ('log loss', 'log loss', 'borrowing-away'), 'tables': ('log loss', 'log loss', 'tables-remedies'), 'photos': ('image classifiers', 'log loss', 'photos-repair'),
         'photos-hard': ('image classifiers', 'log loss', 'photos-hard-repair'), 'questions': ('language models', 'log loss', 'questions-repair'), 'chat': ('language models', 'log loss', 'chat-repair'),
         'forecasters': ('forecasters', 'log loss', 'forecasters-repair'), 'series': ('forecasts', 'interval score', None), 'flu-old': ('forecasts', 'official', None), 'flu-new': ('forecasts', 'official', None),
         'masks': ('networks', None, None), 'campaigns': ('log loss', None, 'campaigns')}                     # which models and which score decide, and where the repaired test is


def one_study(name, alpha='0.005', version='as trained'):
    """-> clear pairs {key: row}, {key: {size: (wrong, right, draws)}}. Sizes are examples; purchases for the banner views"""
    arm, score, _ = WHERE[name]
    mine = lambda r: r['arm'] == arm and r['version'] == version and (score is None or r['score'] == score)          # noqa: E731
    key = lambda r: (r['data'] if r.get('tested', r['data']) == r['data'] else f'{r["data"]} in {r["tested"]}', r.get('score') if name == 'masks' else '', r['worse'], r['better'])          # noqa: E731
    clear = {key(r): r for r in read(name, 'pairs') if mine(r) and float(r['z_blocks']) >= 3}
    counts = defaultdict(dict)
    for r in read(name, 'counts'):
        if mine(r) and r['alpha'] == alpha and key(r) in clear:
            counts[key(r)][int(float(r['events' if name == 'campaigns' else 'n']))] = tuple(int(float(r[k])) for k in ('wrong', 'right', 'draws')) + (int(r['n']),)
    return clear, counts


def is_wrong(cell):
    w, g, b = cell[:3]
    return w + g >= 5e-4 * b and w > g


def hit_pairs(name, counts):
    sizes = [1, 2, 3, 5, 7, 10] if name == 'campaigns' else SIZES
    return [k for k, t in counts.items() if any(is_wrong(t[n]) for n in sizes)]


def overview():
    """All studies from the raw tables: clear and affected pairs, shares by size, the formula, the test with borrowed cut-offs."""
    v, total = told('overview'), Counter()
    for name in WHERE:
        q, (clear, counts) = v[name], one_study(name)
        hit = hit_pairs(name, counts)
        ratio = [float(clear[k]['law_0.005'] or 'nan') / float(clear[k]['observed_0.005'] or 'nan') for k in hit]
        within = sum(.5 < x < 2 for x in ratio)
        same(f'{name}: clear and affected pairs, formula within a factor of two', [q['clear'], q['affected'], q['within']], [len(clear), len(hit), within], 0)
        sets = defaultdict(list)
        for k in clear:
            sets['' if name == 'masks' else k[0]].append([is_wrong(counts[k][n]) for n in SIZES])
        same(f'{name}: share of pairs at 10, 20 and 50, every set with one vote, largest gap (points)', max(abs(q['bad'] - 100 * np.mean([np.mean(b, axis=0) for b in sets.values()], axis=0))), 0., 1e-6)
        total.update(clear=len(clear), affected=len(hit), within=within)
        if name in ('census', 'tables') or 'again_affected' in q and q['again_clear']:
            c2, t2 = one_study(name, version='recalibrated')
            same(f'{name}: the same after recalibration', [q['again_clear'], q['again_affected']], [len(c2), len(hit_pairs(name, t2))], 0)
        home = WHERE[name][2]
        if home and 'repair' in q:
            wrong, hits = defaultdict(list), set(hit)
            for r in read(home, 'tests'):
                k = (r['data'] if r.get('tested', r['data']) == r['data'] else f'{r["data"]} in {r["tested"]}', '', r['worse'], r['better'])
                if r['alpha'] == '0.05' and (r['arm'], r['version']) == (WHERE[name][0], 'as trained') and k in hits and r['test'] in ('t-test', 'borrowed shape'):
                    n = int(float(r['events' if name == 'campaigns' else 'n']))
                    if n in SIZES:
                        wrong[r['test'], n].append([100 * float(r['wrong']) / float(r['draws']), 100 * float(r['right']) / float(r['draws'])])
            gap = max(abs(q['repair'][t][side][SIZES.index(n)] - np.mean(x, axis=0)[i]) for (t, n), x in wrong.items() for i, side in enumerate(('wrong', 'right')))
            same(f'{name}: wrong and right winners with both tests over {len(hits)} affected pairs, largest gap (points)', gap if len(wrong) == 6 else 99., 0., 1e-3)
    studies = [k for k in v if k != 'sizes']
    same('all studies: clear, affected, within a factor of two', [sum(v[k][c] for k in studies) for c in ('clear', 'affected', 'within')], [total[c] for c in ('clear', 'affected', 'within')], 0)


def mistaken_again(r, kept={}):                                                                             # noqa: B006
    """How often the worse model of one pair is mistaken, for the four studies that `mistakes` leaves out, from the stored answers"""
    study, a, b = r['study'], r['worse'], r['better']
    where = stored(study if study == 'forecasters' else r['data'])
    z = kept.setdefault(where, {k: v for k, v in np.load(where).items()})
    names = [str(m) for m in z['names']]
    if study == 'shift':
        p, y = z[f'{r["tested"]}|log loss'][:, names.index(a)].astype(float), z[f'y_{r["tested"]}']
        return float(((p < .5) & (y == 1) | (1 - p < .5) & (y == 0)).mean())
    if study == 'photos-hard':
        return float(z['wrong'][~z['calibration']][:, names.index(a)].mean())
    if study == 'questions':
        return float(forecasts_again(study, r['data'])[2][:, names.index(a)].mean())
    i, j = sorted((names.index(a), names.index(b)))
    seen, rows = set(), []
    for k, (p, q, event) in enumerate(zip(z['p'][:, i], z['p'][:, j], z['event'])):                         # an event that is asked again counts once
        if p == p and q == q and event not in seen:
            seen.add(event)
            rows.append(k)
    rows = [rows[k] for k in np.random.default_rng([3, i, j]).permutation(len(rows))[round(len(rows) / 4):]]
    return sum((z['p'][k, names.index(a)] >= .5) != (z['y'][k] == 1) and z['p'][k, names.index(a)] != .5 for k in rows) / len(rows)


def sizes():
    """Computed against observed sizes of all demanding pairs, and the middle sizes of every study, from the raw tables"""
    v, got = told('sizes'), defaultdict(list)
    middle = json.loads((RESULTS / 'figures/sizes.json').read_text())
    gap = 0.
    for name in WHERE:
        clear, counts = one_study(name)
        rows, away = [clear[k] for k in hit_pairs(name, counts)], 'away' if name == 'shift' else 'home'
        for column in ('law', 'planned'):
            if column == 'planned' and name.startswith('flu'):                                                          # the archives hold scores of weeks, no calibration examples
                continue
            q = [float(r[f'{column}_0.005'] or 'nan') / float(r['observed_0.005']) for r in rows]
            got[f'{column} {away}'] += q
            same(f'{name}: {column}, pairs and those within a factor of two', [v['studies'][name]['pairs'], v['studies'][name][column]], [len(q), sum(.5 < x < 2 for x in q)], 0)
        for a in ('0.005', '0.05'):
            x = sorted(float(r[f'observed_{a}']) for r in rows if r[f'observed_{a}'])
            at = lambda q: x[int(q * (len(x) - 1))] + (q * (len(x) - 1) % 1) * (x[min(int(q * (len(x) - 1)) + 1, len(x) - 1)] - x[int(q * (len(x) - 1))])          # noqa: E731,B023
            gap = max(gap, *(abs(m / at(q) - 1) for m, q in zip(middle[name][a], (.1, .5, .9) if len(rows) >= 10 else (0, .5, 1))))
    for k, q in got.items():
        same(f'all studies, {k}: pairs, within a factor of two, without a size', [v[k]['pairs'], v[k]['within'], v[k]['without']], [len(q), sum(.5 < x < 2 for x in q), sum(x != x for x in q)], 0)
    same('table of safe sizes: middle and ends of every study, largest relative gap', gap, 0., 1e-5)
    with (RESULTS / 'figures/mistaken.csv').open() as h:
        four = [(r, mistaken_again(r)) for r in csv.DictReader(h)]
    same('four further studies: mistakes of the worse model, largest gap (points)', 100 * max(abs(float(r['mistakes']) - w) for r, w in four), 0., 1e-4)
    gap = 0.
    for name in ('shift', 'questions', 'photos-hard', 'forecasters'):
        clear, counts = one_study(name)
        rate = {(r['data'] if r['tested'] == r['data'] else f'{r["data"]} in {r["tested"]}', r['worse'], r['better']): w for r, w in four if r['study'] == name}
        x = np.array([float(clear[k]['observed_0.005'] or 'nan') * rate[k[0], k[2], k[3]] for k in hit_pairs(name, counts)])
        gap = max(gap, *(abs(m / np.nanquantile(x, q) - 1) for m, q in zip(middle[name]['mistakes 0.005'], (.1, .5, .9) if len(x) >= 10 else (0, .5, 1))))
    same('four further studies: safe sizes in mistakes, middle and ends, largest relative gap', gap, 0., 1e-5)


def beyond():
    """The share of wrong winners at multiples of the safe size, by plain interpolation in the raw counts of every affected pair"""
    v = told('beyond')
    for alpha, q in v.items():
        got = {m: [] for m in (1.5, 2, 3, 5, 10, 20)}
        for name in WHERE:
            clear, first = one_study(name)
            counts = one_study(name, alpha)[1]
            for k in hit_pairs(name, first):
                safe = float(clear[k][f'observed_{alpha}'] or 'nan')
                cells = sorted((c[3], 100 * c[0] / max(c[0] + c[1], 1), 100 * c[1] / c[2]) for c in counts[k].values())
                for m, out in got.items():
                    if m * safe <= cells[-1][0]:
                        z = next(i for i, c in enumerate(cells) if c[0] >= m * safe)
                        (a, *u), (b, *w) = cells[z - 1], cells[z]
                        part = math.log(m * safe / a) / math.log(b / a)
                        out.append([x + part * (y - x) for x, y in zip(u, w)])
        for side in (0, 1):
            words = ('wrong', 'right')[side]
            middle = [float(np.median([x[side] for x in got[m]])) for m in got]
            same(f'p < {alpha}: {words} winners at 1.5, 2, 3, 5, 10 and 20 times the safe size, middle pair, largest gap (points)', max(abs(q[words][f'{m:g}'][1] - x) for m, x in zip(got, middle)), 0., 1.)
            high = [float(np.percentile([x[side] for x in got[m]], 90)) for m in got]
            same('   and the pair at 90 %', max(abs(q[words][f'{m:g}'][2] - x) for m, x in zip(got, high)), 0., 1.5)


def rare_limit(ratio, alpha, grid=np.geomspace(.5, 300, 9001), k=np.arange(1, 700)):
    """Last expected number of mistakes at which a Poisson count of them names the worse model more often than the better one: a fine grid, then halving"""
    c = stats.norm.ppf(1 - alpha / 2)

    def gap(m):
        t, f = (k - m / ratio) / np.sqrt(k), np.exp(k * np.log(m) - m - special.gammaln(k + 1))
        return np.exp(-m)[..., 0] + np.where(t < -c, f, 0).sum(-1) - np.where(t > c, f, 0).sum(-1)
    z = np.flatnonzero(gap(grid[:, None]) > 0)[-1]
    a, b = grid[z], grid[z + 1]
    while b - a > 1e-10 * a:
        m = (a + b) / 2
        a, b = (m, b) if gap(np.array([m])) > 0 else (a, m)
    return float(a)


def mistakes():
    v = told('mistakes')
    lo, hi = v['band']
    same('half and twice ln(2/.005)', [round(lo, 6), round(hi, 6)], [round(math.log(400) / 2, 6), round(2 * math.log(400), 6)], 0)
    for study, q in v['studies'].items():
        if study not in ('failures', 'census', 'tables', 'photos', 'chat'):
            continue
        clear, table = mostly_wrong([study], {'photos': 'image classifiers', 'chat': 'language models'}.get(study, 'log loss'), 'as trained')
        rate, jobs, hit, left, rest = {}, [], [], 0, []
        for data in sorted({k[0] for k in clear}):
            names, L, W = forecasts_again(study, data)
            SHAPE[study, data], NAMES[data] = (L, W), names
            for k in (k for k in clear if k[0] == data):
                rate[k] = float(W[:, names.index(k[1])].mean())
                left += any(b and n * rate[k] >= v['safe'] for n, b in table[k].items())
                if any(table[k].get(n) for n in SIZES):
                    hit.append(k)
                    jobs.append(((study, data), names.index(k[1]), names.index(k[2]), len(jobs), 20_000))
                else:
                    rest.append(((study, data), names.index(k[1]), names.index(k[2]), 10_000 + len(rest), 4_000))
        same(f'{study}: clear and affected pairs, still wrong after {v["safe"]} mistakes', [q['clear'], q['affected'], q['left']], [len(clear), len(hit), left], 0)
        size = {a: np.array([float(clear[k][f'observed_{a}'] or 'nan') for k in hit]) for a in ('0.005', '0.05')}
        e = np.array([rate[k] for k in hit])
        same(f'{study}: middle last wrong size in mistakes and in examples, largest gap', max(*(abs(q['middle'][a] - np.median(size[a] * e)) for a in size), abs(q['middle_examples'] - np.median(size['0.005']))), 0., .01)
        lost, ahead = [], []
        for data, _, worse, better in ((k[0], '', k[1], k[2]) for k in hit):                                                # one ratio: lost on mistakes, for one won on all other examples
            names, (L, W) = NAMES[data], SHAPE[study, data]
            d, err = L[:, names.index(worse)] - L[:, names.index(better)], W[:, names.index(worse)]
            lost.append(d[err].sum() / -d[~err].sum() if d[~err].sum() < 0 else math.nan)
            ahead.append(100 * np.count_nonzero(d[err] < 0) / np.count_nonzero(err))
        same(f'{study}: mistakes on which the worse model is still ahead (%), lowest, middle, highest pair, largest gap', max(abs(a - b) for a, b in zip(v['ratio']['ahead'][study], np.quantile(ahead, [0, .5, 1]))), 0., .01)
        has = [i for i, x in enumerate(lost) if x == x and x > 1.02]
        with multiprocessing.get_context('fork').Pool(min(8, len(os.sched_getaffinity(0)))) as pool:
            for a in size:
                theory = pool.starmap(rare_limit, [(lost[i], float(a)) for i in has], chunksize=4)
                x = np.array(theory) / (size[a] * e)[has]
                same(f'{study}: pairs with a ratio, limit within a factor of two, p < {a}', [v['ratio'][a][study]['ratio'], v['ratio'][a][study]['within']], [len(has), int(((x > .5) & (x < 2)).sum())], 0)
        f = np.isfinite(size['0.005'])
        same(f'{study}: affected pairs between {lo:.0f} and {hi:.0f} mistakes (%)', q['inside'], 100 * np.mean(((size['0.005'] * e)[f] >= lo) & ((size['0.005'] * e)[f] <= hi)), .1)
        with multiprocessing.get_context('fork').Pool(min(8, len(os.sched_getaffinity(0)))) as pool:
            got = 100 * np.mean(pool.map(asked_again, jobs, chunksize=4), axis=0)                                             # size, mistakes asked, wrong or right
            others = 100 * np.mean(pool.map(asked_again, rest, chunksize=16), axis=0)
        every = (len(jobs) * got + len(rest) * others) / (len(jobs) + len(rest))
        same(f'{study}: wrong winners when 0 to 5 mistakes are asked, worst size, largest gap (points)', max(abs(q['wrong'][str(m)] - got[:, m, 0].max()) for m in range(6)), 0., .25)
        same(f'{study}: right winners kept (%), largest gap', max(abs(q['kept'][str(n)] - 100 * got[i, v['asked'], 1] / got[i, 0, 1]) for i, n in enumerate((10, 20, 50))), 0., 4.)
        same(f'{study}: the same over all clear pairs (%), largest gap', max(abs(q['kept_all'][str(n)] - 100 * every[i, v['asked'], 1] / every[i, 0, 1]) for i, n in enumerate((10, 20, 50))), 0., 1.)
        SHAPE.clear()


def study_again(folder, data):
    return 'failures' if folder == 'failures' else 'shift' if ' in ' in data else data if data in ('chat', 'questions', 'forecasters', 'campaigns') else 'census' if re.search('-(ca|ny|tx)$', data) else 'photos' if data.startswith('photos') else 'tables'


def raw(kind):
    """The rows of one kind of table, the earlier studies and the failure records, with the study of each"""
    for folder, start in ((kind, '*.csv'), ('failures', f'*.{kind}.csv')):
        for f in sorted((RESULTS / folder).glob(start)):
            with f.open() as h:
                for r in csv.DictReader(h):
                    yield study_again(folder, r['data']), r


def rate_again(x, err):
    """I of the bound exp(-k I): the best t of a fine grid, for x = loss of the worse model minus loss of the better one and its mistakes"""
    def value(t):
        e = np.exp(-np.outer(t, x))
        a, b = e[:, err].sum(1) / len(x), e[:, ~err].sum(1) / len(x)
        return np.where(b < 1, -np.log(np.where(b < 1, a / np.maximum(1 - b, 1e-300), 1.)), -np.inf)
    t = np.geomspace(1e-4, 50, 400)
    for _ in range(4):
        i = int(np.argmax(value(t)))
        t = np.linspace(t[max(i - 1, 0)], t[min(i + 1, len(t) - 1)], 60)
    return float(value(t).max())


def table_again(name):
    """-> columns of a failure table and which units failed"""
    with np.load(TABLES / f'{name.replace(" ", "-")}.npz') as z:
        return {str(n): z['X'][:, k] for k, n in enumerate(z['names'])}, z['y'].astype(bool)


def objects():
    """Rates from the raw tables; the comparison in the order shown; the two chances drawn again from the bridges"""
    v = told('objects')
    for name in ('bridges Texas', 'water Uganda', 'roads Great Britain'):
        _, y = table_again(name)
        same(f'{name}: units, one failure in', [v[name]['units'], round(v[name]['one_in'], 9)], [len(y), round(len(y) / int(y.sum()), 9)], 0)
    raw_ = TABLES.parent / 'raw'
    with (raw_ / 'drives-first-day.csv').open() as h:
        fleet = {r['serial_number'] for r in csv.DictReader(h)}
    failed = [s for day in json.loads((raw_ / 'drives-failed.json').read_text()).values() for s in day]
    same('hard drives: failed, fleet', [v['drives']['failed'], v['drives']['fleet']], [sum(s in fleet for s in failed), len(fleet)], 0)
    c = v['comparison']
    names, L, _ = forecasts_again('failures', 'bridges Texas')
    x = L[:, names.index('neural net')] - L[:, names.index('logistic regression')]
    with np.load(stored('bridges Texas')) as z:
        y = z['y_held'] == 1

    def ends(seed):
        o = np.random.default_rng(seed).permutation(len(y))
        end = [i for i, k in enumerate(o) if y[k]][9] + 1
        return end, int(y[o[:200]].sum()), math.fsum(x[o[:200]]), math.fsum(x[o[:end]])
    end, poor, early, late = ends(c['seed'])
    same('bridges to the tenth poor one, poor ones among the first 200', [c['bridges'], c['poor_at_stop']], [end, poor], 0)
    same('the neural net leads after 200 bridges, logistic regression at the tenth poor bridge', [True, True], [early < 0, late > 0], 0)
    before = [ends(s) for s in range(c['seed'])]
    same('orders before this one in which the leader changes after more than 500 bridges', 0, sum(e > 500 and a < 0 < b for e, _, a, b in before), 0)
    rng = np.random.default_rng(12)
    m = rng.integers(0, len(y), (20_000, 200))
    same('neural net ahead after 200 bridges, drawn again (points)', 100 * c['wrong_after_units'], 100 * float((x[m].sum(1) < 0).mean()), 2.)
    n, hit, fine = rng.negative_binomial(10, y.mean(), 20_000), x[y], x[~y]
    s = np.array([fine[rng.integers(0, len(fine), k)].sum() for k in n]) + hit[rng.integers(0, len(hit), (20_000, 10))].sum(1)
    same('neural net ahead at the tenth poor bridge, drawn again (points)', 100 * c['wrong_at_failures'], 100 * float((s < 0).mean()), 1.)


def causes():
    """Two models on every sound and every poor bridge; promise and truth of nine models by the entropy of their chances"""
    v, two = told('causes'), ('neural net', 'logistic regression')
    with np.load(stored('bridges Texas')) as z:
        names, y, p = [str(m) for m in z['names']], z['y_held'] == 1, z['held|log loss'].astype(float)
    q = np.clip(p, .001, .999)
    a, b = (q[:, names.index(m)] for m in two)
    raw_a, raw_b = (p[:, names.index(m)] for m in two)
    for word, k in (('sound', ~y), ('poor', y)):
        gap = np.log(b[k] / a[k]) if word == 'poor' else np.log((1 - b[k]) / (1 - a[k]))
        same(f'{word} bridges: mean gap', v['bridges'][word]['gap'], float(gap.mean()), 1e-6)
        same(f'{word} bridges: net ahead, net gives the smaller chance (%)', [round(v['bridges'][word][w], 6) for w in ('ahead', 'surer')], [round(100 * float((gap < 0).mean()), 6), round(100 * float((raw_a[k] < raw_b[k]).mean()), 6)], 0)
        same(f'{word} bridges: middle chances (%)', [round(t, 6) for t in v['bridges'][word]['median']], [round(100 * float(np.median(t[k])), 6) for t in (raw_a, raw_b)], 0)
    off = [max(abs(e - float(stats.bernoulli(q[:, names.index(m)]).entropy().mean())), abs(r - float(-np.log(np.where(y, q[:, names.index(m)], 1 - q[:, names.index(m)])).mean()))) for m, (e, r) in v['promise'].items()]
    same('nine models: promised and real log loss, largest gap', max(off), 0., 1e-6)
    same('models', len(v['promise']), len(names), 0)


def outlines():
    """Distances measured again from the outlines drawn, point by point, and the places of the photographs in the order of all"""
    v = told('outlines')['lesions']
    z = np.load(HOME / 'store/outlines.npz')
    photo, split = [str(k) for k in z['photo']], np.load(SKIN / 'split.npz')
    a, b = (np.load(SKIN / f'MobileNetV2 {d}.npz') for d in ('U-Net', 'DeepLabV3+'))
    judge = split['part'][split['part'] > 0] == 2
    ids = [str(k) for k in a['photo']]
    gap = np.sort((a['distance'] - b['distance'])[judge])

    def edge(m):
        m = np.pad(m, 1)
        inner = m[1:-1, 1:-1] & m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:]
        return np.argwhere(m[1:-1, 1:-1] & ~inner)

    def between(m, t):
        from scipy.spatial import cKDTree
        p, q = edge(m), edge(t)
        return max(float(np.quantile(cKDTree(q).query(p)[0], .95)), float(np.quantile(cKDTree(p).query(q)[0], .95)))
    off, kept, place = [], [], []
    for r in v:
        i, k = photo.index(r['photo']), ids.index(r['photo'])
        t = np.unpackbits(z['truth'][i]).reshape(450, 600).astype(bool)
        off += [abs(between(np.unpackbits(z[f'mask {d}'][i]).reshape(450, 600).astype(bool), t) - far) for d, far in zip(('U-Net', 'DeepLabV3+'), r['far'])]
        kept += [abs(float(a['distance'][k]) - r['kept'][0]), abs(float(b['distance'][k]) - r['kept'][1])]
        d = float(a['distance'][k] - b['distance'][k])
        lo, hi = np.searchsorted(gap, [d, d + 1e-6])
        place.append(lo / len(gap) - 1e-3 <= r['place'] <= hi / len(gap) + 1e-3 and bool(judge[k]))
    same('distances of the outlines drawn, measured again, largest gap (pixels)', max(off), 0., .75)
    same('distances kept, largest gap (pixels)', max(kept), 0., 1e-4)
    same('places in the order of all photographs', len(v), sum(place), 0)


def plans():
    """Wrong leaders from the raw tables; the exponent of the bound on a grid; the chances behind it and two plans drawn with NumPy"""
    v, cells = told('plans'), defaultdict(list)
    for study, r in raw('rarer'):
        if r['same_order'] == 'True':
            for c in ('units_200', 'failures_10'):
                cells[f'{c} {study}', r['data'], f"{float(r['rate']):g}"].append(100 * float(r[c]))
    quoted = {(k, d, q): x for k, g in v['leaders'].items() for d, m in g.items() for q, x in m.items()}
    same('wrong leaders after 200 units and at the tenth failure: values', len(quoted), sum(k[0] in v['leaders'] for k in cells), 0)
    same('   largest gap (points)', max(abs(x - np.mean(cells[k])) for k, x in quoted.items()), 0., 1e-6)
    own = defaultdict(list)
    for study, r in raw('rarer'):
        if study == 'failures' and r['same_order'] == 'True' and abs(float(r['rate']) - float(r['own'])) < 1e-9:
            own[r['data']].append([100 * float(r[c]) for c in ('units_200', 'failures_10', 'failures_30')] + [1 / float(r['own'])])
    same('eleven records at their own rates: tables, pairs', [len(v['records']), sum(q['pairs'] for q in v['records'].values())], [len(own), sum(map(len, own.values()))], 0)
    same('   wrong leaders and units for one failure, largest gap', max(abs(q[c] - np.mean([t[i] for t in own[d]])) for d, q in v['records'].items() for i, c in enumerate(('units', 'ten', 'thirty', 'one_in'))), 0., 1e-6)
    ks, some, count, above = (1, 2, 3, 5, 10, 20, 30), [], 0, 0
    for study, r in raw('ahead'):
        top = [math.exp(-k * float(r['exponent'] or 'nan')) for k in ks]
        ever = [float(r[f'ever_{k}']) for k in ks]
        count, above = count + len(ks), above + sum(a > b for a, b in zip(ever, top))
        if study in ('failures', 'census', 'tables') and .05 < float(r['mistakes_worse']):
            some.append((study, r))
    same('comparisons with the bound, chances above it', [v['comparisons'], v['above']], [count, above], 0)
    rng, gap = np.random.default_rng(4), []
    for i in rng.permutation(len(some))[:36]:
        study, r = some[i]
        names, L, W = forecasts_again(study, r['data'])
        a, b = names.index(r['worse']), names.index(r['better'])
        gap.append(abs(rate_again(L[:, a] - L[:, b], W[:, a]) - float(r['exponent'])))
    same('exponent of the bound, 36 pairs at random, largest gap', max(gap), 0., 2e-4)
    off = []
    for i in rng.permutation([k for k, (_, r) in enumerate(some) if float(r['mistakes_better']) > .15 and float(r['leads_10']) > .03])[:4]:                 # one unit after the other until the leader has made thirty mistakes, 200 units at least
        study, r = some[i]
        names, L, W = forecasts_again(study, r['data'])
        a, b = names.index(r['worse']), names.index(r['better'])
        m = rng.integers(0, len(L), (3000, 1200))
        s = np.cumsum(L[m, a] - L[m, b], 1)
        u, w = np.cumsum(W[m, a], 1), np.cumsum(W[m, b], 1)
        lead, n = np.where(s > 0, w, u), np.arange(m.shape[1])
        end = np.maximum(np.argmax(lead >= 30, 1), 199)[:, None]
        off += [abs(float(((s < 0) & (u >= k) & (n <= end)).any(1).mean()) - float(r[f'ever_{k}'])) for k in (1, 3, 10)]
        off += [abs(float((s[np.arange(len(s)), np.argmax(lead >= k, 1)] < 0).mean()) - float(r[f'leads_{k}'])) for k in (1, 3, 10)]
    same('worse model ever ahead after its k-th mistake, and leading at the k-th mistake of the leader, four pairs drawn again, largest gap', max(off), 0., .05)
    off, rare = [], [(s, r) for s, r in raw('rarer') if s in ('failures', 'census') and abs(float(r['rate']) - .01) < 1e-9 and float(r['own']) > .05]
    for i in rng.permutation(len(rare))[:4]:                                                              # the forecasts corrected by the odds, failures drawn with a chance of one in a hundred
        study, r = rare[i]
        with np.load(stored(r['data'])) as z:
            names, y = [str(m) for m in z['names']], z['y_held']
            p = z['held|log loss'][:, [names.index(r['worse']), names.index(r['better'])]].astype(float)
        old = float(y.mean())
        odds = p / (1 - p) * (.01 / .99) / (old / (1 - old))
        p = np.clip(odds / (1 + odds), .001, .999)
        x = np.where(y[:, None] == 1, -np.log(p), -np.log(1 - p)) @ [1, -1]
        hit, fine = x[y == 1], x[y == 0]
        fails = rng.random((20_000, 200)) < .01
        s = np.where(fails, hit[rng.integers(0, len(hit), fails.shape)], fine[rng.integers(0, len(fine), fails.shape)]).sum(1)
        off.append(abs(float((s < 0).mean()) - float(r['units_200'])))
        good = rng.negative_binomial(10, .01, 4000)
        s = np.array([fine[rng.integers(0, len(fine), g)].sum() for g in good]) + hit[rng.integers(0, len(hit), (4000, 10))].sum(1)
        off.append(abs(float((s < 0).mean()) - float(r['failures_10'])))
    same('failures at one in a hundred units: worse model ahead after 200 units and at the tenth failure, four pairs drawn again, largest gap', max(off), 0., .035)


def tie_again(job):
    """One pair with yes-or-no outcomes: shares of test sets of n units in which the lead lies in the outer 2.5 % of its distribution under the mixture that makes both models equal"""
    a, b, y, n, sets, seed = job
    rng, wrong, right = np.random.default_rng(seed), 0, 0
    for _ in range(sets):
        i = rng.integers(0, len(y), n)
        A, B, d1, d0 = np.log(a[i] / (1 - a[i])), np.log(b[i] / (1 - b[i])), np.log(b[i] / a[i]), np.log((1 - b[i]) / (1 - a[i]))
        gap = lambda w: float(np.sum(d0 + (d1 - d0) / (1 + np.exp(-w * A - (1 - w) * B))))                          # noqa: E731,B023      expected lead of the better model when labels follow the mixture
        w = optimize.brentq(gap, 0, 1) if gap(0) > 0 > gap(1) else 0. if gap(0) <= 0 else 1.
        p = 1 / (1 + np.exp(-w * A - (1 - w) * B))
        null = np.where(rng.random((399, n)) < p, d1, d0).sum(1)
        lead = np.where(y[i] == 1, d1, d0).sum()
        wrong += (np.sum(null <= lead + 1e-9) + 1) / 400 <= .025
        right += (np.sum(null >= lead - 1e-9) + 1) / 400 <= .025
    return 100 * wrong / sets, 100 * right / sets


def ties():
    """The test with cut-offs from the forecasts alone: the means of its verdicts from the raw tables, and twelve cells drawn again with other code"""
    verdicts = {n: json.loads(p.read_text()) for n in ('ties', 'failures') if (p := RESULTS / 'verdicts' / f'{n}.json').exists()}
    quoted = {s: {t: (verdicts['ties']['wrong'][s][t], verdicts['ties']['right'][s][t]) for t in ('tie', 't-test', 'borrowed shape')} for s in verdicts['ties']['wrong']}
    if 'failures' in verdicts:
        quoted['failures'] = {t: (q['wrong'], q['right']) for t, q in verdicts['failures']['tests'].items()}
    hit = {}
    for study in quoted:
        hit[study] = {(d, w, b) for d, _, w, b in hit_pairs(study, one_study(study)[1])}
    cells, every = defaultdict(list), []
    for study, r in raw('ties'):
        if float(r['alpha']) == .05 and study in quoted and r['data'] not in ('income-ca', 'income-ny', 'income-tx'):          # development data of the test
            here = (r['data'], r['worse'], r['better']) in hit[study]
            if here:
                cells[study, r['test'], int(r['size'])].append([100 * int(r[k]) / int(r['draws']) for k in ('wrong', 'right')])
            if study not in ('campaigns', 'chat', 'forecasters') and r['test'] == 'tie' and here:
                every.append((study, r))
    for study, q in quoted.items():
        gap = max(abs(q[t][side][k] - np.mean(cells[study, t, n], axis=0)[side]) for t in q for k, n in enumerate((10, 20, 50)) for side in (0, 1))
        same(f'{study}: three tests at 10, 20 and 50, demanding pairs, wrong and right, largest gap (points)', gap, 0., 1e-6)
    rng, jobs, first = np.random.default_rng(8), [], []
    for i in rng.permutation(len(every))[:12]:
        study, r = every[i]
        if study == 'shift':
            home, away = r['data'].split(' in ')
            with np.load(HOME / 'store' / f'{home}.npz') as z:
                key = next(k for k in z.files if k.startswith(away) and k.endswith('log loss')) if any(k.startswith(away) for k in z.files) else None
            if key is None:
                continue
        else:
            key = 'held|log loss'
        with np.load(stored(r['data'].split(' in ')[0])) as z:
            names = [str(m) for m in z['names']]
            y = z['y_held'] if study != 'shift' else z[next(k for k in z.files if k.startswith('y_') and away in k)]
            p = np.clip(z[key][:, [names.index(r['worse']), names.index(r['better'])]].astype(float), .001, .999)
        jobs.append((p[:, 0], p[:, 1], y, int(r['n']), 3000, len(jobs)))
        first.append([100 * int(r[k]) / int(r['draws']) for k in ('wrong', 'right')])
    with multiprocessing.get_context('fork').Pool(min(6, len(os.sched_getaffinity(0)))) as pool:
        again = pool.map(tie_again, jobs, chunksize=1)
    same(f'{len(jobs)} cells at random, drawn again: wrong and right winners, largest gap (points)', float(np.abs(np.array(first) - np.array(again)).max()), 0., 2.)


def benchmarks():
    """The chart of public test sets, from the table itself, with decimal numbers."""
    from decimal import Decimal
    v = told('benchmarks')
    with (HOME / 'figures/published/benchmarks.tsv').open() as h:
        t = list(csv.DictReader(h, delimiter='\t'))
    names = [r['name'] for r in t]
    same('test sets, no name twice, the best network never behind the second', [v['sets'], v['sets'], 0], [len(t), len(set(names)), sum(Decimal(r['best']) < Decimal(r['second']) for r in t)], 0)
    m = {r['name']: int(r['test']) * (100 - Decimal(r['second'])) / 100 for r in t}
    order = sorted(m, key=m.get)
    few = [k for k in order if m[k] < v['safe']]
    same('test sets with fewer mistakes than the safe number', {k: round(q, 2) for k, q in sorted(v['few'].items())}, {k: round(float(m[k]), 2) for k in sorted(few)}, 0)
    same('the next ones', {k: round(q, 2) for k, q in sorted(v['next'].items())}, {k: round(float(m[k]), 2) for k in sorted(order[len(few):len(few) + len(v['next'])])}, 0)
    same('middle number of mistakes', v['middle'], float(m[order[len(order) // 2]]), .01)
    same('dashed line', v['limit'], math.log(400), 1e-9)


def groups():
    """Sizes and wrong leaders from the raw tables; one table compared once more, unit by unit, with groups of fifty"""
    v, size, small, lead = told('groups'), {}, defaultdict(int), defaultdict(lambda: defaultdict(list))
    for f in sorted((RESULTS / 'groups').glob('*.sizes.csv')):
        with f.open() as h:
            for r in csv.DictReader(h):
                size[r['data'], r['worse'], r['better'], r['group']] = float(r['safe'] or 'nan')
                small[r['group']] = max(small[r['group']], int(r['smallest']))
    for m in ('10', '50'):
        pairs = [k[:3] for k, s in size.items() if k[3] == '1' and s >= small[m]]
        q = [size[(*k, m)] / size[(*k, '1')] for k in pairs]
        q = [x for x in q if x == x]
        same(f'groups of {m}: pairs, sizes', [v['sizes'][m]['pairs'], v['sizes'][m]['sizes']], [len(pairs), len(q)], 0)
        same('   smallest and largest ratio', [round(v['sizes'][m][k], 6) for k in ('least', 'most')], [round(min(q), 6), round(max(q), 6)], 0)
    for f in sorted((RESULTS / 'groups').glob('*.leaders.csv')):
        with f.open() as h:
            for r in csv.DictReader(h):
                lead[r['failure'], r['group']][r['data']].append(float(r['ahead']))
    for (k, m), g in lead.items():
        same(f'failure {k}, groups of {m}: wrong leaders', v['leaders'][k][m], float(np.mean([np.mean(x) for x in g.values()])), 1e-6)
    name, rng, off = 'bridges Ohio', np.random.default_rng(8), []
    with np.load(stored(name)) as z:
        names, y, block, p = [str(m) for m in z['names']], z['y_held'], z['block_held'], np.clip(z['held|log loss'].astype(float), .001, .999)
    where = {b: np.flatnonzero(block == b) for b in np.unique(block)}
    L = -np.log(np.where(y[:, None] == 1, p, 1 - p))
    with (RESULTS / 'groups' / 'bridges-Ohio.leaders.csv').open() as h:
        rows = [r for r in csv.DictReader(h) if r['group'] == '50' and r['failure'] == '10']
    ahead = np.zeros(len(rows))
    for _ in range(3000):
        i = np.concatenate([rng.choice(where[block[rng.integers(len(y))]], 50) for _ in range(60)])
        s = L[i[:np.flatnonzero(np.cumsum(y[i]) == 10)[0] + 1]].sum(0)
        ahead += [s[names.index(r['worse'])] < s[names.index(r['better'])] for r in rows]
    same('bridges of Ohio in groups of fifty, drawn again: largest gap at the tenth failure (points)', float(np.abs(ahead / 30 - [float(r['ahead']) for r in rows]).max()), 0., 4.)


CHECKED = 'exact wrong_winner turning_point census cause remedies moved checks language_models gallery photos overview sizes beyond mistakes plans ties benchmarks flu campaigns masks groups objects causes outlines'.split()

if __name__ == '__main__':
    for f in map(globals().get, CHECKED):
        name = f.__name__.replace('_', '-')
        if ARGS.figures and name not in ARGS.figures:
            continue
        if name != 'ties' and told(name) is None:
            print(f'{name}: not drawn yet')
            continue
        print(name)
        f()
    if ARGS.figures and (odd := set(ARGS.figures) - {k.replace('_', '-') for k in CHECKED}):
        bad.append('no such figure: ' + ', '.join(sorted(odd)))                                                          # a name that is not checked must not pass in silence
    print(f'\n{len(bad)} numbers disagree' + (': ' + '; '.join(bad) if bad else ''))
    sys.exit(bool(bad))
