"""The criteria of the census study and of the borrowed cut-offs. See CRITERIA.md."""
import numpy as np

from . import data, store
from .analyse import SMALL, share, with_cases

MOSTLY_WRONG, WITHIN, ENOUGH = 5., 2., .8          # per cent of clear pairs; factor; share of cases
NOMINAL = 2.5                                       # per cent of test sets a two-sided 5 % test may send in one direction


def _where(t):
    """When models are tested somewhere else, each place is a data set of its own."""
    away = t.tested != t.data
    return t.assign(data=np.where(away, t.data + ' in ' + t.tested, t.data)) if away.any() else t


def rule(pairs, counts, arm='log loss', version='as trained', without=None):
    """-> verdict of the two criteria and everything needed to print it. `without`: leave one model family out."""
    p, c = (_where(t[(t.arm == arm) & (t.version == version) & (t.score == 'log loss')]) for t in (pairs, counts))
    if without:
        p, c = (t[(t.worse != without) & (t.better != without)] for t in (p, c))
    k = with_cases(p, c)
    by_set = 100 * k.groupby('data')[[f'bad_{n}' for n in SMALL]].mean()
    mean = by_set.mean()
    h = k[k.case]
    ratio = h['law_0.005'] / h['observed_0.005']
    hit = (ratio > 1 / WITHIN) & (ratio < WITHIN)
    return dict(pairs=k, cases=h, by_set=by_set, mean=mean, ratio=ratio, hits=int(hit.sum()), dropped=int((p.z_blocks < 3).sum()),
                common=bool(mean.max() >= MOSTLY_WRONG), predicted=bool(len(h) and hit.mean() >= ENOUGH))


def show(name, pairs, counts, say=print):
    r = rule(pairs, counts)
    k, h, m = r['pairs'], r['cases'], r['mean']
    say(f'{name}: {k.data.nunique()} data sets, {len(k)} clear pairs of ordinary models tuned for log loss ({r["dropped"]} more were clear over rows but not over areas)\n')
    say(r['by_set'].assign(pairs=k.groupby('data').size(), cases=k.groupby('data').case.sum()).round(1).to_string(), '\n')
    say(f'1. at least {MOSTLY_WRONG:g} % of clear pairs mostly wrong at one size up to 50:  {"met" if r["common"] else "missed"}   '
        + ', '.join(f'{v:.1f} % at {c[4:]}' for c, v in m.items()))
    say(f'2. size law within a factor of {WITHIN:g} for at least {100 * ENOUGH:g} % of cases:   {"met" if r["predicted"] else "missed"}   {r["hits"]} of {len(h)}, median ratio {r["ratio"].median():.2f}')
    say('\nBeside the criteria')
    for arm in pairs.arm.unique():
        for version in pairs.version.unique():
            q = rule(pairs, counts, arm, version)
            a = q['cases']
            say(f'  {arm:9s} {version:12s} {len(q["pairs"]):4d} clear pairs, {len(a):3d} cases; mostly wrong at 10/20/50: ' + ' / '.join(f'{v:.1f}' for v in q['mean'])
                + f' %; law {q["hits"]} of {len(a)}; wrongly winning: {dict(a.worse.value_counts())}')
    say('\n  leaving one model family out (tuned for log loss, as trained):')
    for m in sorted(set(k.worse) | set(k.better)):
        q = rule(pairs, counts, without=m)
        say(f'    without {m:20s} mostly wrong at 10/20/50: ' + ' / '.join(f'{v:.1f}' for v in q['mean']) + f' %; {len(q["cases"])} cases; law {q["hits"]} of {len(q["cases"])}')
    done = set(k.data)
    if name == 'census' and done != set(data.UNUSED):
        say(f'\nINCOMPLETE: {sorted(set(data.UNUSED) - done)} missing')
    return 0 if r['common'] and r['predicted'] else 1


def remedies(tests, pairs, counts, arm='log loss', version='as trained'):
    """Wrong and right detections of every test, averaged over affected pairs and over all other clear pairs. -> table in per cent of test sets."""
    k = rule(pairs, counts, arm, version)['pairs'][['data', 'worse', 'better', 'case']]
    t = _where(tests[(tests.arm == arm) & (tests.version == version)]).merge(k, on=['data', 'worse', 'better'])
    t = t.assign(wrong=100 * t.wrong / t.draws, right=100 * t.right / t.draws, pairs=np.where(t.case, 'affected', 'other'))
    return t.groupby(['pairs', 'alpha', 'n', 'test'])[['wrong', 'right']].mean().reset_index()


def show_remedies(tests, pairs, counts, say=print):
    """The claim about borrowed shape, checked at p < .05 and 10, 20 and 50 examples. See CRITERIA.md."""
    r = remedies(tests, pairs, counts)
    q = r[(r.alpha == .05) & r.n.isin(SMALL)].pivot_table(index=['pairs', 'test'], columns='n', values=['wrong', 'right']).round(2)
    say(q.to_string(), '\n')
    a = q.loc['affected']
    safe = bool((a.loc['borrowed shape', 'wrong'] <= NOMINAL).all())
    finds = bool((a.loc['borrowed shape', 'right'] >= a.loc['t-test', 'right']).all())
    calm = bool((q.loc['other'].loc['borrowed shape', 'wrong'] <= NOMINAL).all())
    say(f'affected pairs: borrowed shape names the wrong model in at most {NOMINAL} % of test sets: {"met" if safe else "missed"}')
    say(f'affected pairs: and the right one at least as often as the t-test:              {"met" if finds else "missed"}')
    say(f'other pairs:    borrowed shape names the wrong model in at most {NOMINAL} %:            {"met" if calm else "missed"}')
    return safe and finds and calm


def mostly_wrong_by_size(counts, alpha=.005):
    """Share of clear pairs whose significant results are mostly wrong, for every size (for figures)."""
    c = counts[counts.alpha == alpha].copy()
    c['share'] = share(c)
    c['bad'] = np.where(c['share'].isna(), np.nan, c['share'] > .5)
    return c
