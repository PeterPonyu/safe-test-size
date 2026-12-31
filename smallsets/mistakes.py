"""Count the mistakes, not the examples.

trust     for every clear pair and size: how often Student's test names the worse and the better model, if a result only counts once the model
          it favours has made at least 0, 1, 2, ... mistakes in the same test set. Needs no data beyond the test set.
verdict   the three criteria for one study (CRITERIA.md)

A mistake: the right answer was not the model's first choice; for an outcome that happens or not, it got a probability below one half.
"""
import math

import numpy as np
import pandas as pd
from numba import njit

from . import campaigns, models, more, stages
from .analyse import CLEAR_BLOCKS, clear_pairs, share, with_cases
from .losses import CLIP
from .resample import ALPHAS, cutoffs

CODE = {'trust': ('mistakes', 'more', 'campaigns', 'stages', 'analyse', 'losses', 'resample')}
LEAST = (0, 1, 2, 3, 4, 5, 6, 8, 10, 15)                       # mistakes the winner must have made
SIZES = (10, 20, 50, 100, 200)                                 # examples per test set; `campaigns.REPAIRED` for banner views
ASKED, NOMINAL, SAFE, LEFT, ENOUGH = 3, 2.5, 30, 2., 3         # the rule tested; per cent; mistakes after which it is over; per cent of the pairs still wrong; affected pairs needed for a verdict
PAIR = ['data', 'worse', 'better']


def many(n, most=200_000, work=20_000_000):
    return int(min(most, max(20_000, work // n)))


def read(name, kind):
    """-> losses and mistakes (rows x models) of the rows that stand in for the truth, names, blocks. The same rows as in the study itself."""
    if kind == 'views':
        y, campaign, _, L, *_ = campaigns.load(name)
        return L, L > math.log(2), campaigns.KINDS, campaign
    if kind == 'yes or no':
        names, _, p, _, y, block, _ = stages.probabilities(name, 'log loss', 'as trained')
        L = stages._losses(p, y, 'log loss', CLIP)
        return L, L > math.log(2), names, block
    s = more.stored(name)
    names = [str(m) for m in s['names']]
    if kind == 'photographs':
        r = ~s['calibration']
        return s['plain'][r].astype(float), s['wrong'][r], names, s['block'][r]
    z, gold = s['logp'].astype(float), s['gold'].astype(int)                                                   # questions with several answers, split as in `more.answers`
    r = np.random.default_rng(3).permutation(len(gold))[round(.25 * len(gold)):]
    L = -np.log(np.clip(more.softmax(z)[np.arange(len(gold)), :, gold], CLIP, 1 - CLIP))
    return L[r], (z.argmax(2) != gold[:, None])[r], names, s['block'][r]


@njit(cache=True)
def _count(x, a, b, n, B, crit, seed, most):
    """x: loss of the worse model minus that of the better one; a, b: their mistakes. -> [level, worse or better wins, mistakes of the winner], `most` stands for that many or more"""
    np.random.seed(seed)
    out, N = np.zeros((len(crit), 2, most + 1), np.int64), len(x)
    for _ in range(B):
        s = q = 0.
        u = v = 0
        for _ in range(n):
            i = np.random.randint(0, N)
            d = x[i]
            s += d
            q += d * d
            u += a[i]
            v += b[i]
        m = s / n
        t = m / np.sqrt(max(q / n - m * m, 1e-18) / (n - 1))
        for k in range(len(crit)):
            if t < -crit[k]:
                out[k, 0, min(u, most)] += 1
            elif t > crit[k]:
                out[k, 1, min(v, most)] += 1
    return out


def trust(name, kind, part=0, of=1, draws=None):
    L, W, names, block = read(name, kind)
    rows = []
    if kind == 'views':
        rate = campaigns.load(name)[0].mean()
        sizes = {max(5, round(e / rate)): e for e in campaigns.REPAIRED}
    else:
        sizes = {n: n for n in SIZES}
    for p in [q for q in clear_pairs(L, names, block) if q['z_blocks'] >= CLEAR_BLOCKS][part::of]:
        i, j = p['i'], p['j']
        x, a, b = np.ascontiguousarray(L[:, i] - L[:, j]), W[:, i].astype(np.int64), W[:, j].astype(np.int64)
        for n, size in sizes.items():
            B = draws or many(n)
            got = _count(x, a, b, n, B, cutoffs(n), n, LEAST[-1])
            for k, alpha in enumerate(ALPHAS):
                atleast = got[k][:, ::-1].cumsum(1)[:, ::-1]
                rows += [dict(data=name, worse=p['worse'], better=p['better'], z_blocks=p['z_blocks'], mistakes_worse=a.mean(), mistakes_better=b.mean(), size=size, n=n, alpha=alpha, draws=B,
                              least=m, wrong=int(atleast[0, m]), right=int(atleast[1, m])) for m in LEAST]
    return {'trust': pd.DataFrame(rows)}


def halves(alpha):
    """The chance of a test set without any mistake, exp(-mistakes expected), falls below the alpha / 2 that a two-sided test allows by itself at this many. Half and twice of it"""
    return math.log(2 / alpha) / 2, math.log(2 / alpha) * 2


def verdict(name, trusted, pairs, counts, say=print):
    """-> how many criteria are not met; those without enough affected pairs stay open"""
    if name == 'campaigns':
        k = campaigns.judged(pairs, counts).assign(data=name).set_index('data', append=True).reorder_levels(PAIR)
        c = counts[(counts.arm == 'log loss') & (counts.version == 'as trained')]
        sizes, unit = campaigns.REPAIRED, 'expected purchases'
    else:
        p, c = (t[(t.version == 'as trained') & (t.score == 'log loss') & ((t.arm == 'log loss') | ~t.arm.isin(models.ARMS))].assign(arm='log loss') for t in (pairs, counts))
        k = with_cases(p, c).set_index(PAIR)
        sizes, unit = (10, 20, 50), 'examples'
    t = trusted.assign(wrong=100 * trusted.wrong / trusted.draws, right=100 * trusted.right / trusted.draws)
    k['mistakes'] = t.drop_duplicates(PAIR).set_index(PAIR).mistakes_worse.reindex(k.index)
    if k.mistakes.isna().any():
        raise ValueError('some clear pairs were not tested')
    h, rules = k[k.case], []
    say(f'{len(k)} clear pairs, {len(h)} affected; the worse model is mistaken in {100 * k.mistakes.min():.3g} to {100 * k.mistakes.max():.3g} % of the examples')
    middle = {a: float((h[f'observed_{a}'] * h.mistakes).median()) for a in ALPHAS}
    ok = None if len(h) < ENOUGH else all(halves(a)[0] <= v <= halves(a)[1] for a, v in middle.items())
    rules.append((ok, '1. the middle last wrong size holds between half and twice ln(2/p) mistakes of the worse model', '; '.join(f'p < {a}: {v:.1f}, allowed {halves(a)[0]:.1f} to {halves(a)[1]:.1f}' for a, v in middle.items())))
    c = c[c.alpha == .005].join(k.mistakes, on=PAIR, how='inner')
    c = c[c.n * c.mistakes >= SAFE]
    left = c[share(c) > .5].drop_duplicates(PAIR)
    rules.append((100 * len(left) / len(k) <= LEFT if len(c) else None, f'2. once a test set holds {SAFE} mistakes of the worse model on average, at most {LEFT:g} % of the clear pairs are still mostly wrong', f'{len(left)} of {len(k)} pairs'))
    t = t.join(k.case, on=PAIR, how='inner')
    m = t[(t.alpha == .05) & t['size'].isin(sizes)].groupby(['case', 'least', 'size'])[['wrong', 'right']].mean()
    words = lambda case, least, side: '/'.join(f'{v:.2f}' for v in m.loc[case, least][side])          # noqa: E731
    if len(h):
        rules.append((None if len(h) < ENOUGH else bool((m.loc[True, ASKED].wrong <= NOMINAL).all()), f'3. t-test at p < .05, believed only if the winner made at least {ASKED} mistakes: names the worse model in at most {NOMINAL} % of the sets at every size, affected pairs',
                      f'{words(True, ASKED, "wrong")} % at ' + '/'.join(map(str, sizes)) + f' {unit}; without the condition {words(True, 0, "wrong")} %'))
    else:
        rules.append((None, '3. three mistakes of the winner', 'no affected pair'))
    for ok, what, found in rules:
        say(f'{"too few pairs" if ok is None else "met   " if ok else "missed"}  {what}:  {found}')
    say('\nBeside the criteria: names the worse / the better model (%), p < .05, at ' + '/'.join(map(str, sizes)) + f' {unit}')
    for case, who in ((True, 'affected'), (False, 'other clear pairs')):
        if case in m.index.get_level_values(0):
            for least in (0, 1, ASKED):
                say(f'  {who}, winner with at least {least} mistakes: {words(case, least, "wrong")}  /  {words(case, least, "right")}')
    return sum(ok is False for ok, *_ in rules)
