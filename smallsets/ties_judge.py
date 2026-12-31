"""The four criteria for the cut-offs from a tie (CRITERIA.md), and the check of the bound on the leader's mistakes.

python -m smallsets.ties_judge              reads results/ties and results/ahead -> results/verdicts/ties.json, and prints both
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import binom

from . import campaigns, more, store, ties
from .__main__ import decisive, gather

INCOME, LEVEL, ONE, MOST, PRICE = ('income-ca', 'income-ny', 'income-tx'), 2.5, 3.5, .95, .75
STUDIES = dict(census='census in its own state', shift='census in another state', tables='public tables', chat='chat models', forecasters='real events', campaigns='banner views')
KEY = ['data', 'worse', 'better']


def demanding():
    """-> {study: set of (data, worse, better)} of the pairs in which small samples favour the worse model, as the studies themselves decide it"""
    out = {}
    for name in ('census', 'shift', 'tables', 'chat', 'questions', 'forecasters'):
        p, c = (decisive(gather(name, t)) for t in ('pairs', 'counts'))
        if name not in ('census', 'shift', 'tables'):
            p, c = (t.assign(arm='log loss', score='log loss') for t in (p, c))
        out[name] = {tuple(r[k] for k in KEY) for _, r in more.judged(p, c)['cases'].iterrows()}
    k = campaigns.judged(*(gather('campaigns', t) for t in ('pairs', 'counts')))
    out['campaigns'] = {('campaigns', *i) for i in k.index[k.case]}
    return out


def study_of(data):
    if data in ('chat', 'questions', 'forecasters', 'campaigns'):
        return data
    if ' in ' in data:
        return 'shift'
    return 'census' if data.rsplit('-', 1)[-1] in ('ca', 'ny', 'tx') else 'tables'


def read(folder):
    files = sorted((store.RESULTS / folder).glob('*.csv'))
    return pd.concat([pd.read_csv(f) for f in files if f.stat().st_size > 2], ignore_index=True).drop_duplicates(KEY + (['test', 'size', 'alpha'] if folder == 'ties' else []))


def verdict(t, cases):
    """t: rows of ties.ties. cases: the demanding pairs of every study. -> table of studies, criteria"""
    t = t[t.alpha == .05].copy()
    t['wrong'], t['right'] = 100 * t.wrong / t.draws, 100 * t.right / t.draws
    t['study'] = t.data.map(study_of)
    t['demanding'] = [tuple(k) in cases.get(s, ()) for k, s in zip(t[KEY].itertuples(index=False, name=None), t.study)]
    use = t[t.demanding & t.study.isin(STUDIES) & ~t.data.isin(INCOME)]
    mean = use.groupby(['study', 'test', 'size'])[['wrong', 'right']].mean().unstack('size')
    many = use[use.test == 'tie'].drop_duplicates(KEY).groupby('study').size()
    held = [s for s in STUDIES if many.get(s, 0) >= 3]
    level = {s: mean.wrong.loc[s, 'tie'].tolist() for s in held}
    right = {s: {k: mean.right.loc[s, k].tolist() for k in ('tie', 't-test', 'borrowed shape')} for s in held}
    wrong = {s: {k: mean.wrong.loc[s, k].tolist() for k in ('tie', 't-test', 'borrowed shape')} for s in held}
    one = t[(t.test == 'tie') & ~t.data.isin(INCOME)].groupby(KEY).wrong.max()
    rest = t[~t.demanding & ~t.data.isin(INCOME) & (t['size'] == 50)].groupby('test').right.mean()
    out = dict(demanding_pairs={s: int(many.get(s, 0)) for s in STUDIES}, wrong=wrong, right=right, pairs=len(one), below=float((one <= ONE).mean()), worst=float(one.max()),
               others=int((~t[(t.test == 'tie') & (t['size'] == 50) & ~t.data.isin(INCOME)].demanding).sum()), power={k: float(v) for k, v in rest.items()},
               statements={'1 level': all(max(v) <= LEVEL for v in level.values()), '2 right winners': all(a >= b for v in right.values() for a, b in zip(v['tie'], v['t-test'])),
                           '3 single pairs': bool((one <= ONE).mean() >= MOST), '4 price': bool(rest['tie'] >= PRICE * rest['t-test'])})
    return t, out


def bound(a, chance=1e-3):
    """a: rows of ties.ahead. The chance that the worse model is ever ahead after its k-th mistake, against exp(-k I): broken where so many cases in the draws would have a chance below `chance`
    at the bound itself; wrong leaders at the leader's k-th mistake"""
    k, I = np.array(ties.KS), a.exponent.to_numpy(float)[:, None]
    ever, top, draws = a[[f'ever_{v}' for v in k]].to_numpy(float), np.exp(-k * I), a.draws.to_numpy()[:, None]
    seen, leads = np.rint(ever * draws), a[[f'leads_{v}' for v in k]].to_numpy(float)
    broken = (binom.sf(seen - 1, draws, np.minimum(top, 1)) < chance) & (seen > 0)
    return dict(pairs=len(a), comparisons=int(broken.size), broken=int(broken.sum()), exponent={str(q): float(np.nanquantile(I, q)) for q in (.05, .25, .5, .75, .95)}, root=float(np.nanmedian(a.root)),
                k=k.tolist(), ever=np.nanmean(ever, 0).tolist(), top=np.nanmean(top, 0).tolist(), leads=np.nanmean(leads, 0).tolist(), share=np.nanmedian(ever / top, 0).tolist())


if __name__ == '__main__':
    t, out = verdict(read('ties'), demanding())
    out['bound'] = bound(read('ahead'))
    (store.RESULTS / 'verdicts' / 'ties.json').write_text(json.dumps(out, indent=1) + '\n')
    json.dump(out, sys.stdout, indent=1)
