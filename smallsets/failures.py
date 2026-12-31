"""Failure data of five engineering fields: bridges, water points, software changes, hard drives, road collisions. The criteria are in CRITERIA.md.

python -m smallsets.failures run NAME      models, pairs, tests, the tie, the leader's mistakes, the rule of three and rarer failures for one table -> results/failures/
python -m smallsets.failures fit NAME      the models of one table alone; `run NAME STAGE ...` does single stages from the stored predictions
python -m smallsets.failures judge         the criteria, when all tables are finished

Everything is as with the public tables (`public.py`): 6,000 rows to train, 3,000 to calibrate, up to 40,000 held out; nine model families with settings by cross-validated log loss.
"""
import os
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, mistakes, models, rarer, stages, store, ties, ties_judge
from .analyse import share, with_cases
from .resample import SIZES

HOME = Path(os.environ.get('DATA_FOLDER', 'data')) / 'failures/tables'
SOURCE, OUT = [Path(__file__).parent / 'sources' / f for f in ('failures.json', 'failures-drives.json')], 'failures'
KEY = ['data', 'worse', 'better']
STAGES = ('compare', 'judge', 'trust', 'ties', 'ahead', 'rarer')
WITHIN, ENOUGH, FEW, MIDDLE, LEFT, WRONG = 2., .8, 3, (5., 25.), 2., 2.5               # factor and share of the size formula; demanding pairs needed; mistakes in the middle pair; per cent of pairs left at 30 mistakes;
                                                                                      # per cent a two-sided 5 % test may be wrong on one side
MORE, COIN, HIGH, MANY = 5., 40., 30., .8                                             # statement 3, wrong leaders in per cent: points more at the tenth failure; after 200 units on average, and in this share of the tables at least HIGH
UNITS = (*SIZES, 1792, 2560, 3584, 5120, 7168, 10240)                                 # test sets of the other studies end at 1,280 units, which hold thirteen failures at one in a hundred
TRIED = ('APSFailure', 'coverage-tx', 'income-ny', 'bank-marketing')                   # development data of the plans


def listed():
    return {t['name']: t for p in SOURCE for t in json.loads(p.read_text())['tables']}


def load(name, seed=3):
    """The table, split once at random. A missing number becomes the median of the training rows"""
    z = np.load(HOME / listed()[name]['file'], allow_pickle=False)
    X, y, block, codes = z['X'], z['y'], z['block'], z['codes'].tolist()
    p = np.random.default_rng(seed).permutation(len(y))
    with np.errstate(all='ignore'):
        middle = np.nan_to_num(np.nanmedian(X[p[:data.TRAIN]], 0))
    X = np.where(np.isfinite(X), X, middle)
    cut = np.cumsum([0, data.TRAIN, data.CALIBRATE, data.HELD])
    return data.DataSet(name, tuple(z['names'].tolist()), tuple(codes), *(data.Part(X[i], y[i], block[i]) for i in (p[a:b] for a, b in zip(cut, cut[1:]))))


def fit(name, tries=models.TRIES):
    path = stages.prediction_file(name)
    if not path.exists():
        d = load(name)
        p, chosen = models.predict(d, (), tries)
        a = dict(names=np.array(models.NAMES), y_calibrate=d.calibrate.y, y_held=d.held.y, block_held=d.held.block)
        for arm, (cal, held) in p.items():
            a[f'calibrate|{arm}'], a[f'held|{arm}'] = cal, held
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path.with_suffix('.part'), 'wb') as f:
            np.savez_compressed(f, **a)
        path.with_suffix('.part').rename(path)
        store.save_json(path.with_suffix('.json'), {'settings': chosen, 'rows': {k: len(getattr(d, k)) for k in ('train', 'calibrate', 'held')}, 'columns': len(d.features), 'share that failed': float(d.held.y.mean())})


def run(name, small=False, only=STAGES):
    """`small`: a few draws, for the test of this file. `only`: the stages to do; the stored predictions do the rest"""
    fit(name, 2 if small else models.TRIES)
    few = dict(draws=400) if small else {}
    made = {'compare': lambda: stages.compare(name, sizes=UNITS, **few), 'judge': lambda: stages.judge(name, versions=('as trained',), sizes=ties.SIZES, **(dict(draws=2000, slow_draws=50, resamples=99) if small else {})),
            'trust': lambda: mistakes.trust(name, 'yes or no', **few), 'ties': lambda: {'ties': ties.ties(name, 'yes or no', **(dict(draws=50) if small else {}))},
            'ahead': lambda: {'ahead': ties.ahead(name, 'yes or no', **(dict(draws=50) if small else {}))}, 'rarer': lambda: {'rarer': rarer.rarer(name, **(dict(draws=200, pool=500) if small else {}))}}
    folder = store.RESULTS / OUT
    folder.mkdir(parents=True, exist_ok=True)
    for stage in only:
        done = folder / f'{stage}-{name.replace(" ", "-")}.done'
        if not done.exists():
            for kind, t in made[stage]().items():
                p = folder / f'{name.replace(" ", "-")}.{kind}.csv'
                t.to_csv(p.with_suffix('.part'), index=False)
                p.with_suffix('.part').rename(p)
            done.touch()
            print(name, stage, flush=True)


def gather(kind):
    files = sorted((store.RESULTS / OUT).glob(f'*.{kind}.csv'))
    return pd.concat([pd.read_csv(f) for f in files if f.stat().st_size > 2], ignore_index=True)


# ---------------------------------------------------------------- the criteria
def cases(pairs, counts):
    """The clear pairs of the study (settings by log loss, as trained) with `case`: a small test set mostly names the worse model"""
    p, c = (t[(t.arm == 'log loss') & (t.version == 'as trained') & (t.score == 'log loss')] for t in (pairs, counts))
    return with_cases(p, c), c


def leaders(t):
    """Wrong leaders in per cent, mean over the clear pairs whose order stays the same: at the tenth failure and after 200 units, at the table's own rate and at the rarest one"""
    t = t[t.same_order.astype(bool)]
    a, b = (t[t.rate == r].groupby('data')[['failures_10', 'units_200']].mean() * 100 for r in (t.own, min(rarer.RATES)))
    return pd.DataFrame({'own rate': t.groupby('data').own.first(), 'tenth failure, own': a.failures_10, 'tenth failure, rare': b.failures_10, '200 units, own': a.units_200, '200 units, rare': b.units_200})


def plans_hold(q):
    q = q.drop([d for d in TRIED if d in q.index])
    return bool((q['tenth failure, rare'] - q['tenth failure, own']).max() <= MORE and q['200 units, rare'].mean() >= COIN and (q['200 units, rare'] >= HIGH).mean() >= MANY)


def verdict(pairs, counts, tests, tie, ahead, trusted, rare):
    k, c = cases(pairs, counts)
    h = k[k.case].copy()
    ratio = (h['law_0.005'] / h['observed_0.005']).to_numpy(float)
    rate = ahead.set_index(KEY).mistakes_worse
    at = lambda t: rate.reindex(pd.MultiIndex.from_frame(t[KEY])).to_numpy(float)                                                  # noqa: E731
    size = h['observed_0.005'].to_numpy(float) * at(h)
    c = c[(c.alpha == .005)].merge(k[KEY], on=KEY)
    left = c[(c.n * at(c) >= mistakes.SAFE) & (share(c) > .5)].drop_duplicates(KEY)
    plans = leaders(rare)
    demanding = set(map(tuple, h[KEY].to_numpy()))

    def small(t, name):
        """Mean over the demanding pairs, p < .05, at 10, 20 and 50 examples -> wrong, right"""
        t = t[(t.alpha == .05) & (t.test == name) & t.n.isin(ties.SIZES)]
        t = t[[tuple(v) in demanding for v in t[KEY].to_numpy()]]
        g = t.assign(wrong=100 * t.wrong / t.draws, right=100 * t.right / t.draws).groupby('n')[['wrong', 'right']].mean()
        return g.wrong.tolist(), g.right.tolist()
    won = {t: small(tie, t) for t in ties.TESTS}
    t = trusted[(trusted.alpha == .05) & trusted.n.isin(ties.SIZES)]
    t = t[[tuple(v) in demanding for v in t[KEY].to_numpy()]]
    three = {m: (100 * t[t.least == m].wrong / t[t.least == m].draws).groupby(t[t.least == m].n).mean().tolist() for m in (0, mistakes.ASKED)}
    b = ties_judge.bound(ahead)
    enough = len(h) >= FEW
    S = {'1 size': enough and bool(np.mean((ratio > 1 / WITHIN) & (ratio < WITHIN)) >= ENOUGH),
         '2 count': enough and bool(MIDDLE[0] <= np.median(size) <= MIDDLE[1] and 100 * len(left) / len(k) <= LEFT),
         '3 plans': plans_hold(plans),
         '4 bound': b['broken'] <= .001 * b['comparisons'],
         '5 tie': enough and bool(max(won['tie'][0]) <= WRONG and all(a >= s for a, s in zip(won['tie'][1], won['t-test'][1]))),
         '6 borrowed': enough and bool(max(won['borrowed shape'][0]) <= WRONG and all(a >= s for a, s in zip(won['borrowed shape'][1], won['t-test'][1]))),
         '7 three mistakes': enough and bool(max(three[mistakes.ASKED]) <= WRONG)}
    each = k.assign(within=np.nan)
    each.loc[h.index, 'within'] = (ratio > 1 / WITHIN) & (ratio < WITHIN)
    by = each.groupby('data').agg(clear=('case', 'size'), demanding=('case', 'sum'), within=('within', 'sum'))
    return dict(statements=S, clear=len(k), demanding=len(h), within=int(np.sum((ratio > 1 / WITHIN) & (ratio < WITHIN))), middle_mistakes=float(np.median(size)) if len(h) else None,
                middle_examples=float(np.median(h['observed_0.005'])) if len(h) else None, left=len(left), plans=plans.round(3).to_dict('index'), tests={t: dict(wrong=w, right=r) for t, (w, r) in won.items()},
                three={str(m): v for m, v in three.items()}, bound=b, tables=by.astype(int).to_dict('index'), failed={n: t['failed'] for n, t in listed().items()} if all(p.exists() for p in SOURCE) else {})


def judge():
    need = [n for n in listed() if any(not (store.RESULTS / OUT / f'{s}-{n.replace(" ", "-")}.done').exists() for s in STAGES)]
    if need:
        raise SystemExit(f'not finished: {", ".join(need)}')
    v = verdict(*(gather(k) for k in ('pairs', 'counts', 'tests', 'ties', 'ahead', 'trust', 'rarer')))
    old = pd.concat([pd.read_csv(f) for f in sorted((store.RESULTS / 'rarer').glob('*.csv'))], ignore_index=True) if (store.RESULTS / 'rarer').exists() else None
    if old is not None:
        old['study'] = old.data.map(ties_judge.study_of)
        v['3 in other studies'] = {s: dict(holds=plans_hold(leaders(g)), tables=int(g.data.nunique()), each=leaders(g).round(2).to_dict('index')) for s, g in old.groupby('study')}
    store.save_json(store.RESULTS / 'verdicts/failures.json', v)
    print(json.dumps({k: q for k, q in v.items() if k != 'bound'}, indent=1))


if __name__ == '__main__':
    what, *names = sys.argv[1:]
    dict(run=lambda: run(names[0], only=names[1:] or STAGES), fit=lambda: fit(names[0]), judge=judge)[what]()
