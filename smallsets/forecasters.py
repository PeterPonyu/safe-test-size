"""Forecasters of real events, from the files ForecastBench publishes: every probability of every entrant in every round, with the outcomes.

gather       one array of forecasts, questions x entrants, empty where an entrant did not answer
forecasters  paired t-tests between two entrants on small sets of questions that both answered
borrowed     the repaired test on the same pairs

What counts stands in CRITERIA.md. This file only reads the data and hands every pair to the counting code used everywhere else.
"""
import itertools
import json
import re
import tarfile

import numpy as np
import pandas as pd

from . import decide, more
from .analyse import clear_pairs, tables
from .losses import CLIP, SCORES, recalibrate
from .resample import SIZES, tournament

CODE = {'gather': ('forecasters',), 'forecasters': ('forecasters', 'more', 'resample', 'law', 'analyse', 'losses'), 'borrowed': ('forecasters', 'more', 'decide', 'analyse', 'losses')}
PREPARES = ('gather',)
NOT_ENTRANTS = r'always[ -_]?(0|1)|random[ -_]uniform|imputed[ -_]forecaster'                  # constants, random numbers, the filler for missing answers
MARKETS = ('kalshi', 'polymarket', 'metaculus', 'manifold', 'infer')                       # one event may be asked again in a later round
LEAST = 2000                                                                               # questions that must be left after a quarter has been used to calibrate


def singles(record):
    """The decided single questions of one file that the entrant answered itself. -> [(source, id, date, outcome, forecast)], every date of every question"""
    return [(f['source'], f['id'], f['resolution_date'][:10], int(f['resolved_to']), float(f['forecast'])) for f in record['forecasts']
            if isinstance(f['id'], str) and not f.get('direction') and f['resolved'] and not f['imputed'] and f['forecast'] is not None and f['resolved_to'] in (0, 1)]


def gather(name, archive):
    """-> forecasts (questions x entrants), outcomes, and for every question its round, source and event. A question counts at its earliest decided date;
    an entrant who did not answer for that date has no answer to it."""
    questions, entrants, left_out, parts, twice = {}, {}, set(), [], 0
    with tarfile.open(archive, 'r|gz') as tar:
        for m in tar:
            if not (m.isfile() and m.name.endswith('.json')):
                continue
            r = json.loads(tar.extractfile(m).read())
            who, day = f'{r["organization"]} / {r["model"]}', r['forecast_due_date'][:10]
            if re.search(NOT_ENTRANTS, str(r['model']), re.I):
                left_out.add(who)
                continue
            rows = singles(r)
            if rows:
                source, code, date, y, p = zip(*rows)
                q = [questions.setdefault((day, s, i), len(questions)) for s, i in zip(source, code)]
                parts.append(pd.DataFrame({'q': np.array(q, np.int32), 'who': np.int32(entrants.setdefault(who, len(entrants))), 'date': np.array([int(d.replace('-', '')) for d in date], np.int32),
                                           'y': np.array(y, np.int8), 'p': np.array(p, np.float32)}))
    t = pd.concat(parts, ignore_index=True)
    t = t[t.date == t.groupby('q').date.transform('min')]
    twice = int(t.duplicated(['q', 'who']).sum())
    t = t.drop_duplicates(['q', 'who'])
    y = t.groupby('q').y.agg(['min', 'max'])
    if (y['min'] != y['max']).any():
        raise ValueError(f'{int((y["min"] != y["max"]).sum())} questions with two outcomes on the same date')
    key = pd.DataFrame(list(questions), columns=['round', 'source', 'id'])
    order = key.sort_values(['round', 'source', 'id'], kind='stable').index.to_numpy()
    place = np.empty(len(order), int)
    place[order] = np.arange(len(order))
    P = np.full((len(order), len(entrants)), np.nan, np.float32)
    P[place[t.q.to_numpy()], t.who.to_numpy()] = t.p.to_numpy()
    key = key.loc[order].reset_index(drop=True)
    event = key.source + ' ' + key.id + np.where(key.source.isin(MARKETS), '', ' ' + key['round'])
    return (dict(names=np.array(list(entrants)), p=P, y=y['min'].loc[order].to_numpy(np.int8), round=key['round'].to_numpy('U10'), source=key.source.to_numpy('U20'), event=pd.factorize(event)[0].astype(np.int32),
                 block=pd.factorize(key['round'] + ' ' + key.source)[0].astype(np.int16)),
            {'entrants': len(entrants), 'questions': len(key), 'rounds': int(key['round'].nunique()), 'left out': sorted(left_out), 'answers given twice': twice, 'answers': len(t)})


def common(s, least=LEAST, calibrate=.25):
    """Pairs of entrants with enough questions in common. An event asked again in a later round counts once. -> [(i, j, rows)]"""
    have, out = ~np.isnan(s['p']), []
    counts = have.T.astype(np.int32) @ have.astype(np.int32)
    for i, j in itertools.combinations(range(have.shape[1]), 2):
        if counts[i, j] * (1 - calibrate) < least:
            continue
        rows = np.flatnonzero(have[:, i] & have[:, j])
        rows = rows[np.unique(s['event'][rows], return_index=True)[1]]
        if len(rows) - round(calibrate * len(rows)) >= least:
            out.append((i, j, np.sort(rows)))
    return out


def splits(s, i, j, rows, calibrate, seed):
    """-> forecasts, outcomes, blocks of the two entrants, then calibrating and held-out rows"""
    cal, held = np.split(np.random.default_rng([seed, i, j]).permutation(len(rows)), [round(calibrate * len(rows))])
    return s['p'][rows][:, [i, j]].astype(float), s['y'][rows].astype(int), s['block'][rows], cal, held


def forecasters(name, part=0, of=1, sizes=SIZES, versions=more.VERSIONS, scores=('log loss', 'Brier score'), calibrate=.25, least=LEAST, draws=None, seed=3):
    s = more.stored(name)
    names, pairs, counts, extra = [str(n) for n in s['names']], [], [], []
    s = {k: s[k] for k in s.files}
    for i, j, rows in common(s, least, calibrate)[part::of]:
        P, y, block, cal, held = splits(s, i, j, rows, calibrate, seed)
        two = [names[i], names[j]]
        fixed, slopes = recalibrate(P[cal], y[cal], P)
        for version in versions:
            for score in scores if version == 'as trained' else scores[:1]:
                L = SCORES[score](fixed if version == 'recalibrated' else P, y)
                tag = dict(data=name, tested=name, score=score, arm='forecasters', version=version)
                extra.append(tag | dict(first=two[0], second=two[1], questions=len(rows), loss_first=L[held, 0].mean(), loss_second=L[held, 1].mean(), slope_first=slopes[0], slope_second=slopes[1]))
                if not clear_pairs(L[held], two, block[held]):
                    continue
                t = tables(L[held], L[cal], two, block[held], tournament(L[held], sizes, **({'draws': lambda n: draws} if draws else {})))
                for q, keep in zip(t, (pairs, counts)):
                    keep.append(q.assign(**tag)[[*tag, *q.columns]])
    none = pd.DataFrame()
    return {'pairs': more.stack(pairs or [none]), 'counts': more.stack(counts or [none]), 'models': pd.DataFrame(extra)}


def borrowed(name, part=0, of=1, sizes=(10, 20, 50), calibrate=.25, least=LEAST, draws=200_000, seed=3, clip=CLIP):
    """The repaired test for the pairs with a clear order: cut-offs from the calibrating quarter, test sets from the rest."""
    s = more.stored(name)
    names, out = [str(n) for n in s['names']], []
    s = {k: s[k] for k in s.files}
    for i, j, rows in common(s, least, calibrate)[part::of]:
        P, y, block, cal, held = splits(s, i, j, rows, calibrate, seed)
        L = SCORES['log loss'](P, y, clip)
        for q in clear_pairs(L[held], [names[i], names[j]], block[held]):
            x, ref = (L[k, q['i']] - L[k, q['j']] for k in (held, cal))
            for n in sizes:
                for test, (W, B) in decide.judge(x, n, ref, draws=draws, slow_draws=0).items():
                    out += [dict(data=name, tested=name, arm='forecasters', version='as trained', worse=q['worse'], better=q['better'], z_blocks=q['z_blocks'],
                                 test=test, n=n, alpha=a, draws=B, wrong=W[k, 0], right=W[k, 1]) for k, a in enumerate((.05, .005))]
    return {'tests': pd.DataFrame(out)}
