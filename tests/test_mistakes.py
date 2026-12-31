"""Counting the winner's mistakes: known answers on made-up data, and the three criteria."""
import math

import numpy as np
import pandas as pd
from scipy import stats

from smallsets import campaigns, mistakes, more, store
from smallsets.resample import cutoffs


def made_up(rows=60_000, rate=.1, seed=0):
    """A model that is a little ahead unless it errs, and then far behind"""
    r = np.random.default_rng(seed)
    a, b = r.random(rows) < rate, r.random(rows) < rate
    return np.where(a, 3., -.1) + .02 * r.standard_normal(rows), a.astype(np.int64), b.astype(np.int64)


def test_the_counts_agree_with_a_plain_loop_over_test_sets():
    x, a, b = made_up()
    n, B, r = 20, 60_000, np.random.default_rng(1)
    got = mistakes._count(x, a, b, n, B, cutoffs(n), 5, 15)
    i = r.integers(0, len(x), (B, n))
    v, u, w = x[i], a[i].sum(1), b[i].sum(1)
    t = v.mean(1) / (v.std(1, ddof=1) / math.sqrt(n))
    c = stats.t.ppf(.975, n - 1)
    for m in (0, 1, 2, 3, 5):
        assert abs(got[0, 0, m:].sum() / B - ((t < -c) & (u >= m)).mean()) < .012
        assert abs(got[0, 1, m:].sum() / B - ((t > c) & (w >= m)).mean()) < .012
    # without a mistake of the worse model the set always names it, and with one it no longer can
    assert abs(got[0, 0, 0] / B - .9 ** n) < .01 and got[0, 0, 1:].sum() == 0


def tables(n_star, wrong_with_three, clear=12, affected=4, error=.1):
    """Made-up results of one study with a known last wrong size and a known share of wrong winners"""
    pairs, counts, trust = [], [], []
    for k in range(clear):
        case, tag = k < affected, dict(data='made up', worse=f'w{k}', better=f'b{k}')
        pairs.append(tag | dict(score='log loss', arm='language models', version='as trained', z_blocks=9., **{f'observed_{a}': (n_star * math.log(2 / a) / math.log(400) if case else math.nan) for a in (.05, .005)}))
        for n in (10, 20, 50, 320, 1280):
            for a in (.05, .005):
                bad = case and n < n_star
                counts.append(tag | dict(score='log loss', arm='language models', version='as trained', n=n, alpha=a, draws=1000, wrong=30 if bad else 1, right=1 if bad else 30))
                for m in mistakes.LEAST:
                    trust.append(tag | dict(z_blocks=9., mistakes_worse=error, mistakes_better=error, size=n, n=n, alpha=a, draws=1000, least=m, wrong=wrong_with_three if m >= 3 else 80, right=20))
    return pd.DataFrame(trust), pd.DataFrame(pairs), pd.DataFrame(counts)


def judge(*made, name='training-stages'):
    lines = []
    bad = mistakes.verdict(name, *made, say=lines.append)
    return bad, [s.split('  ')[0] for s in lines if s.split('  ')[0] in ('met', 'missed', 'too few pairs')]


def test_each_statement_can_hold_and_fail():
    assert judge(*tables(60, 20)) == (0, ['met', 'met', 'met'])                       # 6 mistakes at the last wrong size, 2 % wrong
    assert judge(*tables(60, 26)) == (1, ['met', 'met', 'missed'])                       # 2.6 %
    assert judge(*tables(400, 20)) == (2, ['missed', 'missed', 'met'])                      # 40 mistakes, and a third of the pairs still wrong at 320 examples
    assert judge(*tables(60, 20, affected=2)) == (0, ['too few pairs', 'met', 'too few pairs'])
    assert judge(*tables(60, 20, affected=0)) == (0, ['too few pairs', 'met', 'too few pairs'])


def test_half_and_twice():
    assert [round(v, 2) for a in (.005, .05) for v in mistakes.halves(a)] == [3., 11.98, 1.84, 7.38]


def judged(name, base, trusted):
    lines = []
    bad = mistakes.verdict(name, trusted, base['pairs'], base['counts'], say=lines.append)
    text = '\n'.join(lines)
    assert sum(s.startswith(('met', 'missed', 'too few pairs')) for s in lines) == 3 and bad == sum(s.startswith('missed') for s in lines), text
    return text


def test_the_whole_path_with_banner_views(tmp_path, monkeypatch):
    """Ten made-up models of rare purchases in the layout of the real store; three of them are too sure."""
    monkeypatch.setattr(store, 'PREDICTIONS', tmp_path)
    r, n = np.random.default_rng(0), 150_000
    z = r.normal(0, 1.1, n)
    odds = z - 3.7
    y, day = (r.random(n) < 1 / (1 + np.exp(-odds))).astype(np.int8), np.sort(r.integers(0, 31, n))
    np.savez(tmp_path / 'campaigns.npz', day=day, y=y, campaign=r.integers(0, 40, n))
    for k in range(10):
        a, noise = (1.9, 1.7, 1.5)[k] if k < 3 else 1., .06 * k * r.standard_normal(n)
        p = 1 / (1 + np.exp(-(a * (odds + noise + 3) - 3 - .5 * (a - 1))))
        np.savez(tmp_path / f'campaigns-{k:02d}.npz', **{f'{part}|{arm}': p[np.isin(day, days)] for part, days in (('calibrate', campaigns.CALIBRATE), ('held', campaigns.HELD)) for arm in campaigns.ARMS})
    base = campaigns.ad_compare('campaigns', 'log loss', 'as trained', draws=3000)
    parts = pd.concat([mistakes.trust('campaigns', 'views', part=k, of=2, draws=3000)['trust'] for k in range(2)], ignore_index=True)
    clear = base['pairs'][base['pairs'].z_blocks >= 3]
    assert len(parts) == len(clear) * len(campaigns.REPAIRED) * 2 * len(mistakes.LEAST) and set(parts['size']) == set(campaigns.REPAIRED)
    assert parts.mistakes_worse.between(.9 * y.mean(), 1.5 * y.mean()).all()                                    # nearly every mistake is a purchase
    both = parts[parts.least == 0].merge(base['counts'], left_on=['worse', 'better', 'size', 'alpha'], right_on=['worse', 'better', 'events', 'alpha'])
    assert abs(both.wrong_x / both.draws_x - both.wrong_y / both.draws_y).max() < .045                           # without the condition: the same test as in the study itself
    assert 'expected purchases' in judged('campaigns', base, parts)


def test_the_whole_path_with_questions(tmp_path, monkeypatch):
    """Stages of training: the last ones know as much as the first and are too sure."""
    monkeypatch.setattr(store, 'PREDICTIONS', tmp_path)
    r, n = np.random.default_rng(1), 14_000
    z = r.normal(0, 1.1, (n, 4))
    gold = ((np.exp(z) / np.exp(z).sum(1, keepdims=True)).cumsum(1) < r.random((n, 1))).sum(1)
    np.savez(tmp_path / 'stages.npz', names=np.array(['base', 'SFT', 'DPO', 'final']), logp=np.stack([a * z + r.normal(0, s, z.shape) for a, s in ((1, .02), (1.7, .05), (1.9, .05), (2.1, .1))], 1).astype(np.float32),
             gold=gold.astype(np.int8), block=(np.arange(n) % 57).astype(np.int16), subjects=np.array([f's{k}' for k in range(57)]))
    base = more.answers('stages', sizes=(10, 20, 50, 112, 224, 448), draws=8000)
    t = mistakes.trust('stages', 'questions', draws=8000)['trust']
    p = base['pairs'][(base['pairs'].version == 'as trained') & (base['pairs'].z_blocks >= 3)]
    assert set(zip(t.worse, t.better)) == set(zip(p.worse, p.better)) and len(p) == 6
    both = t[t.least == 0].merge(base['counts'][base['counts'].version == 'as trained'], on=['worse', 'better', 'n', 'alpha'])
    assert len(both) == 6 * 3 * 2 and abs(both.wrong_x / both.draws_x - both.wrong_y / both.draws_y).max() < .03
    assert 'examples' in judged('stages', base, t)
    m = pd.DataFrame(base['models']).query("version == 'as trained'").set_index('model').error
    assert np.allclose(t.drop_duplicates('worse').set_index('worse').mistakes_worse.sort_index(), m.reindex(t.worse.unique()).sort_index())
