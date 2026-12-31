"""The studies of published results on made-up files that have the layout of the published ones."""
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(1, str(Path(__file__).resolve().parents[1] / 'figures'))
from smallsets import fetch, more, readers, repair, store, surer  # noqa: E402


def save(folder, tables):
    folder.mkdir(parents=True, exist_ok=True)
    for name, t in tables.items():
        t.to_csv(folder / f'x.{name}.csv', index=False)


def drawn(what, tables, tmp_path, monkeypatch):
    """The figure that belongs to an experiment, made from its tables. -> the numbers it reports"""
    import later
    import look
    monkeypatch.setattr(store, 'RESULTS', tmp_path / 'results')
    monkeypatch.setattr(look, 'OUT', tmp_path / 'figures')
    monkeypatch.setattr(look, 'NUMBERS', tmp_path / 'figures/numbers')
    save(tmp_path / 'results' / what, tables)
    later.draw(what)
    assert (tmp_path / f'figures/{later.FIGURE[what]}.pdf').stat().st_size > 5000
    return json.loads((tmp_path / f'figures/numbers/{later.FIGURE[what]}.json').read_text())

SUBJECTS = {'anatomy': 500, 'world_religions': 700, 'high_school_physics': 900, 'nutrition': 400}


def questions(folder, seed=0):
    """Three models: a good one, the same one three times too confident, and a weak one, in the three layouts that exist: with the answer key, without it
    (both keep a mark per question), and with every number written as text. Files also differ in order."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    rng = np.random.default_rng(seed)
    for subject, n in SUBJECTS.items():
        base = np.log(rng.dirichlet([.6] * 4, n))
        gold = np.array([rng.choice(4, p=np.exp(b)) for b in base])                  # the good model is calibrated by construction
        weak = np.log(np.full((n, 4), .25)) + rng.normal(0, .3, (n, 4))
        text = [f'{subject} question {i}?' for i in range(n)]
        for model, z in (('lab__good', base), ('lab__loud', 3 * base), ('other__weak', weak)):
            z = z - np.log(np.exp(z).sum(1, keepdims=True)) - 5                       # a model also puts mass on words that are not options
            order = rng.permutation(n)
            t = dict(example=[text[i] for i in order], full_prompt=['long text'] * n, predictions=[[float(v) for v in z[i]] for i in order])
            marks, key = [float(z[i].argmax() == gold[i]) for i in order], [int(gold[i]) for i in order]
            if model == 'lab__good':
                t |= dict(acc=marks, gold=key)
            elif model == 'lab__loud':
                t |= dict(metrics=[{'acc': m, 'acc_norm': m} for m in marks], gold=[[]] * n, gold_index=[[]] * n)
            else:
                t |= dict(acc=[str(m) for m in marks], gold=[str(k) for k in key], predictions=[str(v) for v in t['predictions']])
            p = folder / model / f'details_harness|hendrycksTest-{subject}|5_2024-01-01T00-00-00.000000.parquet'
            p.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.table(t), p)


def test_questions_are_matched_by_text_and_recalibrated(tmp_path, monkeypatch):
    monkeypatch.setattr(store, 'PREDICTIONS', tmp_path / 'store')
    questions(tmp_path / 'raw')
    a, notes = more.collect('q', tmp_path / 'raw')
    assert notes['questions'] == sum(SUBJECTS.values()) and list(a['names']) == ['lab/good', 'lab/loud', 'other/weak'] and notes['subjects'] == 4
    good, loud = (more.softmax(a['logp'][:, k].astype(float)) for k in (0, 1))
    again = more.softmax(np.log(good) * 3)
    assert np.abs(again - loud).max() < 1e-4                                          # rows of both models belong to the same question
    store.save_arrays(tmp_path / 'store/questions.npz', **a)
    r = more.answers('questions', sizes=(10, 20, 50), draws=20_000)
    m = r['models'].set_index(['version', 'model'])
    assert m.slope['as trained', 'lab/good'] == pytest.approx(1, abs=.1) and m.slope['as trained', 'lab/loud'] == pytest.approx(1 / 3, abs=.04)
    assert m.loss['recalibrated', 'lab/loud'] == pytest.approx(m.loss['recalibrated', 'lab/good'], abs=1e-3)
    assert m.error['as trained', 'lab/loud'] == m.error['as trained', 'lab/good']
    p = r['pairs'].set_index(['version', 'worse', 'better'])
    assert ('as trained', 'lab/loud', 'lab/good') in p.index and ('recalibrated', 'lab/loud', 'lab/good') not in p.index
    c = r['counts']
    c = c[(c.version == 'as trained') & (c.worse == 'lab/loud') & (c.better == 'lab/good') & (c.n == 10) & (c.alpha == .005)].iloc[0]
    assert c.wrong > 5 * c.right                                                      # the reversal the experiment looks for
    lines = []
    assert more.verdict('questions', r['pairs'], r['counts'], lines.append) == 1       # only one model wins wrongly, so the third rule must fail
    assert [w for t in lines for w in ('met', 'missed') if w in t] == ['met', 'met', 'missed'] and 'lab/loud 1' in lines[-1] and '1 affected, 0 of 2 after recalibration' in lines[0]
    t = repair.repair('questions', draws=20_000)['tests']
    q = t[(t.worse == 'lab/loud') & (t.better == 'lab/good') & (t.n == 10) & (t.alpha == .05)].set_index('test')
    assert q.wrong['borrowed shape'] < .3 * q.wrong['t-test'] and q.right['borrowed shape'] > 1.5 * q.right['t-test']
    lines, say = [], lambda *w: lines.append(' '.join(w))
    assert repair.verdict(t, r['pairs'], r['counts'], say) == 0 and sum('met' in w for w in lines) == 3
    assert repair.verdict(t, r['pairs'].query("worse != 'lab/loud'"), r['counts'].query("worse != 'lab/loud'"), say) == 1 and 'nothing to repair' in lines[-1]
    twins = {k: pd.concat([r[k], r[k].replace({'lab/loud': 'lab/loud 2'})]).drop_duplicates() for k in ('pairs', 'counts')}
    assert more.verdict('questions', twins['pairs'], twins['counts'], lines.append) == 0
    v = drawn('questions', r, tmp_path, monkeypatch)
    assert v['competitors'] == 3 and v['cases'] == {'as trained': 1, 'recalibrated': 0} and v['false_winners'] == {'lab/loud': 1} and v['tiles']['as trained'] == {'clear': 2, 'red': 1, 'silent': 0}
    assert 'surer' not in v and v['promised']['lab/loud'] < v['promised']['lab/good'] and v['loss']['lab/loud'] > v['loss']['lab/good']         # it promises less and loses more


def test_copies_made_surer_win_wrongly(tmp_path, monkeypatch):
    monkeypatch.setattr(store, 'PREDICTIONS', tmp_path / 'store')
    questions(tmp_path / 'raw')
    store.save_arrays(tmp_path / 'store/questions.npz', **more.collect('q', tmp_path / 'raw')[0])
    r = surer.surer('questions', values=[1 / 3, 1.25], draws=20_000)
    p = r['pairs'].set_index(['slope', 'worse', 'better'])
    assert not any(w.endswith('*') == b.endswith('*') for _, w, b in p.index)              # always a changed copy against an unchanged model
    c = r['counts'].query("alpha == .005 and n == 10").set_index(['slope', 'worse', 'better'])
    here = c.loc[1 / 3, 'lab/good *', 'lab/good']                                           # three times too sure: what the loud model is by nature
    assert here.wrong > 5 * here.right
    assert all(b.endswith('*') for v, w, b in c.index[c.wrong > c.right] if v > 1)          # a copy that is not sure enough never wins wrongly
    save(tmp_path / 'results/questions-surer', r)
    save(tmp_path / 'results/census', {'pairs': pd.DataFrame([dict(arm='log loss', version='as trained', z_blocks=9., delta=d) for d in (.1, .2, .4)])})
    v = drawn('questions', more.answers('questions', sizes=(10, 20, 50), draws=20_000), tmp_path, monkeypatch)
    assert set(v['surer']) == {'0.333333', '1.25'} and v['surer']['0.333333'][0] > 30 and v['apart']['census'] == .2


def test_a_file_that_does_not_fit_is_refused(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    p = tmp_path / 'lab__model/details_harness|hendrycksTest-anatomy|5_x.parquet'
    p.parent.mkdir()
    good = {'example': ['a', 'b'], 'gold': [0, 1], 'acc': [1., 0.], 'predictions': [[-.2, -.8], [-.1, -3.]]}
    for change, words in ((dict(predictions=None), 'no column'), (dict(predictions=[[.2, .8], [-.1, -3.]]), 'not log-likelihoods'), (dict(predictions=[[-.2, None], [-.1, -3.]]), 'not log-likelihoods'),
                          (dict(acc=[1., 1.]), '1 questions whose published mark'), (dict(gold=[[], []]), 'which answers are right')):
        readers.right_options.cache_clear()
        pq.write_table(pa.table({k: v for k, v in (good | change).items() if v is not None}), p)
        with pytest.raises(ValueError, match=words):
            readers.read_answers(p)
    readers.right_options.cache_clear()
    pq.write_table(pa.table(good), p)
    assert readers.read_answers(p).gold.tolist() == [0, 1]


def test_the_answer_key_may_come_from_the_base_models(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    name = 'details_harness|hendrycksTest-anatomy|5_x.parquet'
    for folder, gold, order in ((readers.KEYS, [0, 1], 1), ('chat', [[], []], -1)):
        p = tmp_path / folder / 'lab__model' / name
        p.parent.mkdir(parents=True)
        t = {'example': ['a', 'b'], 'gold': gold, 'acc': [1., 0.], 'predictions': [[-.2, -.8], [-.1, -3.]]}
        pq.write_table(pa.table({k: v[::order] for k, v in t.items()}), p)
    assert readers.read_answers(p).gold.tolist() == [1, 0]


def competition(folder, n=(3000, 2400), seed=0):
    """Two kinds of series and three methods: right widths, too narrow ones, and one with gaps. A series misses at all its steps or at none."""
    rng, steps = np.random.default_rng(seed), {'Yearly': 6, 'Quarterly': 8}
    known, later, level, spread = {}, {}, {}, {}
    for (f, h), k in zip(steps.items(), n):
        ids = [f'{f[0]}{i + 1}' for i in range(k)]
        level[f], spread[f] = rng.uniform(50, 500, (k, 1)), rng.uniform(1, 9, (k, 1))
        known[f] = pd.DataFrame(level[f] + spread[f] * rng.standard_normal((k, 40)), index=ids)
        known[f].iloc[: k // 2, 30:] = np.nan                                         # series have different lengths
        later[f] = pd.DataFrame(level[f] + spread[f] * (rng.standard_t(6, (k, 1)) + .05 * rng.standard_normal((k, h))), index=ids)
        for part, t in (('Train', known[f]), ('Test', later[f])):
            p = folder / 'Dataset' / part / f'{f}-{part.lower()}.csv'
            p.parent.mkdir(parents=True, exist_ok=True)
            t.rename_axis('V1').to_csv(p)
    ids = [i for f in steps for i in later[f].index]
    pd.DataFrame({'M4id': ids, 'category': rng.choice(['Macro', 'Micro', 'Finance'], len(ids))}).to_csv(folder / 'Dataset/M4-info.csv', index=False)
    (folder / 'Prediction Intervals').mkdir()
    for method, w in (('001', 2.4), ('002', 1.9), ('003', 2.4)):
        with zipfile.ZipFile(folder / 'Prediction Intervals' / f'PIs-{method}.rar', 'w') as z:        # bsdtar looks at the content, not at the name
            for side, s in (('lower', -1), ('upper', 1)):
                t = pd.concat([pd.DataFrame(np.repeat(level[f] + s * w * spread[f], h, 1), index=later[f].index, columns=[f'F{j + 1}' for j in range(h)]) for f, h in steps.items()])
                t = t.iloc[::-1] if method == '002' else t.iloc[:-100] if method == '003' else t        # another order; missing series
                z.writestr(f'sub/submission-{method}-{side}.csv', t.rename_axis('id').to_csv())
    return level, spread, known, later


def test_interval_scores_follow_the_competitions_formula(tmp_path, monkeypatch):
    monkeypatch.setattr(store, 'PREDICTIONS', tmp_path / 'store')
    level, spread, known, later = competition(tmp_path)
    a, notes = more.intervals('m', tmp_path)
    assert list(a['names']) == ['entry 001', 'entry 002'] and list(notes['left out']) == ['entry 003'] and notes['series'] == 5400
    v = later['Yearly'].iloc[7].to_numpy()
    lo, hi = (float(level['Yearly'][7, 0] + s * 1.9 * spread['Yearly'][7, 0]) for s in (-1, 1))
    x = known['Yearly'].iloc[7].dropna().to_numpy()
    by_hand = np.mean([hi - lo + 40 * max(lo - q, 0) + 40 * max(q - hi, 0) for q in v]) / np.mean(np.abs(np.diff(x)))
    assert a['plain'][7, 1] == pytest.approx(by_hand, rel=1e-5)
    f = dict(zip(a['names'], a['factors'].mean(1)))
    assert f['entry 002'] / f['entry 001'] == pytest.approx(2.4 / 1.9, rel=.1)                      # the narrower the interval, the larger its factor
    store.save_arrays(tmp_path / 'store/m.npz', **a)
    r = more.series('m', sizes=(5, 10, 20, 50), draws=20_000)
    p = r['pairs']
    assert set(p[p.version == 'as trained'].worse) == {'entry 002'} and p[p.version == 'as trained'].z_blocks.min() > 3
    c = r['counts'].query("version == 'as trained' and n == 5 and alpha == .005").iloc[0]
    assert c.wrong > 5 * c.right                                                      # few series in the test: the narrow intervals win
    assert not (p.version == 'recalibrated').any()                                    # equal widths after rescaling, so no clear order
    lines = []
    assert more.verdict('series', p, r['counts'], lines.append) == 1        # nothing is left without the only false winner
    v = drawn('series', r, tmp_path, monkeypatch)
    assert v['competitors'] == 2 and v['false_winners'] == {'entry 002': 1}


def test_season_is_the_distance_between_the_same_season():
    t = pd.DataFrame([[1., 2, 3, 4, 3, 2, 3, 4], [1, 1, 1, 1, 5, 5, 5, np.nan]])
    assert more.seasonal_step(t, 4) == pytest.approx([.5, 4])


def test_downloads_are_listed_first_and_checked_after(tmp_path, monkeypatch, capsys):
    data = tmp_path / 'there.bin'
    data.write_bytes(b'x' * 1000)
    monkeypatch.setitem(fetch.FOLDER, 'series', tmp_path / 'here')
    monkeypatch.setattr(fetch, 'HERE', tmp_path)
    monkeypatch.setattr(store, 'RESULTS', tmp_path / 'results')
    (tmp_path / 'series.json').write_text(json.dumps({'address': data.as_uri() + '?{file}', 'files': [['a/b.bin', 1000, fetch.git_sha(data)]]}))
    monkeypatch.setattr(fetch, 'wanted', lambda name: [(data.as_uri(), tmp_path / 'here/a/b.bin', 1000, fetch.git_sha(data), fetch.git_sha)])
    assert fetch.main('series') == 2 and not (tmp_path / 'here').exists()
    assert fetch.main('series', go=True) == 0 and (tmp_path / 'here/a/b.bin').read_bytes() == data.read_bytes()
    assert fetch.main('series', go=True) == 0
    assert 'had it' == fetch.one(fetch.wanted('series')[0])
    monkeypatch.setattr(fetch.time, 'sleep', lambda s: None)
    assert fetch.one((data.as_uri(), tmp_path / 'c.bin', 1000, 'other', fetch.git_sha)).startswith('FAILED') and not (tmp_path / 'c.bin').exists()


def test_the_real_lists_are_complete():
    q, c, s = (fetch.wanted(n) for n in ('questions', 'chat', 'series'))
    for models, files in ((19, q), (29, c)):
        assert len(files) == models * 57 and len({p for _, p, *_ in files}) == len(files) and all(len(sha) == 64 for *_, sha, _ in files)
    assert not {p.parent.name for _, p, *_ in q} & {p.parent.name for _, p, *_ in c}                                 # a model is either a base or a chat model
    assert sum('Prediction%20Intervals' in u and u.endswith('.rar') for u, *_ in s) == 23 and all(len(sha) == 40 for *_, sha, _ in s)
