"""Known answers: closed forms, SciPy and small cases."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from smallsets import analyse, data, decide, experiments, jobs, law, losses, planner, resample, score, store

RNG = np.random.default_rng


# ---- the t-test tournament
def test_two_exponentials_match_the_papers_proposition():
    """Two observations E - a: P(T > c) = e^(-2a)/c and P(T < -c) = 1 - (1 + 1/c) e^(-2a/(c+1)) + e^(-2a)/c."""
    a, B = .9, 1_000_000
    x = RNG(0).exponential(size=4_000_000) - a
    W, _ = resample.tournament(np.column_stack([x, np.zeros_like(x)]), sizes=(2,), draws=lambda n: B)[2]
    for q, c in enumerate(resample.cutoffs(2)):
        up, down = math.exp(-2 * a) / c, 1 - (1 + 1 / c) * math.exp(-2 * a / (c + 1)) + math.exp(-2 * a) / c
        assert W[q, 1, 0] / B == pytest.approx(up, abs=5 * math.sqrt(up / B) + 2e-5)
        assert W[q, 0, 1] / B == pytest.approx(down, abs=5 * math.sqrt(down / B) + 2e-5)
        assert W[q, 0, 1] > W[q, 1, 0]                                      # the wrong direction leads, and leads more at the stricter level


def test_tournament_agrees_with_scipy():
    r = RNG(1)
    L = np.column_stack([r.gamma(.3, 2, 5000), r.gamma(.5, 1, 5000), r.normal(.5, 1, 5000)])
    W, B = resample.tournament(L, sizes=(12,), draws=lambda n: 200_000)[12]
    s = L[r.integers(0, 5000, (200_000, 12))]
    for i, j in ((0, 1), (0, 2), (1, 2)):
        t, p = stats.ttest_rel(s[..., i], s[..., j], axis=1)
        for q, a in enumerate(resample.ALPHAS):
            for mine, theirs in ((W[q, i, j], ((p < a) & (t < 0)).sum()), (W[q, j, i], ((p < a) & (t > 0)).sum())):
                assert abs(mine - theirs) < 5 * math.sqrt(mine + theirs + 25)


def test_normal_differences_have_no_reversal():
    x = RNG(2).normal(.2, 1, 200_000)
    W, _ = resample.tournament(np.column_stack([x, 0 * x]), sizes=(5, 10, 40), draws=lambda n: 200_000)[10]
    assert (W[:, 1, 0] > W[:, 0, 1]).all()


# ---- the size law
@pytest.mark.parametrize('win, loss, p', [(.1, 3., .05), (.05, 2., .03), (.2, 4., .06)])
def test_law_on_rare_heavy_losses(win, loss, p):
    """Two-valued differences: the exact crossing comes from the binomial distribution."""
    x = np.repeat([loss, -win], [round(p * 1e5), round((1 - p) * 1e5)])
    assert x.mean() > 0
    for alpha in (.05, .005):
        exact = max(n for n in range(4, 400) if (w := law.two_valued(win, loss, p, n, alpha))[0] > w[1])
        assert law.size(law.reversal(x), alpha) == pytest.approx(exact, rel=.35)


def test_law_is_silent_without_skewness():
    assert math.isnan(law.reversal(RNG(3).normal(.3, 1, 20_000)))
    assert math.isnan(law.size(math.nan, .05))


def test_stricter_level_needs_about_twice_the_examples():
    assert law.size(.3, .005) / law.size(.3, .05) == pytest.approx(2.05, abs=.1)


def test_two_valued_example_of_the_drawing():
    """Nine dry days in ten: a run without rain is significant for any level and names the bolder forecaster."""
    wrong, right = law.two_valued(1, 9, .15, 10, .005)
    assert wrong == pytest.approx(.85 ** 10) and right < .001


# ---- the other tests
def test_rank_and_sign_cutoffs_are_the_exact_ones():
    w = decide.rank_cutoffs(12, (.05, .01))
    assert w[12].tolist() == [13, 7] and w[5].tolist() == [-1, -1] and w[6, 0] == 0       # published tables, two-sided 5 % and 1 %
    assert decide.rank_cutoffs(12)[12, 1] == 5                                             # 2 x 10 / 4096 = 0.0049
    s = decide.sign_cutoffs(12)
    assert s[12].tolist() == [2, 0] and s[5, 0] == -1 and s[6, 0] == 0                     # two-sided: 2 x 79 / 4096 and 2 x 1 / 4096


def _pooled(test, x, n, draws, seed=5):
    """The same decisions made by plain Python on independent draws."""
    r = RNG(seed)
    out = np.zeros((2, 2))
    for s in x[r.integers(0, len(x), (draws, n))]:
        m, sd = s.mean(), max(s.std(ddof=1), 1e-9)
        t, third, v = m / sd * math.sqrt(n), ((s - s.mean()) ** 3).mean(), sd ** 2
        g = third / max(s.var(), 1e-18) ** 1.5
        for q, a in enumerate((.05, .005)):
            c = stats.t.ppf(1 - a / 2, n - 1)
            if test == 'Johnson':
                u = (m + third / (6 * v * n) + third / (3 * v * v) * m * m) / sd * math.sqrt(n)
            elif test == 'Hall':
                u = t + (g * t * t / 3 + g / 6) / math.sqrt(n) + g * g * t ** 3 / (27 * n)
            elif test == 'Wilcoxon':
                w = stats.wilcoxon(s, method='exact')
                u = (1 if stats.rankdata(np.abs(s))[s > 0].sum() > n * (n + 1) / 4 else -1) * (w.pvalue <= a) * 2 * c
            elif test == 'sign test':
                k = (s > 0).sum()
                u = (1 if k > n / 2 else -1) * (stats.binomtest(int(k), n).pvalue <= a) * 2 * c
            else:
                u = t
            out[q, 0] += u < -c
            out[q, 1] += u > c
    return out


@pytest.mark.parametrize('test', ['t-test', 'Wilcoxon', 'sign test', 'Johnson', 'Hall'])
def test_fast_tests_agree_with_plain_python(test):
    x = RNG(6).gamma(.3, 2, 4000) - .45
    W, B = decide.judge(x, 14, x, draws=200_000, slow_draws=0)[test]
    mine, plain = W / B, _pooled(test, x, 14, 6000) / 6000
    assert np.abs(mine - plain).max() < 5 * math.sqrt(max(plain.max(), .002) / 6000)


def test_bootstrap_and_sign_flip_agree_with_plain_python():
    x, n, D, R = RNG(8).gamma(.3, 2, 4000) - .45, 10, 1500, 1999
    out = decide.judge(x, n, x, draws=1000, slow_draws=20_000)
    r, boot, flip = RNG(9), np.zeros((2, 2)), np.zeros((2, 2))
    for s in x[r.integers(0, len(x), (D, n))]:
        m, t = s.mean(), s.mean() / s.std(ddof=1) * math.sqrt(n)
        b = s[r.integers(0, n, (R, n))]
        tb = (b.mean(1) - m) / np.maximum(b.std(1, ddof=1), 1e-9) * math.sqrt(n)
        f = np.abs((s * r.choice([-1, 1], (R, n))).mean(1))
        for q, a in enumerate((.05, .005)):
            side = int(m > 0)
            boot[q, side] += (1 + ((tb >= t) if side else (tb <= t)).sum()) / (R + 1) <= a / 2
            flip[q, side] += (1 + (f >= abs(m) - 1e-15).sum()) / (R + 1) <= a
    for name, plain in (('bootstrap t', boot / D), ('sign flip', flip / D)):
        W, B = out[name]
        assert np.abs(W / B - plain).max() < 5 * math.sqrt(max(plain.max(), .002) / D), name


def test_borrowed_shape_keeps_its_level_in_both_directions():
    """With equal models of this shape, each direction is reported at half the nominal rate; the t-test is far off."""
    x = RNG(10).gamma(.2, 3, 50_000)
    x -= x.mean()
    out = decide.judge(x, 20, x, draws=400_000, slow_draws=0)
    W, B = out['borrowed shape']
    for q, a in enumerate((.05, .005)):
        assert W[q] / B == pytest.approx([a / 2, a / 2], rel=.12)
    assert out['t-test'][0][0, 0] / B > 3 * .025


# ---- losses and recalibration
def test_recalibration_matches_scikit_learn():
    from sklearn.linear_model import LogisticRegression
    r = RNG(11)
    z = r.normal(size=4000)
    y = (r.random(4000) < 1 / (1 + np.exp(-z))).astype(int)
    p = 1 / (1 + np.exp(-2.5 * z + .4))[:, None]
    q, slope = losses.recalibrate(p[:2000], y[:2000], p[2000:])
    m = LogisticRegression(C=1e9, tol=1e-8).fit(losses.odds(p[:2000]), y[:2000])
    assert slope[0] == pytest.approx(m.coef_[0, 0], abs=1e-3) and .3 < slope[0] < .5
    assert q[:, 0] == pytest.approx(m.predict_proba(losses.odds(p[2000:]))[:, 1], abs=1e-3)


def test_changed_slope_keeps_the_ranking_and_the_mean():
    r = RNG(12)
    z = r.normal(size=6000)
    y = (r.random(6000) < 1 / (1 + np.exp(-z))).astype(int)
    p = (1 / (1 + np.exp(-z)))[:, None]
    q = losses.with_slope(p, y, p, .5)
    assert (np.argsort(q[:, 0]) == np.argsort(p[:, 0])).all() and q.mean() == pytest.approx(y.mean(), abs=1e-3)
    assert losses.recalibrate(q, y, q)[1][0] == pytest.approx(.5, abs=.03)
    assert losses.log_loss(q, y).mean() > losses.log_loss(p, y).mean()


def test_scores_on_hand_made_numbers():
    p, y = np.array([[.9, .2], [.9, .6]]), np.array([1, 0])
    assert losses.log_loss(p, y) == pytest.approx(-np.log([[.9, .2], [.1, .4]]))
    assert losses.brier(p, y) == pytest.approx(np.array([[.01, .64], [.81, .36]]))
    assert losses.error(p, y).tolist() == [[0, 1], [1, 1]]
    assert losses.log_loss(np.array([[0.]]), np.array([1]))[0, 0] == pytest.approx(-math.log(1e-3))


# ---- data
def test_no_unused_set_is_read_by_a_rehearsal():
    for x in experiments.ALL.values():
        if x.name in ('census', 'shift', 'remedies', 'borrowing-away', 'mistakes'):                      # the tests themselves; the last two came after the first three were decided
            continue
        read = {n for j in x.jobs if j.stage == 'fit' for n in (j.params['name'], *j.params['others'])}
        assert not read & set(data.UNUSED), x.name
    assert len(data.UNUSED) == 13 and not set(data.USED) & set(data.UNUSED)


def test_split_is_disjoint_and_blocks_follow_their_rows():
    X = np.arange(60_000)[:, None].astype(float)
    a, b, c = data._split(X, X[:, 0], X[:, 0] // 10, seed=3)
    assert [len(a), len(b), len(c)] == [6000, 3000, 40_000]
    rows = np.concatenate([p.X[:, 0] for p in (a, b, c)])
    assert len(np.unique(rows)) == 49_000 and all((p.block == p.X[:, 0] // 10).all() for p in (a, b, c))


# ---- analysis and rule
def test_observed_size():
    n, B = [10, 20, 40, 80], [1e5] * 4
    assert analyse.observed_size(n, [900, 600, 400, 100], [100, 400, 600, 900], B) == pytest.approx(math.sqrt(20 * 40))
    assert math.isnan(analyse.observed_size(n, [1, 1, 1, 1], [900] * 4, B))
    assert analyse.observed_size(n, [900] * 4, [100] * 4, B) == math.inf
    assert analyse.observed_size(n, [900, 20, 20, 10], [100, 10, 900, 900], B) > 10                  # 20 has too few to judge and is passed over


def test_block_z_equals_row_z_for_single_row_blocks_and_shrinks_for_shared_errors():
    x = RNG(13).normal(.1, 1, 5000)
    z = x.mean() / x.std(ddof=1) * math.sqrt(5000)
    assert analyse.block_z(x, np.arange(5000)) == pytest.approx(z, rel=1e-3)
    shared = np.repeat(RNG(14).normal(.1, 1, 100), 50)
    assert analyse.block_z(shared, np.repeat(np.arange(100), 50)) < 2.5 < shared.mean() / shared.std() * math.sqrt(5000)


def _fake(bad, ratio=1., sets=2, pairs=20):
    P, C = [], []
    for d in range(sets):
        for k in range(pairs):
            tag = dict(data=f'd{d}', tested=f'd{d}', score='log loss', arm='log loss', version='as trained', worse=f'w{k}', better='b')
            P.append(tag | {'z_blocks': 9., 'law_0.005': 30. * ratio, 'observed_0.005': 30.})
            C += [tag | dict(n=n, alpha=a, draws=100_000, wrong=900 if k < bad and n == 10 else 10, right=100) for n in (10, 20, 50) for a in (.05, .005)]
    return pd.DataFrame(P), pd.DataFrame(C)


@pytest.mark.parametrize('bad, ratio, common, predicted', [(1, 1., True, True), (0, 1., False, False), (3, 3., True, False), (3, .6, True, True)])
def test_rule(bad, ratio, common, predicted):
    r = score.rule(*_fake(bad, ratio))
    assert (r['common'], r['predicted']) == (common, predicted) and len(r['cases']) == 2 * bad


# ---- the whole path, on made-up data, in a temporary folder
def test_run_resume_and_repair(tmp_path, monkeypatch):
    monkeypatch.setenv('SMALLSETS_STORE', str(tmp_path / 'store'))
    monkeypatch.setenv('SMALLSETS_RESULTS', str(tmp_path / 'results'))
    monkeypatch.setattr(store, 'PREDICTIONS', tmp_path / 'store')
    monkeypatch.setattr(store, 'RESULTS', tmp_path / 'results')
    x, lines = experiments.ALL['toy'], []

    def say(*a, **k):
        lines.append(' '.join(map(str, a)))
    assert jobs.run(x, 3, say=say) == 0
    assert all(jobs.state(x, j) == 'done' for j in x.jobs)
    before = {f.name: f.stat().st_mtime_ns for f in (tmp_path / 'results/toy').iterdir()}
    assert jobs.run(x, 3, say=say) == 0 and '0 of 4 jobs' in lines[-1]                                  # nothing is computed twice
    assert before == {f.name: f.stat().st_mtime_ns for f in (tmp_path / 'results/toy').iterdir()}
    table = tmp_path / 'results/toy/compare-toy.pairs.csv'
    table.write_text(table.read_text() + '\n')
    compare = next(j for j in x.jobs if j.stage == 'compare')
    assert jobs.state(x, compare) == 'damaged'
    fit = tmp_path / 'store/toy.json'
    fit.write_text(fit.read_text().replace('"rows"', '"rows "'))
    receipt = json.loads(fit.read_text())
    receipt['outputs']['toy.npz'] = '0' * 64
    fit.write_text(json.dumps(receipt))
    assert jobs.state(x, compare) == 'outdated'                                                          # other predictions, so the comparison no longer counts
    counts = pd.read_csv(tmp_path / 'results/toy/compare-toy.counts.csv')
    assert set(counts.arm) == {'log loss', 'accuracy', 'defaults'} and (counts.wrong + counts.right <= counts.draws).all()


def test_size_command_refuses_what_it_cannot_answer(tmp_path, capsys):
    f = tmp_path / 'losses.csv'
    for text, words in (('a,b\n1,2\n2,3\n', 'too few'), ('a\n1\n', 'two columns'), ('a,b\n' + '1,x\n' * 200, 'finite numbers'), ('a,b\n' + '1,2\n' * 200, 'same amount')):
        f.write_text(text)
        with pytest.raises(SystemExit, match=words):
            planner.main(f, .005)
    with pytest.raises(SystemExit, match='cannot read'):
        planner.main(tmp_path / 'nothing.csv', .005)
    x = np.random.default_rng(0).exponential(size=400) - .7                          # heavy losses for a: b is better, and small tests say otherwise
    np.savetxt(f, np.c_[x, np.zeros(400)], delimiter=',', header='bold,careful', comments='')
    assert planner.main(f, .005) == 0
    said = capsys.readouterr().out
    assert said.startswith('careful has') and 'may miss' in said and 'wrong model' in said and 'same source' in said


def test_planner_on_a_known_case():
    r = RNG(15)
    p = r.random(20_000) < .05
    a, b = np.where(p, 3., 0.) + r.normal(0, .01, 20_000), np.where(p, 0., .1)
    q = planner.plan(a, b)
    assert q['better'] == 'b' and 20 < q['smallest_size'] < 250
    rows = np.flatnonzero(~p)[:12]                                                                       # a small test set without a heavy loss
    v = planner.verdict(a[rows], b[rows], a, b)
    assert v['usual'] == 'a is better' and v['borrowed'] == 'undecided'
