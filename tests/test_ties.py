"""The label law under which two models tie, and the count of the leader's mistakes: known answers on made-up data"""
import math

import numpy as np

from smallsets import more, ties


def two_models(n=4000, seed=0):
    r = np.random.default_rng(seed)
    z = r.normal(0, 1.5, n)
    p, q = 1 / (1 + np.exp(-1.8 * z)), 1 / (1 + np.exp(-(.8 * z + .3 * r.standard_normal(n))))
    return ties.both(p), ties.both(q), r


def test_the_two_models_lose_the_same_under_the_tie():
    a, b, _ = two_models()
    w = ties.weight(a, b, np.arange(len(a)))
    p = more.softmax(w * a + (1 - w) * b)
    assert 0 < w < 1 and abs((p * (b - a)).sum() / len(a)) < 1e-6


def test_two_constant_forecasts_tie_at_the_rate_that_balances_gain_and_loss():
    a, b = ties.both(np.full(10, .999)), ties.both(np.full(10, .95))
    w = ties.weight(a, b, np.arange(10))
    p = more.softmax(w * a + (1 - w) * b)[0]
    gain, loss = math.log(.999 / .95), math.log(.05 / .001)
    assert abs(p[0] - gain / (gain + loss)) < 1e-6                                        # 1.3 % mistakes: neither the 0.1 % that one model expects nor the 5 % of the other


def test_a_tie_is_rejected_no_more_often_than_the_level_allows():
    a, b, r = two_models(200)
    p = more.softmax((w := ties.weight(a, b, np.arange(200))) * a + (1 - w) * b)
    # every example twice, once per answer, in the shares of the tie: sampling rows is then sampling labels from the tie
    many = np.repeat(np.arange(200), 200)
    y = (r.random(len(many)) < p[many, 1]).astype(np.int64)
    W = ties._judge(a[many], b[many], y, 20, 4000, 399, np.array([2.09]), np.array([-9.]), np.array([9.]), np.array([.05]), 1)
    assert (W[2, 0] / 4000 < .033).all() and W[2, 0].sum() / 4000 > .02


def test_the_p_value_of_one_test_set_agrees_with_the_count():
    a, b, r = two_models(12, 3)
    y = (r.random(12) < .5).astype(int)
    p, lead, w = ties.p_value(a, b, y)
    law = more.softmax(w * a + (1 - w) * b)
    every = np.array([[k >> i & 1 for i in range(12)] for k in range(4096)])                    # all label vectors, exactly
    prob, s = np.prod(law[np.arange(12), every], 1), (b - a)[np.arange(12), every].sum(1)
    assert abs(p - min(1, 2 * min(prob[s <= lead + 1e-9].sum(), prob[s >= lead - 1e-9].sum()))) < .01


def test_the_exponent_tends_to_the_closed_form_when_mistakes_are_rare():
    for ratio in (1.25, 2., 5.):
        n, k = 1_000_000, 1000                                                            # one mistake in a thousand
        x = np.r_[np.full(k, 1.), np.full(n - k, -k / (ratio * (n - k)))]
        rate, _ = ties.exponent(x, np.arange(n) < k)
        assert abs(rate - (ratio - 1 - math.log(ratio))) < .01 * ratio


def test_the_worse_model_leads_no_more_often_than_the_bound_says():
    r = np.random.default_rng(4)
    a = (r.random(50_000) < .05).astype(np.int64)
    x = np.where(a, r.gamma(4, .5, 50_000), -.06) + .05 * r.standard_normal(50_000)
    rate, _ = ties.exponent(x, a)
    got, fixed = ties._walk(x, a, a, np.array(ties.KS), np.array([10, 200]), 20_000, 1, 10 ** 6)
    bound = np.exp(-np.array(ties.KS) * rate)
    assert rate > 0 and (got[0] <= bound + .01).all() and (got[3] <= bound + .01).all() and (got[3] >= got[0] - 1e-9).all() and got[2].sum() == 0
    assert fixed[0] > .5 > fixed[1]                                                          # ten examples mostly hold no mistake


def test_a_right_better_model_puts_the_root_at_one():
    r = np.random.default_rng(5)
    q = r.uniform(.05, .95, 200_000)
    y, p = r.random(200_000) < q, np.clip(q + r.normal(0, .15, 200_000), .02, .98)
    x = np.where(y, np.log(q / p), np.log((1 - q) / (1 - p)))
    assert abs(ties.exponent(x, p < .5)[1] - 1) < .05
