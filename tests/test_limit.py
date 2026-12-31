"""The limit for rare mistakes: against made-up test sets, and where its answers must lie."""
import math

import numpy as np
from scipy import stats

from smallsets import limit


def test_the_chances_are_those_of_a_paired_t_test():
    """A worse model that wins a little on every ordinary example and loses much on rare mistakes, 200,000 test sets each"""
    r, rate, B = np.random.default_rng(0), .004, 200_000
    for held, ratio in ((2, 1.3), (6, 2), (12, 1.5), (30, 1.2)):
        n = round(held / rate)
        k = r.binomial(n, rate, B)                                                   # mistakes in each test set
        big = ratio * (1 - rate) / rate                                              # what one mistake costs, if an ordinary example wins 1
        mean = (k * big - (n - k)) / n
        sd = np.sqrt((k * big ** 2 + (n - k) - n * mean ** 2) / (n - 1))
        with np.errstate(divide='ignore'):
            t = np.where(sd > 0, mean / (sd / math.sqrt(n)), -np.inf)
        for alpha in (.05, .005):
            c = stats.t.ppf(1 - alpha / 2, n - 1)
            wrong, right = limit.chances(held, ratio, alpha)
            assert abs((t < -c).mean() - wrong) < .02 and abs((t > c).mean() - right) < .02, (held, ratio, alpha)


def test_most_results_are_wrong_up_to_the_limit_and_right_beyond_it():
    for ratio in (1.1, 1.5, 2, 5, 1e6):
        for alpha in (.05, .005):
            m = limit.mistakes(ratio, alpha)
            wrong, right = limit.chances(np.array([m * .999, m * 1.001]), ratio, alpha)
            assert wrong[0] > right[0] and wrong[1] < right[1]
            far = limit.chances(np.geomspace(1.001 * m, 1000, 200), ratio, alpha)
            assert (far[0] < far[1]).all()


def test_near_the_number_at_which_a_set_without_mistakes_becomes_rare():
    """Half to twice ln(2 / p), for every ratio from 1.5 on; a closer race needs more; no answer where there is no such race"""
    for alpha in (.05, .005):
        v = [limit.mistakes(q, alpha) for q in (1.05, 1.1, 1.2, *np.geomspace(1.5, 1e4, 30))]
        centre = math.log(2 / alpha)
        assert all(centre / 2 < q < 2 * centre for q in v[3:]) and v[0] > v[1] > v[2] > max(v[3:])
    assert math.isnan(limit.mistakes(np.inf, .05)) and math.isnan(limit.mistakes(.9, .05))


def test_the_ratio_compares_what_is_lost_with_what_is_won():
    x, wrong = np.array([-1., -1, -2, 6, 2]), np.array([False, False, False, True, True])
    assert limit.ratio(x, wrong) == 2 and limit.ratio(np.abs(x), wrong) == np.inf
