"""Groups of units that have nothing in common count as single units; groups of copies count as one unit each."""
import numpy as np

from smallsets import groups


def bold(n, seed=0, p=.1):
    """The worse model wins a little on nine units of ten and loses much on the others"""
    return np.where(np.random.default_rng(seed).random(n) < p, 2., -.12)


def test_unrelated_groups_change_nothing():
    x, few = bold(20000), lambda n: 20000
    grid = (10, 20, 30, 50, 70, 100, 150, 200, 300)
    one, *_ = groups.sizes(x, np.arange(20000) // 100, 1, grid=grid, draws=few)
    ten, *_ = groups.sizes(x, np.random.default_rng(1).integers(0, 200, 20000), 10, grid=grid, draws=few)
    assert 10 < one < 300 and abs(np.log(ten / one)) < .1


def test_copies_need_a_larger_test_set():
    x, few = np.repeat(bold(2000, 3), 10), lambda n: 20000
    grid = (10, 20, 30, 50, 100, 200, 300, 500, 1000)
    one, *_ = groups.sizes(x, np.arange(20000) // 10, 1, grid=grid, draws=few)
    ten, *_ = groups.sizes(x, np.arange(20000) // 10, 10, grid=grid, draws=few)
    assert ten > 2 * one                                # less than tenfold, because the test takes the copies for new units and is significant too early


def test_alike():
    rng = np.random.default_rng(5)
    home = np.repeat(np.arange(400), 50)
    x = rng.normal(size=400)[home] * np.sqrt(.2) + rng.normal(size=20000) * np.sqrt(.8)
    assert abs(groups.alike(x, home) - .2) < .03 and abs(groups.alike(rng.normal(size=20000), home)) < .01
    assert groups.alike(np.repeat(rng.normal(size=400), 50), home) > .999


def test_the_leader_at_the_tenth_failure():
    """The compiled count against a plain loop, with single units"""
    rng = np.random.default_rng(2)
    failed = rng.random(4000) < .2
    L = np.stack([np.where(failed, 1.6, .2), np.where(failed, 1.9, .15), np.where(failed, 1.7, .19)], 1) + rng.normal(size=(4000, 3)) * .3
    home = np.arange(4000) // 40
    order, length = np.argsort(home, kind='stable'), np.bincount(home)
    start = np.concatenate([[0], np.cumsum(length)[:-1]])
    W = groups._leaders(L, failed, order, start, length, home, 1, np.array([10]), 20000, 1)[0] / 20000
    ahead = 0
    for _ in range(4000):
        i = rng.integers(0, 4000, 400)
        i = i[:np.flatnonzero(np.cumsum(failed[i]) == 10)[0] + 1]
        ahead += L[i, 1].sum() < L[i, 0].sum()
    assert abs(W[1, 0] - ahead / 4000) < .035 and np.allclose(W + W.T + np.eye(3), 1)
