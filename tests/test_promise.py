"""The loss a model expects for itself, and the two criteria about it."""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from smallsets import promise, store
from smallsets.losses import log_loss

N = 200_000


def logistic(z):
    return 1 / (1 + np.exp(-z))


def test_the_promise_is_kept_by_honest_probabilities_only():
    rng = np.random.default_rng(0)
    z = rng.normal(-1.2, 1.1, N)
    y = rng.random(N) < logistic(z)
    honest, surer, humbler, rosy = logistic(z), logistic(3 * z), logistic(.4 * z), logistic(z - 1)
    p = np.stack([honest, surer, humbler, rosy], 1)
    said, had = promise.promised(p), log_loss(p, y).mean(0)
    assert abs(said[0] - had[0]) < .003                                               # what it promises is what it loses
    assert said[1] < said[0] and had[1] > had[0] + .1                                 # too extreme: promises less, loses more
    assert said[2] > had[2] > had[0]                                                  # too timid: promises more than it loses
    assert said[3] < said[0] and had[3] > had[0]                                      # not extreme, only biased towards the common outcome


def test_hand_made_promises():
    assert promise.promised([[.5, 0.], [.5, 1.]]) == pytest.approx([math.log(2), -.001 * math.log(.001) - .999 * math.log(.999)])
    k = pd.DataFrame([(1, 2, True), (3, 2, True), (1, 2, False), (3, 2, False), (4, 2, False)], columns=['promised_worse', 'promised_better', 'case'])
    assert promise.found(k) == (1, 2, 1, 3)


def tables(cases):
    """(home, place of testing, worse, better, mostly wrong?) -> pairs and counts as the engine writes them"""
    P, C = [], []
    for home, tested, worse, better, wrong in cases:
        tag = dict(data=home, tested=tested, score='log loss', arm='log loss', version='as trained', worse=worse, better=better)
        P.append(tag | {'z_blocks': 9., 'law_0.005': 30., 'observed_0.005': 30. if wrong else math.nan})
        C += [tag | dict(n=n, alpha=a, draws=100_000, wrong=900 if wrong else 10, right=100) for n in (10, 20, 50) for a in (.05, .005)]
    return pd.DataFrame(P), pd.DataFrame(C)


def test_the_prediction_reads_the_place_of_testing(tmp_path, monkeypatch):
    """`loud` is surer than `calm` in state b and less sure in state c. Reading the rows of the wrong state would turn the answers around."""
    monkeypatch.setattr(store, 'PREDICTIONS', tmp_path)
    sure, unsure = np.full(50, .05), np.full(50, .4)
    rows = {'calibrate': (sure, unsure), 'held': (unsure, sure), 'b': (sure, unsure), 'c': (unsure, sure)}
    np.savez(tmp_path / 'a.npz', names=np.array(['loud', 'calm']), **{f'{w}|log loss': np.stack(v, 1) for w, v in rows.items()}, **{f'y_{w}': np.zeros(50) for w in rows})
    got = {w: promise.found(promise.table(*tables([('a', w, 'loud', 'calm', True)]))) for w in ('a', 'b', 'c')}
    assert got == {'a': (0, 1, 0, 0), 'b': (1, 1, 0, 0), 'c': (0, 1, 0, 0)}            # tested at home means the held-out rows
    assert promise.found(promise.table(*tables([('a', 'c', 'loud', 'calm', True)])), 'home') == (1, 1, 0, 0)

    def decided(cases):
        said = []
        return promise.verdict('x', *tables(cases), said.append), [w for t in said[1:3] for w in ('met', 'missed') if w in t]
    hit, miss, quiet, noise = ('a', 'b', 'loud', 'calm', True), ('a', 'c', 'loud', 'calm', True), ('a', 'c', 'loud', 'calm', False), ('a', 'b', 'loud', 'calm', False)
    assert decided([hit, quiet]) == (0, ['met', 'met'])
    assert decided([miss, noise]) == (1, ['missed', 'missed'])
    assert decided([hit]) == (1, ['met', 'missed'])                                     # nothing to compare with is not a success
