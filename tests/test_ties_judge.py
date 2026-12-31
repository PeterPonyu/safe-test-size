"""The criteria for the cut-offs from a tie, on made-up tables"""
import numpy as np
import pandas as pd

from smallsets import ties, ties_judge as J


def table(tie=(1.5, 3.), student=(2.5, 2.), rest=(12., 14.), bad=0):
    rows = []
    for data, study, n in (('coverage-ca', 'census', 5), ('coverage-ca in coverage-ny', 'shift', 4), ('Higgs', 'tables', 3), ('income-ny', 'census', 3), ('chat', 'chat', 2)):
        for i in range(n + 6):
            hard = i < n
            for size in (10, 20, 50):
                for test, (w, r) in dict(tie=tie if hard else (.5, rest[0]), **{'t-test': student if hard else (.2, rest[1]), 'borrowed shape': (2., 2.5)}).items():
                    rows.append(dict(data=data, worse=f'w{i}', better='b', test=test, size=size, n=size, alpha=.05, draws=1000, wrong=10 * (w if not (bad and test == 'tie' and not hard) else 9), right=10 * r))
    cases = {'census': {('coverage-ca', f'w{i}', 'b') for i in range(5)} | {('income-ny', f'w{i}', 'b') for i in range(3)}, 'shift': {('coverage-ca in coverage-ny', f'w{i}', 'b') for i in range(4)},
             'tables': {('Higgs', f'w{i}', 'b') for i in range(3)}, 'chat': {('chat', f'w{i}', 'b') for i in range(2)}}
    return pd.DataFrame(rows), cases


def test_the_four_criteria():
    t, o = J.verdict(*table())
    assert all(o['statements'].values()) and o['demanding_pairs'] == dict(census=5, shift=4, tables=3, chat=2, forecasters=0, campaigns=0) and set(o['right']) == {'census', 'shift', 'tables'}
    assert not J.verdict(*table(tie=(2.6, 3.)))[1]['statements']['1 level'] and not J.verdict(*table(tie=(1., 1.9)))[1]['statements']['2 right winners']
    assert not J.verdict(*table(bad=1))[1]['statements']['3 single pairs'] and not J.verdict(*table(rest=(10., 14.)))[1]['statements']['4 price']


def test_studies_by_name():
    assert [J.study_of(d) for d in ('mobility-tx', 'income-ca in income-ny', 'KDDCup99', 'chat', 'campaigns')] == ['census', 'shift', 'tables', 'chat', 'campaigns']


def test_the_bound_is_checked_with_the_noise_of_the_draws():
    k = np.array(ties.KS)
    row = lambda f: dict(exponent=.05, root=.8, draws=1000, **{f'ever_{v}': f * np.exp(-.05 * v) for v in k}, **{f'leads_{v}': .1 for v in k})   # noqa: E731
    o = J.bound(pd.DataFrame([row(.9), row(1.01), row(1.5)]))
    assert o['pairs'] == 3 and o['comparisons'] == 21 and o['broken'] == 7                      # all seven of the third pair, none of the one that lies a hundredth above
