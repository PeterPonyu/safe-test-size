"""The repaired test between competitors that other groups published: cut-offs borrowed from the quarter of the questions that calibrates, small test sets
drawn from the rest. The three criteria for the borrowed shape in CRITERIA.md count, for the clear pairs and affected pairs of the study. Without an affected pair there is nothing to repair.
"""
import numpy as np
import pandas as pd

from . import decide, more, score
from .analyse import clear_pairs
from .losses import CLIP

CODE = {'repair': ('repair', 'more', 'decide', 'analyse', 'resample')}


def repair(name, sizes=(10, 20, 50), calibrate=.25, clip=CLIP, draws=200_000, seed=3):
    """Same questions, same split and same losses as `more.answers`, as published."""
    s = more.stored(name)
    z, gold, names = s['logp'].astype(float), s['gold'].astype(int), [str(n) for n in s['names']]
    cal, held = np.split(np.random.default_rng(seed).permutation(len(gold)), [round(calibrate * len(gold))])
    L = -np.log(np.clip(more.softmax(z)[np.arange(len(gold)), :, gold], clip, 1 - clip))
    rows = []
    for q in clear_pairs(L[held], names, s['block'][held]):
        x, ref = (L[part, q['i']] - L[part, q['j']] for part in (held, cal))
        for n in sizes:
            for test, (W, B) in decide.judge(x, n, ref, draws=draws, slow_draws=0).items():
                rows += [dict(data=name, tested=name, arm='language models', version='as trained', worse=q['worse'], better=q['better'], z_blocks=q['z_blocks'],
                              test=test, n=n, alpha=a, draws=B, wrong=W[k, 0], right=W[k, 1]) for k, a in enumerate((.05, .005))]
    return {'tests': pd.DataFrame(rows)}


def verdict(tests, pairs, counts, say=print):
    """-> 0 if all three conditions hold"""
    t, p, c = (v.assign(arm='log loss', score='log loss') for v in (tests, pairs, counts))              # the labels `score` looks for
    r = more.judged(p, c)
    if r is None or not len(r['cases']):
        say('no affected pair, so there is nothing to repair')
        return 1
    return 0 if score.show_remedies(t, p, c, say) else 1
