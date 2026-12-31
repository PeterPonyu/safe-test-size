"""Published image classifiers on two sets of photographs: ordinary ones (ImageNet-V2) and hard ones (ImageNet-A). The same models, so only their confidence differs.

develop    outputs of all classifiers for one set of photographs -> log loss of every photograph, as published and recalibrated on a quarter of them
photos     paired t-tests between classifiers on small sets of photographs
photofix   the test with borrowed cut-offs, for the pairs with a clear order

The outputs come from `sources/run_images.py`, which needs a graphics card. Which classifiers: `sources/images.json`, by the rule in `sources/make_images.py`.
"""
import os
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import decide, more, score
from .analyse import clear_pairs, tables
from .losses import CLIP
from .resample import SIZES, tournament

CODE = {'develop': ('images', 'more'), 'photos': ('images', 'more', 'resample', 'law', 'analyse'), 'photofix': ('images', 'more', 'decide', 'analyse')}
PREPARES = ('develop',)
HOME = Path(os.environ.get('DATA_FOLDER', 'data')) / 'image-classifiers'
SOURCE = Path(__file__).parent / 'sources/images.json'
SETS = {'photos': 'imagenet-v2', 'photos-hard': 'imagenet-a'}
PARTS, NEIGHBOURS = 16, 10                                       # jobs for the repaired test; classes with neighbouring numbers form a block (dogs next to dogs)


def listed():
    return json.loads(SOURCE.read_text())['models'] if SOURCE.exists() else []


def outputs(name):
    return HOME / 'outputs' / SETS[name]


def ready(name):
    return bool(listed()) and all((outputs(name) / f'{m["name"]}.npz').exists() for m in listed())


def develop(name, calibrate=.25, clip=CLIP, seed=3):
    """One file per classifier: `z` (photographs x classes), the same photographs and classes in every file. A quarter calibrates."""
    files = sorted(outputs(name).glob('*.npz'))
    gold = np.load(files[0])['gold'].astype(int)
    p = np.random.default_rng(seed).permutation(len(gold))
    cal, r = np.sort(p[:round(calibrate * len(p))]), np.arange(len(gold))
    plain, fixed, wrong, factor, promised = [], [], [], [], []
    for f in files:
        with np.load(f) as a:
            if (a['gold'] != gold).any():
                raise ValueError(f'{f.name} was made with other photographs')
            z, classes = a['z'].astype(float), a['classes']
        z -= z.max(1, keepdims=True)
        factor.append(more.temperature(z[cal], gold[cal]))
        for b, keep in ((1., plain), (factor[-1], fixed)):
            keep.append(-np.log(np.clip(more.softmax(b * z)[r, gold], clip, 1 - clip)))
        q = more.softmax(z)
        wrong.append(z.argmax(1) != gold)
        promised.append(float((q * -np.log(np.clip(q, clip, 1 - clip))).sum(1)[np.setdiff1d(r, cal)].mean()))
    mark = np.zeros(len(gold), bool)
    mark[cal] = True
    return (dict(names=np.array([f.stem for f in files]), plain=np.array(plain, np.float32).T, fixed=np.array(fixed, np.float32).T, wrong=np.array(wrong).T, factor=np.array(factor), promised=np.array(promised),
                 calibration=mark, block=np.unique(classes[gold] // NEIGHBOURS, return_inverse=True)[1].astype(np.int16)), {'classifiers': len(files), 'photographs': len(gold), 'classes': int(z.shape[1])})


def photos(name, sizes=SIZES, versions=more.VERSIONS, draws=None):
    s = more.stored(name)
    names, cal = [str(n) for n in s['names']], s['calibration']
    pairs, counts, extra = [], [], []
    for version in versions:
        L = s['plain' if version == 'as trained' else 'fixed'].astype(float)
        t = tables(L[~cal], L[cal], names, s['block'][~cal], tournament(L[~cal], sizes, **({'draws': lambda n: draws} if draws else {})))
        tag = dict(data=name, tested=name, score='log loss', arm='image classifiers', version=version)
        for q, keep in zip(t, (pairs, counts)):
            keep.append(q.assign(**tag)[[*tag, *q.columns]])
        extra += [tag | dict(model=m, loss=L[~cal, k].mean(), error=float(s['wrong'][~cal, k].mean()), slope=float(s['factor'][k]), promised=float(s['promised'][k])) for k, m in enumerate(names)]
    return {'pairs': more.stack(pairs), 'counts': more.stack(counts), 'models': pd.DataFrame(extra)}


def photofix(name, part=0, of=1, sizes=(10, 20, 50), draws=200_000):
    s = more.stored(name)
    names, cal, L, rows = [str(n) for n in s['names']], s['calibration'], s['plain'].astype(float), []
    for q in clear_pairs(L[~cal], names, s['block'][~cal])[part::of]:
        x, ref = (L[k, q['i']] - L[k, q['j']] for k in (~cal, cal))
        for n in sizes:
            for test, (W, B) in decide.judge(x, n, ref, draws=draws, slow_draws=0).items():
                rows += [dict(data=name, tested=name, arm='image classifiers', version='as trained', worse=q['worse'], better=q['better'], z_blocks=q['z_blocks'],
                              test=test, n=n, alpha=a, draws=B, wrong=W[k, 0], right=W[k, 1]) for k, a in enumerate((.05, .005))]
    return {'tests': pd.DataFrame(rows)}


def affected(pairs, counts):
    """Share of clear pairs that are mostly wrong at 10, 20 and 50 photographs, per cent."""
    p, c = (t.assign(arm='log loss', score='log loss') for t in (pairs, counts))
    r = more.judged(p, c)
    return {int(n[4:]): float(v) for n, v in r['mean'].items()} if r else {10: 0., 20: 0., 50: 0.}


def compare(ordinary, hard, say=print):
    """The same classifiers on both sets (CRITERIA.md): at least twice as many affected pairs on the hard photographs, each set at its worst size. -> 0 if it holds"""
    a, b = affected(*ordinary), affected(*hard)
    ok = max(b.values()) >= score.MOSTLY_WRONG and max(b.values()) >= 2 * max(a.values())
    say('affected pairs at 10, 20, 50 photographs: ordinary ' + ', '.join(f'{v:.1f} %' for v in a.values()) + ' | hard ' + ', '.join(f'{v:.1f} %' for v in b.values()))
    say(f'at least twice as many on the hard photographs: {"met" if ok else "missed"}')
    return 0 if ok else 1
