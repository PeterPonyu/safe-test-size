"""For a reader with two models and a validation set: how large must the test set be, and what does a small one really say?"""
import math

import numpy as np

from . import decide, law
from .resample import cutoffs


def plan(loss_a, loss_b, alpha=.005):
    """Per-example losses of two models on the same validation rows. -> what a paired t-test on a new test set needs."""
    x = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    flip = x.mean() < 0
    x = -x if flip else x
    s = x.std()
    d = law.reversal(x)
    return dict(better='a' if flip else 'b', examples=len(x), z=float(x.mean() / s * math.sqrt(len(x))), delta=float(x.mean() / s),
                skewness=float((((x - x.mean()) / s) ** 3).mean()), d_star=d, smallest_size=law.size(d, alpha) if d == d else 0., alpha=alpha)


def verdict(test_a, test_b, validation_a, validation_b, alpha=.005, seed=0):
    """A small test set judged twice: by the usual paired t-test, and with cut-offs borrowed from the validation losses."""
    x, ref = (np.asarray(a, float) - np.asarray(b, float) for a, b in ((test_a, test_b), (validation_a, validation_b)))
    n = len(x)
    t = float(x.mean() / max(x.std(ddof=1), 1e-9) * math.sqrt(n))
    c = float(cutoffs(n, (alpha,))[0])
    lo, hi = (float(v[0]) for v in decide.borrowed_cutoffs(ref, n, (alpha,), seed=seed))

    def say(low, high):
        return 'b is better' if t > high else 'a is better' if t < low else 'undecided'
    return dict(n=n, t=t, usual=say(-c, c), usual_cutoffs=(-c, c), borrowed=say(lo, hi), borrowed_cutoffs=(lo, hi))


CLEAR, LEAST, MANY = 3, 100, 1000                    # standard errors; rows below which there is no answer; rows below which it comes with a warning


def read(csv):
    """Two columns of numbers with a header. -> their names, losses of a, losses of b"""
    import pandas as pd
    try:
        d = pd.read_csv(csv)
    except (OSError, ValueError) as e:
        raise SystemExit(f'cannot read {csv}: {e}') from None
    if d.shape[1] < 2:
        raise SystemExit('the file needs two columns of per-example losses, one per model')
    a, b = (pd.to_numeric(d[c], errors='coerce').to_numpy(float) for c in d.columns[:2])
    odd = int((~np.isfinite(a) | ~np.isfinite(b)).sum())
    if odd:
        raise SystemExit(f'{odd} rows hold something other than two finite numbers; the first line has to name the models')
    if len(a) < LEAST:
        raise SystemExit(f'{len(a)} examples are too few: at least {LEAST} are needed, because rare large losses decide the answer')
    if np.ptp(a - b) == 0:
        raise SystemExit('the two models differ by the same amount on every example; there is nothing to test')
    return d.columns[:2], a, b


def main(csv, alpha):
    (name_a, name_b), a, b = read(csv)
    r = plan(a, b, alpha)
    print(f'{name_a if r["better"] == "a" else name_b} has the smaller mean loss on {r["examples"]:,} examples ({r["z"]:.1f} standard errors)')
    if r['z'] < CLEAR:
        print('  the order is not clear on these examples, so what follows is only a rough guide')
    if r['examples'] < MANY:
        print(f'  fewer than {MANY:,} examples may miss the rare large losses, and then the size below is too small')
    if r['smallest_size']:
        print(f'  at p < {alpha:g}, a paired t-test on fewer than {math.ceil(r["smallest_size"])} examples is more likely to name the wrong model than the right one')
    else:
        print(f'  no reversal: a significant paired t-test at p < {alpha:g} is more likely right than wrong at any size')
    print('  this holds for test examples from the same source as these losses; somewhere else the losses change, and the answer with them')
    return 0
