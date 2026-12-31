"""Numbers for the figures that need test sets to be drawn again. Kept in results/figures.

python figures/prepare.py story [data arm worse better]     one pair: 1,000 test sets per size, rates, phase maps as trained and recalibrated
python figures/prepare.py gallery [experiment]               a small phase map for every affected pair
python figures/prepare.py skin                                skin images: the tests on the affected pairs at the sizes of the other studies
python figures/prepare.py ratio                               counting rule: what the worse model loses on its mistakes, for one gained elsewhere, in every affected pair
python figures/prepare.py sizes                               safe sizes study by study, in examples and in mistakes (after `ratio`)
python figures/prepare.py skewed                              the exact case with ten and twenty examples: eight million test sets each
WORK=30 makes a quick draft (million example draws per size; 400 is the final quality).
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smallsets import analyse, law, resample, stages, store  # noqa: E402
from smallsets.losses import log_loss  # noqa: E402

OUT = store.RESULTS / 'figures'
SIZES = np.unique(np.round(np.geomspace(4, 1280, 44)).astype(int))
EDGES = np.geomspace(.06, 8, 61)
WALL = (10, 30, 100, 400)
WORK, HANDS = int(float(os.environ.get('WORK', 400)) * 1e6), 8


def _one_size(job):
    x, n, work = job
    H, B = resample.fan(x, [n], EDGES, work=work, most=20_000_000)
    return H[0], B[0]


def fans(*xs, work=WORK, sizes=SIZES):
    """Phase maps of several loss differences, all sizes at once on eight cores. -> [(counts [size, direction, bin], draws per size), ...]"""
    with ProcessPoolExecutor(HANDS) as pool:
        r = list(pool.map(_one_size, [(x, int(n), work) for x in xs for n in sizes[::-1]]))
    k = len(sizes)
    return [(np.array([h for h, _ in r[i * k:(i + 1) * k]])[::-1], np.array([b for _, b in r[i * k:(i + 1) * k]])[::-1]) for i in range(len(xs))]


def difference(data, arm, worse, better, version='as trained', pool='held'):
    """Loss of `worse` minus loss of `better` on every held-out row, and on every calibration row."""
    names, p_cal, p, y_cal, y, _, _ = stages.probabilities(data, arm, version, pool)
    i, j = names.index(worse), names.index(better)
    L, C = log_loss(p[:, [i, j]], y), log_loss(p_cal[:, [i, j]], y_cal)
    return L[:, 0] - L[:, 1], C[:, 0] - C[:, 1]


def affected(experiment='census', arm='log loss', version='as trained'):
    """The affected pairs of an experiment, by the size at which the reversal stops."""
    from smallsets import __main__ as m
    k = analyse.with_cases(*(m.gather(experiment, t) for t in ('pairs', 'counts')))
    k = k[(k.arm == arm) & (k.version == version) & k.case]
    return k.sort_values(['law_0.005', 'data', 'worse', 'better'], na_position='first').reset_index(drop=True)


def middle(experiment='census', arm='log loss'):
    """The pair the figures follow is not picked: it is the affected pair with the median size."""
    k = affected(experiment, arm)
    return tuple(k.iloc[(len(k) - 1) // 2][['data', 'arm', 'worse', 'better']])


def story(data, arm, worse, better):
    x, reference = difference(data, arm, worse, better)
    z, _ = difference(data, arm, worse, better, 'recalibrated')
    turned = z.mean() < 0
    z = -z if turned else z
    out = dict(pair=np.array([data, arm, worse, better]), turned=turned, x=x, reference=reference, first=np.random.default_rng(0).permutation(len(x))[:400], sizes=SIZES, edges=EDGES,
               d_star=law.reversal(x), d_star_recalibrated=law.reversal(z))
    out['size'] = [law.size(out['d_star'], a) for a in resample.ALPHAS]
    (out['fan_trained'], out['fan_draws']), (out['fan_recalibrated'], _) = fans(x, z)
    wall, rates = [], []
    for n in WALL:
        t = resample.t_values(x, n, 1000, seed=1)
        wall.append([[int((t < -c).sum()), int((t > c).sum())] for c in resample.cutoffs(n)])
    for n in resample.SIZES:
        t = resample.t_values(x, n, min(2_000_000, max(20_000, WORK // 4 // n)), seed=2)
        rates.append([[float((t < -c).mean()), float((t > c).mean())] for c in resample.cutoffs(n)])
    out |= dict(wall_sizes=WALL, wall=wall, rate_sizes=resample.SIZES, rates=rates)
    store.save_arrays(OUT / 'story.npz', **{k: np.asarray(v) for k, v in out.items()})
    print(data, arm, worse, better, 'd*', out['d_star'], 'n*', out['size'], 'recalibrated: d*', out['d_star_recalibrated'], 'order turned' if turned else '')


def gallery(experiment='census'):
    """A small phase map for every affected pair, largest size last."""
    k, sizes = affected(experiment), SIZES[::2]
    xs = [difference(*q)[0] for q in k[['data', 'arm', 'worse', 'better']].itertuples(index=False)]
    made = fans(*xs, work=WORK // 4, sizes=sizes)
    store.save_arrays(OUT / 'gallery.npz', pairs=k[['data', 'worse', 'better']].to_numpy(str), d_star=k.d_star.to_numpy(), size=k['law_0.005'].to_numpy(), sizes=sizes, edges=EDGES,
                      maps=np.array([m for m, _ in made]))
    print(len(k), 'maps')


def _skin_pair(job):
    from smallsets import decide
    x, ref, key = job
    return [dict(zip(('score', 'worse', 'better'), key)) | dict(test=test, n=n, alpha=a, draws=B, wrong=int(W[k, 0]), right=int(W[k, 1]))
            for n in analyse.SMALL for test, (W, B) in decide.judge(x, n, ref, slow_draws=0).items() for k, a in enumerate((.05, .005))]


def skin():
    """Skin images: the results in results/masks hold the tests at 25, 62 and 223 photographs; the other studies are judged at 10, 20 and 50."""
    import pandas as pd
    from smallsets import more
    from smallsets import skin as study
    from smallsets.__main__ import gather
    pairs, counts, s = gather('masks', 'pairs'), gather('masks', 'counts'), more.stored('skin')
    clear = pairs[pairs.z_blocks >= analyse.CLEAR_BLOCKS].set_index(study.KEY).index
    bad = study.mostly_wrong(counts, sizes=analyse.SMALL)
    names, cal, jobs = [str(n) for n in s['names']], s['calibration'], []
    for kind, a, b in bad[bad.any(axis=1) & bad.index.isin(clear)].index:
        d = s[kind][:, names.index(a)].astype(float) - s[kind][:, names.index(b)]
        jobs.append((d[~cal], d[cal], (kind, a, b)))
    with ProcessPoolExecutor(HANDS) as pool:
        t = pd.DataFrame([r for q in pool.map(_skin_pair, jobs) for r in q])
    t.to_csv(OUT / 'skin.csv', index=False)
    print(len(jobs), 'affected pairs,', len(t), 'rows')


def _ratios(job):
    from smallsets import limit, mistakes as rule
    data, kind, pairs = job
    L, W, names, _ = rule.read(data, kind)
    names, out = [str(m) for m in names], []
    for a, b in pairs:
        i, j = names.index(a), names.index(b)
        x, wrong = L[:, i].astype(float) - L[:, j], W[:, i].astype(bool)
        out.append(dict(data=data, worse=a, better=b, mistakes=float(wrong.mean()), ratio=limit.ratio(x, wrong), ahead=float((x[wrong] < 0).mean())))      # ahead: share of its mistakes on which the better model loses even more
    return out


def ratio():
    """Every affected pair of the six studies with a count of mistakes: how much the worse model loses on its mistakes for one it wins on all other examples"""
    import pandas as pd
    from mistakes import STUDIES, study
    kinds, jobs = dict(failures='yes or no', census='yes or no', tables='yes or no', photos='photographs', chat='questions', campaigns='views'), []
    for name, *_ in STUDIES:
        if name in kinds:
            k = study(name)[0]
            jobs += [(name, data, [q[1:] for q in g.index]) for data, g in k[k.case].groupby(level=0)]
    with ProcessPoolExecutor(HANDS) as pool:
        got = pool.map(_ratios, [(data, kinds[name], pairs) for name, data, pairs in jobs])
        t = pd.DataFrame([dict(study=name) | r for (name, *_), rows in zip(jobs, got) for r in rows])
    t.to_csv(OUT / 'ratio.csv', index=False)
    print(len(t), 'affected pairs,', int(np.isfinite(t.ratio).sum()), 'with a ratio')


def mistaken():
    """The four further studies in which a mistake is defined: how often the worse model of each demanding pair is mistaken, on the rows on which the study compares the two"""
    import pandas as pd
    from beyond import cases
    from smallsets import forecasters, more, stages
    from smallsets import mistakes as rule
    out = []

    def add(study, k, names, wrong):
        out.extend(dict(study=study, data=r.data, tested=r.tested, worse=r.worse, better=r.better, mistakes=float(wrong[:, names.index(r.worse)].mean())) for r in k.itertuples())
    for name, kind in (('photos-hard', 'photographs'), ('questions', 'questions')):
        _, wrong, names, _ = rule.read(name, kind)
        add(name, cases(name)[0], [str(m) for m in names], wrong)
    for (home, away), k in cases('shift')[0].groupby(['data', 'tested']):                  # trained in one state, tested in another
        names, _, p, _, y, *_ = stages.probabilities(home, 'log loss', 'as trained', away)
        add('shift', k, names, np.where(np.asarray(y)[:, None] == 1, p, 1 - p) < .5)
    s = more.stored('forecasters')
    who, s = [str(n) for n in s['names']], {q: s[q] for q in ('p', 'y', 'block', 'event')}
    for r in cases('forecasters')[0].itertuples():                                         # the questions that both answered, as `forecasters.common` finds them
        i, j = sorted((who.index(r.worse), who.index(r.better)))
        rows = np.flatnonzero(~np.isnan(s['p'][:, [i, j]]).any(axis=1))
        rows = np.sort(rows[np.unique(s['event'][rows], return_index=True)[1]])
        P, y, _, _, held = forecasters.splits(s, i, j, rows, .25, 3)
        wrong = np.where(y[held][:, None] == 1, P[held], 1 - P[held]) < .5
        out.append(dict(study='forecasters', data=r.data, tested=r.tested, worse=r.worse, better=r.better, mistakes=float(wrong[:, [i, j].index(who.index(r.worse))].mean())))
    t = pd.DataFrame(out)
    t.to_csv(OUT / 'mistaken.csv', index=False)
    print(len(t), 'demanding pairs of', t.study.nunique(), 'studies')


def sizes():
    """Safe sizes of the demanding pairs, study by study: the middle and the middle 80 % of the pairs; smallest to largest where there are fewer than ten"""
    import json

    import pandas as pd
    from beyond import NAMES, cases
    r, more_of, rows = pd.read_csv(OUT / 'ratio.csv'), pd.read_csv(OUT / 'mistaken.csv'), {}
    for name in NAMES:
        k, rows[name] = cases(name)[0], {}
        ends = [.1, .5, .9] if len(k) >= 10 else [0, .5, 1]
        for a in (.005, .05):
            rows[name][f'{a}'] = [float(v) for v in k[f'observed_{a}'].quantile(ends).round(6)]
            if name in set(r.study):
                x = k.merge(r[r.study == name][['data', 'worse', 'better', 'mistakes']], on=['data', 'worse', 'better'] if name != 'campaigns' and 'data' in k else ['worse', 'better'])
                assert len(x) == len(k), (name, len(x), len(k))
                rows[name][f'mistakes {a}'] = [float(v) for v in (x[f'observed_{a}'] * x.mistakes).quantile(ends)]
            elif name in set(more_of.study):
                x = k.merge(more_of[more_of.study == name].drop(columns='study'), on=['data', 'tested', 'worse', 'better'])
                assert len(x) == len(k), (name, len(x), len(k))
                rows[name][f'mistakes {a}'] = [float(v) for v in (x[f'observed_{a}'] * x.mistakes).quantile(ends)]
    (OUT / 'sizes.json').write_text(json.dumps(rows, indent=1) + '\n')
    print(len(rows), 'studies')


def _skewed(job):
    n, seed, sets = job
    x = np.random.default_rng([n, seed]).exponential(size=(sets, n)) - .9
    return x.mean(1) / x.std(1, ddof=1)


def skewed(sets=8_000_000, parts=16):
    """The exact case beyond two examples: of the test sets with the largest |t|, how many name the worse model? Loss differences: exponential, shifted to a mean of 0.1."""
    rows = ['n,issued,wrong,sets']
    for n in (10, 20):
        with ProcessPoolExecutor(HANDS) as pool:
            t = np.concatenate(list(pool.map(_skewed, [(n, k, sets // parts) for k in range(parts)])))
        size = np.sort(np.abs(t))
        for share in (50, 25, 10, 2):
            far = np.abs(t) >= size[round(len(t) * (1 - share / 100))]
            rows.append(f'{n},{share},{100 * (t[far] < 0).mean():.3f},{sets}')
    (OUT / 'skewed.csv').write_text('\n'.join(rows) + '\n')
    print('\n'.join(rows))


if __name__ == '__main__':
    what, *rest = sys.argv[1:]
    {'story': lambda: story(*(rest or middle())), 'gallery': lambda: gallery(*rest), 'skin': skin, 'ratio': ratio, 'mistaken': mistaken, 'sizes': sizes, 'skewed': skewed}[what]()
