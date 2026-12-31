"""One figure for each experiment on published results: base models and instruct models on exam questions, forecasting methods on series.
All compare many competitors on one large data set, so every pair fits into one square.

python figures/later.py questions|chat|series          after ./run go questions|chat|series
"""
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from census import LEVEL, SILENT, SMALLEST, by_size, sides_key  # noqa: E402
from checks import bad, pick  # noqa: E402
from kept import kept  # noqa: E402
from look import GREY, INK, PAGE, RULE, SIDES, WRONG, WRONG_TINT, Page, Polygon, key_row, log_ticks, soft_grid, tell  # noqa: E402
from smallsets import analyse, more, store  # noqa: E402
from smallsets.__main__ import gather  # noqa: E402
from smallsets.losses import CLIP  # noqa: E402

FIGURE = {'questions': 'language-models', 'chat': 'chat-models', 'series': 'forecasts'}
ACROSS = {'questions': 'Test questions', 'chat': 'Test questions', 'series': 'Test series'}
VERSIONS = ('as trained', 'recalibrated')


ENTRANT = {'118': 'Smyl', '245': 'Montero-Manso', '238': 'Doornik', '069': 'Fiorucci', '036': 'Petropoulos', '132': 'Roubinchtein', '082': 'Talagala', '251': 'Ibrahim', '218': 'Iqbal', '024': 'Reilly',
           '030': 'Wainwright', '239': 'Segura-Heras', '211': 'Trotta', '244': 'Alves Santos', '227': 'Svetunkov', '252': 'Selamlar', '255': 'Taylan', '009': 'Yapar', '253': 'Çetin', '256': 'Yilmaz'}      # first authors, from the competition's own list


def billions(name):
    """The parameters of a language model in billions, as its name or its makers give them; None if neither does."""
    s = name.split('/')[-1].lower()
    known = {'mixtral-8x7b': '47', 'dbrx': '132', 'openchat-3.5': '7', 'c4ai-command-r': '35', 'phi-3-mini': '3.8', 'phi-2': '2.7', 'phi-1_5': '1.3'}
    if hit := [v for k, v in known.items() if k in s]:
        return hit[0]
    hit = re.search(r'(\d+(?:[._]\d+)?)b(?![a-z0-9])', s)
    return hit and hit[1].replace('_', '.')


def labels(order):
    """Language models: their place in log loss and their size, "18 (1.3B)". Forecasting methods: the first author."""
    return {m: ENTRANT.get(m[6:], m) if m.startswith('entry ') else f'{k} ({billions(m)}B)' if ('/' in m or '-' in m) and billions(m) else f'{k}' if '/' in m else m for k, m in enumerate(order, 1)}


def square(ax, pairs, counts, order):
    """Lower triangle: as published. Upper: recalibrated. The best competitor comes first."""
    from matplotlib.colors import to_rgb
    K, seen = len(order), {}
    img, at = np.ones((K, K, 3)), {m: k for k, m in enumerate(order)}
    for version in VERSIONS:
        p, c = pairs[(pairs.version == version) & (pairs.z_blocks >= analyse.CLEAR_BLOCKS)], counts[(counts.version == version) & (counts.n == SMALLEST) & (counts.alpha == LEVEL)]
        both = p.merge(c.assign(share=analyse.share(c))[['worse', 'better', 'share']], on=['worse', 'better'])
        for r in both.itertuples():
            a, b = sorted((at[r.worse], at[r.better]))
            img[(b, a) if version == 'as trained' else (a, b)] = to_rgb(SILENT) if np.isnan(r.share) else SIDES(r.share)[:3]
        seen[version] = dict(clear=len(both), red=int((both.share > .5).sum()), silent=int(both.share.isna().sum()))
    ax.imshow(img, extent=(0, K, K, 0), interpolation='none', aspect='auto', zorder=1)
    for k in range(1, K):
        ax.plot([k, k], [0, K], color='white', lw=.5, zorder=2)
        ax.plot([0, K], [k, k], color='white', lw=.5, zorder=2)
    ax.plot([0, K], [0, K], color=GREY, lw=.5, zorder=3)
    ax.set(xlim=(0, K), ylim=(K, 0), xticks=[], yticks=[])
    for s in ax.spines.values():
        s.set(visible=True, color=RULE, lw=.6)
    return seen


@kept
def promised(what):
    """The log loss every language model expects of itself on the questions that are not used for recalibration: no answer key is needed."""
    s = more.stored(what)
    held = np.split(np.random.default_rng(3).permutation(len(s['gold'])), [round(.25 * len(s['gold']))])[1]          # the split of `more.answers`
    p = more.softmax(s['logp'][held].astype(float))
    return dict(zip((str(m) for m in s['names']), -(p * np.log(np.clip(p, CLIP, 1 - CLIP))).sum(-1).mean(0))), len(held)


def stripes(ax, K):
    for k in range(0, K, 2):
        ax.axhspan(k, k + 1, color='#f6f7f8', lw=0, zorder=0)
    ax.set(ylim=(K, 0), yticks=[])
    ax.spines['left'].set_visible(False)


def promise(ax, order, expects, loss, wins):
    """On the rows of the map: the loss a model promises (open) and the loss it has (filled). Red: it wins wrongly."""
    stripes(ax, len(order))
    for k, m in enumerate(order):
        color = WRONG if wins[m] else '#7d8790'
        ax.plot([expects[m], loss[m]], [k + .5] * 2, color=color, lw=1.3, zorder=2, solid_capstyle='butt')
        ax.plot([expects[m]], [k + .5], 'o', ms=3.4, mfc='white', mec=color, mew=.9, zorder=3)
        ax.plot([loss[m]], [k + .5], 'o', ms=3.8, color=color, mew=0, zorder=4)
    ax.set_xlabel('Log loss', labelpad=1)


def factors(ax, order, slope, wins):
    """On the rows of the map: by how much a method's intervals have to be widened. Red: it wins wrongly, the larger the dot the more often."""
    stripes(ax, len(order))
    ax.axvline(1, color=INK, lw=.7, ls=(0, (3, 2)), zorder=1)
    for k, m in enumerate(order):
        ax.plot([slope[m]], [k + .5], 'o', ms=2.6 + 1.1 * np.sqrt(wins[m]), color=WRONG if wins[m] else '#a9b1b9', mew=0, zorder=3, clip_on=False)
    lo, hi = min(.8, *slope.values()) / 1.15, max(1.25, *slope.values()) * 1.15
    ax.set(xscale='log', xlim=(lo, hi))
    marks = [v for v in (.1, .25, .5, .75, 1, 1.5, 2, 4) if lo <= v <= hi]
    ax.set_xticks(marks, [f'{v:g}' for v in marks])
    ax.minorticks_off()
    ax.set_xlabel('Width factor', labelpad=1)


def every_pair(ax, pairs, counts, cases, version):
    """One line per clear pair: the share of significant results that name the worse one. Red: affected pairs; circles: the size computed for them."""
    k = ['worse', 'better']
    clear = pairs[(pairs.version == version) & (pairs.z_blocks >= analyse.CLEAR_BLOCKS)]
    c = counts[(counts.version == version) & (counts.alpha == LEVEL)].merge(clear[k], on=k)
    c = c.assign(share=100 * analyse.share(c)).dropna(subset='share').sort_values('n')
    hit = cases[cases.version == version].set_index(k)['law_0.005']
    ax.axhline(50, color=INK, lw=.7, ls=(0, (3, 2)), zorder=1)
    for pair, q in c.groupby(k):
        red = pair in hit.index
        ax.plot(q.n, q.share, color=WRONG if red else '#aab4bd', lw=1.3 if red else .5, alpha=1 if red else .6, zorder=3 if red else 2)
        if red and np.isfinite(hit[pair]):
            ax.plot([hit[pair]], [50], 'o', ms=4, mfc='white', mec=WRONG, mew=1, zorder=4)
    ax.set(xscale='log', xlim=(4.7, 1400), ylim=(-3, 103), yticks=[0, 50, 100])
    log_ticks(ax.xaxis, [5, 20, 100, 1000])
    ax.set_ylabel('Worse named (%)', labelpad=1)


def surer():
    """The recalibrated models against copies made surer or less sure: demanding pairs (%) by calibration slope at 10, 20 and 50 questions"""
    p, c = gather('questions-surer', 'pairs'), gather('questions-surer', 'counts')
    s = {v: bad(pick(p, slope=v), pick(c, slope=v)) for v in sorted(p.slope.unique())}
    return {f'{v:g}': [round(float(q), 5) for q in r[0]] + [r[1], r[2]] for v, r in s.items()}


def draw(what):
    pairs, counts, models = (gather(what, t) for t in ('pairs', 'counts', 'models'))
    if not len(pairs):
        raise SystemExit('no two competitors have a clear order, so there is nothing to draw')
    plain = models[models.version == 'as trained'].sort_values('loss')
    order, K, loss = list(plain.model), len(plain), dict(zip(plain.model, plain.loss))
    k = analyse.with_cases(pairs, counts)
    k = k[k.case]
    wins = k[k.version == 'as trained'].worse.value_counts().reindex(order, fill_value=0)
    P = Page(PAGE, 3.12)
    top = P.canvas(z=5)
    P.title('A', 'Every pair', .02, .13)
    sides_key(P, 1.12, .1)
    x = 1.12
    for words, corners in (('as published', ((0, 0), (0, 1), (1, 1))), ('recalibrated', ((0, 0), (1, 0), (1, 1)))):
        top.add_patch(Polygon([(x + .1 * u, .235 + .1 * v) for u, v in corners], fc=INK, clip_on=False))
        top.text(x + .15, .289, words, size=8, va='center')
        x += .92
    x0, y0, w, h, more_told = 1.2, .42, 2.24, 2.32, {}
    seen, names = square(P.axes(x0, y0, w, h), pairs, counts, order), labels(order)
    for r, m in enumerate(order):
        P.text(x0 - .05, y0 + (r + .5) * h / K, names[m], size=8, ha='right', va='center')
    if any(v['silent'] for v in seen.values()):
        key_row(top, 2.86, .29, [('undecided', SILENT, 'bar')])
    ax = P.axes(3.6, y0, 1.12, h)
    if what != 'series':
        P.title('B', 'Promise and truth', 3.5, .13)
        expects, n = promised(what)
        promise(ax, order, expects, loss, wins)
        top.plot([3.68], [.29], 'o', ms=3.4, mfc='white', mec=INK, mew=.9)
        top.text(3.75, .29, 'promised', size=8, va='center')
        top.plot([4.3], [.29], 'o', ms=3.8, color=INK, mew=0)
        top.text(4.37, .29, 'real', size=8, va='center')
        more_told = dict(questions=n, promised={m: float(expects[m]) for m in order}, loss={m: float(loss[m]) for m in order})
    else:
        P.title('B', 'Intervals', 3.5, .13)
        factors(ax, order, dict(zip(plain.model, plain.slope)), wins)
    P.title('C', 'As published', 4.86, .13)
    slope = dict(zip(plain.model, plain.slope))
    if what == 'questions' and list((store.RESULTS / 'questions-surer').glob('*.pairs.csv')):
        ax = P.axes(5.24, y0, 1.46, h)
        every_pair(ax, pairs, counts, k, 'as trained')
        ax.set_xlabel(ACROSS[what], labelpad=1)
        more_told['surer'] = surer()
        apart = lambda t: float(t[(t.version == 'as trained') & (t.arm == t.arm.iloc[0]) & (t.z_blocks >= analyse.CLEAR_BLOCKS)].delta.median())          # noqa: E731
        census = gather('census', 'pairs')
        more_told['apart'] = dict(here=round(apart(pairs), 5), census=round(apart(census[census.arm == 'log loss']), 5))
    else:
        ax = P.axes(5.24, .24, 1.46, 1.06)
        every_pair(ax, pairs, counts, k, 'as trained')
        ax.set_xticklabels([])
        P.title('D', 'Recalibrated', 4.86, 1.57)
        ax = P.axes(5.24, 1.68, 1.46, 1.06)
        every_pair(ax, pairs, counts, k, 'recalibrated')
        ax.set_xlabel(ACROSS[what], labelpad=1)
    P.save(FIGURE[what])
    r, small = k['law_0.005'] / k['observed_0.005'], {v: by_size(pairs, counts, pairs.arm.iloc[0], v) for v in VERSIONS}
    tell(FIGURE[what], competitors=K, n=SMALLEST, alpha=LEVEL, tiles=seen, curves={v: {int(n): round(float(b), 5) for n, b in c.items() if n <= 50} for v, c in small.items()},
         cases={v: int((k.version == v).sum()) for v in VERSIONS}, within=int(((r > .5) & (r < 2)).sum()), false_winners={m: int(c) for m, c in wins.items() if c},
         sizes={f'{q.worse} > {q.better}': round(float(v), 2) for q, v in zip(k.itertuples(), k['law_0.005']) if q.version == 'as trained'}, **more_told)


if __name__ == '__main__':
    draw(sys.argv[1])
