"""Other tests on the same small test sets: how often they name the wrong model, and how often the right one."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from look import GREY, INK, JADE, PAGE, PLUM, RIGHT, RIGHT_TINT, SOFT, WRONG, WRONG_TINT, Page, key_row, log_ticks, tell, width  # noqa: E402
from smallsets import decide, resample, score, store  # noqa: E402
from smallsets.__main__ import gather  # noqa: E402

ORDER = ('t-test', 'borrowed shape', 'sign flip', 'bootstrap t', 'Johnson', 'Hall', 'Wilcoxon', 'sign test')
LOUD = ORDER[:2]                                                            # the two that the text is about; the others are paler
ALPHA, SIZES, DOTS, N = .05, (10, 20, 50), (2.6, 3.9, 5.4), 10


def mix(color, share=.45):
    """A paler version of a colour on white."""
    from matplotlib.colors import to_rgb
    return tuple(share * c + 1 - share for c in to_rgb(color))


def cutoff_panel(P, x, y, w, h):
    """Where the cut-offs come from: t statistics of ten-example test sets when the two models are equally good, with the shape of the story's pair."""
    z = np.load(store.RESULTS / 'figures' / 'story.npz')
    ref, ax = z['reference'], P.axes(x, y, w, h)
    t = resample.t_values(ref - ref.mean(), N, 1_000_000)
    usual, (lo, hi) = resample.cutoffs(N, (ALPHA,))[0], (float(v[0]) for v in decide.borrowed_cutoffs(ref, N, (ALPHA,)))
    e = np.arange(-13, 6.01, .2)
    own, normal = (np.histogram(v, e)[0] / (len(v) * .2) for v in (t, np.random.default_rng(0).standard_t(N - 1, 1_000_000)))
    mid = (e[1:] + e[:-1]) / 2
    ax.axvspan(e[0], lo, color=WRONG_TINT, lw=0, zorder=0)
    ax.axvspan(hi, e[-1], color=RIGHT_TINT, lw=0, zorder=0)
    ax.fill_between(mid, normal, color='#d9dde1', lw=0, zorder=1)
    ax.plot(mid, own, color=PLUM, lw=1.3, zorder=3)
    top = max(own.max(), normal.max()) * 1.12
    for v in (-usual, usual):
        ax.plot([v, v], [0, top], color=GREY, lw=.9, ls=(0, (3, 2)), zorder=2)
    for v in (lo, hi):
        ax.plot([v, v], [0, top], color=JADE, lw=1.4, zorder=2)
    ax.set(xlim=(e[0], e[-1]), ylim=(0, top), yticks=[], xticks=[-12, -8, -4, 0, 4])
    ax.spines['left'].set_visible(False)
    ax.set_xlabel('t with equal models')
    return dict(usual=float(usual), low=lo, high=hi, beyond_low=100 * float((t < -usual).mean()), beyond_high=100 * float((t > usual).mean()))


def rows(P, x, y, w, h, table, side, color, ends, ticks):
    """One line per test, three dots for 10, 20 and 50 examples (the largest dot is 50). Wrong results are rare next to the worst test, so their axis is logarithmic."""
    ax = P.axes(x, y, w, h)
    if side == 'wrong':
        ax.axvline(score.NOMINAL, color=INK, lw=.7, ls=(0, (3, 2)), zorder=1)
    for k, test in enumerate(ORDER):
        if k % 2 == 0:
            ax.axhspan(k - .5, k + .5, color='#f6f7f8', lw=0, zorder=0)
        v = table[table.test == test].set_index('n')[side].reindex(SIZES)
        c = color if test in LOUD else mix(color)
        ax.plot(v, [k] * 3, color=c, lw=1.1, zorder=2)
        for q, z in zip(v, DOTS):
            ax.plot([q], [k], 'o', ms=z, color=c, mec='white', mew=.35, zorder=3, clip_on=False)
    ax.set(ylim=(len(ORDER) - .5, -.5), yticks=[])
    if side == 'wrong':
        ax.set_xscale('log')
        log_ticks(ax.xaxis, ticks)
    else:
        ax.set_xticks(ticks)
    ax.set_xlim(*ends)
    ax.spines['left'].set_visible(False)
    ax.set_xlabel(f'{side.capitalize()} (%)')
    return ax


def ceiling(v):
    """Ends of an axis from zero to just above v, and round ticks."""
    step = next(s for s in (.5, 1, 2, 2.5, 5, 10, 20, 25) if v / s <= 4)
    high = 1.06 * max(v, step)
    return (-.03 * high, high), np.arange(0, v + 1e-9, step)


def largest(tests, pairs, counts):
    """The worst single pair, affected or not, at any of the three sizes: per cent of test sets for which borrowed cut-offs name the wrong model."""
    k = score.rule(pairs, counts)['pairs'][['data', 'worse', 'better']]
    t = tests[(tests.arm == 'log loss') & (tests.version == 'as trained') & (tests.test == 'borrowed shape') & (tests.alpha == ALPHA) & tests.n.isin(SIZES)].merge(k, on=['data', 'worse', 'better'])
    return float((100 * t.wrong / t.draws).max())


def draw():
    results = [gather('remedies', 'tests'), gather('census', 'pairs'), gather('census', 'counts')]
    table = score.remedies(*results)
    table = table[(table.alpha == ALPHA) & table.n.isin(SIZES)]
    P = Page(PAGE, 2.12)
    top = P.canvas(z=5)
    P.title('A', 'Borrowed shape', .02, .13)
    key_row(top, .08, .3, [('Student', '#c4cad0', 'bar'), ('this pair', PLUM, '-')], gap=.1)
    n = cutoff_panel(P, .1, .42, 1.8, 1.3)
    y, h, left = .42, 1.3, 2.92
    for k, test in enumerate(ORDER):
        P.text(left - .07, y + (k + .5) * h / len(ORDER), test, size=8, ha='right', va='center')
    x = left
    for z, m in zip(DOTS, SIZES):
        top.plot([x + .03], [.3], 'o', ms=z, color=SOFT, mew=0)
        words = f'{m} examples' if m == SIZES[0] else f'{m}'
        top.text(x + .1, .304, words, size=8, va='center')
        x += .16 + width(words) + .06
    worst = (.75 * table.wrong.min(), 1.35 * table.wrong.max()), [t for t in (.1, .3, 1, 3, 10, 30) if table.wrong.min() < t < table.wrong.max()]
    for letter, words, group, x in (('B', 'Affected pairs', 'affected', left), ('C', 'Other pairs', 'other', left + 1.97)):
        P.title(letter, words, x if letter == 'C' else 2.06, .13)
        q = table[table.pairs == group]
        rows(P, x, y, .88, h, q, 'wrong', WRONG, *worst)
        rows(P, x + .98, y, .82, h, q, 'right', RIGHT, *ceiling(q.right.max()))
    P.save('remedies')
    tell('remedies', alpha=ALPHA, cutoffs=n, largest=largest(*results), **{g: {t: {str(m): [round(float(r.wrong), 5), round(float(r.right), 5)] for m, r in q.set_index('n')[['wrong', 'right']].iterrows()}
                                                    for t, q in table[table.pairs == g].groupby('test')} for g in ('affected', 'other')})


if __name__ == '__main__':
    draw()
