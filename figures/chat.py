"""Instruct models: training to follow instructions makes a language model surer than it should be, and small tests then name the other one. And forecasters of real events.

python figures/chat.py                  after ./run go chat, chat-repair and questions
python figures/chat.py events           after ./run go forecasters and forecasters-repair
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from census import LEVEL, SMALLEST, by_size, sides_key  # noqa: E402
from later import labels, promise, promised, square  # noqa: E402
from look import INK, PAGE, WRONG, Page, Polygon, log_ticks, soft_grid, tell  # noqa: E402
from smallsets import analyse, score  # noqa: E402
from smallsets.__main__ import decisive, gather  # noqa: E402

BASE = {'Meta-Llama-3-8B-Instruct': 'Meta-Llama-3-8B', 'Meta-Llama-3-70B-Instruct': 'Meta-Llama-3-70B', 'Mistral-7B-Instruct-v0.1': 'Mistral-7B-v0.1', 'Mixtral-8x7B-Instruct-v0.1': 'Mixtral-8x7B-v0.1',
        'gemma-2b-it': 'gemma-2b', 'gemma-7b-it': 'gemma-7b', 'Qwen1.5-1.8B-Chat': 'Qwen1.5-1.8B', 'Qwen1.5-7B-Chat': 'Qwen1.5-7B', 'Qwen1.5-14B-Chat': 'Qwen1.5-14B', 'Yi-34B-Chat': 'Yi-34B',
        'falcon-7b-instruct': 'falcon-7b', 'stablelm-2-zephyr-1_6b': 'stablelm-2-1_6b'}                            # base model of every instruct version by the same maker
CALM = '#7d8790'


def last(name):
    return name.split('/')[-1]


def table(what):
    m = gather(what, 'models')
    return m[m.version == 'as trained'].assign(model=lambda t: t.model.map(last)).set_index('model')


def arrows(ax, base, chat, wins):
    """From every base model (open) to its instruct version (filled): errors across, log loss up."""
    soft_grid(ax, 'both')
    for c, b in BASE.items():
        color = WRONG if wins[c] else CALM
        x, y = (100 * base.error[b], 100 * chat.error[c]), (base.loss[b], chat.loss[c])
        ax.annotate('', (x[1], y[1]), (x[0], y[0]), arrowprops=dict(arrowstyle='-', color=color, lw=1.1, shrinkA=2.4, shrinkB=0), zorder=2)
        ax.plot([x[0]], [y[0]], 'o', ms=4, mfc='white', mec=color, mew=1, zorder=3)
        ax.plot([x[1]], [y[1]], 'o', ms=4.4, color=color, mec='white', mew=.4, zorder=4)
    ax.set(xlim=(1, 96), ylim=(.27, 2.9), xticks=[20, 40, 60, 80], yticks=[1, 2])
    ax.set_xlabel('Wrong answers (%)', labelpad=1)
    ax.set_ylabel('Log loss', labelpad=2)


def lines(ax, pairs, counts, affected):
    """One line per clear pair as published: how often a significant result names the worse model."""
    k = ['worse', 'better']
    clear = pairs[(pairs.version == 'as trained') & (pairs.z_blocks >= analyse.CLEAR_BLOCKS)]
    c = counts[(counts.version == 'as trained') & (counts.alpha == LEVEL)].merge(clear[k], on=k)
    c = c.assign(share=100 * analyse.share(c)).dropna(subset='share').sort_values('n')
    ax.axhline(50, color=INK, lw=.7, ls=(0, (3, 2)), zorder=1)
    for pair, q in c.groupby(k):
        red = pair in affected
        ax.plot(q.n, q.share, color=WRONG if red else '#aab4bd', lw=.9 if red else .4, alpha=.85 if red else .5, zorder=3 if red else 2)
    ax.set(xscale='log', xlim=(4.8, 400), ylim=(-3, 103), yticks=[0, 50, 100])
    log_ticks(ax.xaxis, [5, 10, 20, 50, 100, 300])
    ax.set_ylabel('Worse named (%)', labelpad=1)
    ax.set_xlabel('Test questions', labelpad=1)


def repaired(pairs, counts, what='chat-repair'):
    """Test sets that name the worse and the better model at p < .05, averaged over demanding pairs, with Student's and with borrowed cut-offs. Figure 3 draws them for all studies."""
    tests = gather(what, 'tests')
    if what == 'chat-repair':
        tests = tests.assign(worse=tests.worse.map(last), better=tests.better.map(last))
    r = score.remedies(*(v.assign(arm='log loss', score='log loss') for v in (tests, pairs, counts)))
    r = r[(r.pairs == 'affected') & (r.alpha == .05) & r.n.isin(analyse.SMALL)]
    return {f'{a}, {b}': {str(int(n)): [round(float(w), 3), round(float(v), 3)] for n, w, v in zip(q.n, q.wrong, q.right)} for (a, b), q in r.assign(k='p<.05').groupby(['test', 'k'])}


def draw():
    pairs, counts = (gather('chat', t).assign(worse=lambda t: t.worse.map(last), better=lambda t: t.better.map(last)) for t in ('pairs', 'counts'))
    chat, base = table('chat').sort_values('loss'), table('questions')
    order = list(chat.index)
    names = labels(order)
    every = analyse.with_cases(pairs, counts)
    k = every[every.case]
    assert set(k.version) == {'as trained'}
    wins = k.worse.value_counts().reindex(order, fill_value=0)
    expects, n = promised('chat')
    expects = {last(m): float(v) for m, v in expects.items()}

    P = Page(PAGE, 4.36)
    top = P.canvas(z=5)
    left, wide = .42, 1.6
    P.title('A', 'Base to instruct', .02, .13)
    top.plot([left + .05], [.31], 'o', ms=4, mfc='white', mec=INK, mew=1)
    top.text(left + .12, .314, 'base', size=8, va='center')
    top.plot([left + .5], [.31], 'o', ms=4.4, color=INK, mew=0)
    top.text(left + .57, .314, 'instruct', size=8, va='center')
    arrows(P.axes(left, .42, wide, 1.4), base, chat, wins)
    P.title('B', 'As published', .02, 2.4)
    lines(P.axes(left, 2.55, wide, 1.5), pairs, counts, set(zip(k.worse, k.better)))
    told = repaired(pairs, counts)

    x0, y0, w, h = 3.2, .42, 2.28, 3.63
    P.title('C', 'Every pair', 2.18, .13)
    sides_key(P, 3.2, .1)
    x = 3.2
    for words, corners in (('as published', ((0, 0), (0, 1), (1, 1))), ('recalibrated', ((0, 0), (1, 0), (1, 1)))):
        top.add_patch(Polygon([(x + .1 * u, .26 + .1 * v) for u, v in corners], fc=INK, clip_on=False))
        top.text(x + .15, .314, words, size=8, va='center')
        x += .92
    seen = square(P.axes(x0, y0, w, h), pairs, counts, order)
    for r, m in enumerate(order):
        P.text(x0 - .05, y0 + (r + .5) * h / len(order), names[m], size=8, ha='right', va='center')
    P.title('D', 'Promise and truth', 5.56, .13)
    ax = P.axes(5.6, y0, 1.1, h)
    promise(ax, order, expects, dict(chat.loss), wins)
    ax.set(xlim=(0, 2.85), xticks=[0, 1, 2])
    top.plot([5.66], [.31], 'o', ms=3.4, mfc='white', mec=INK, mew=.9)
    top.text(5.73, .314, 'promised', size=8, va='center')
    top.plot([6.28], [.31], 'o', ms=3.8, color=INK, mew=0)
    top.text(6.35, .314, 'real', size=8, va='center')
    P.save('chat-models')

    plain = every[every.version == 'as trained']
    less = plain.apply(lambda r: expects[r.worse] < expects[r.better], axis=1)
    ratio = k['law_0.005'] / k['observed_0.005']
    own = {c: dict(error=[float(base.error[b]), float(chat.error[c])], loss=[float(base.loss[b]), float(chat.loss[c])], slope=[float(base.slope[b]), float(chat.slope[c])]) for c, b in BASE.items()}
    tell('chat-models', competitors=len(order), questions=n, n=SMALLEST, alpha=LEVEL, tiles=seen, curves={v: {int(m): round(float(b), 5) for m, b in by_size(pairs, counts, pairs.arm.iloc[0], v).items() if m <= 50} for v in ('as trained', 'recalibrated')},
         clear=len(plain), cases=len(k), within=int(((ratio > .5) & (ratio < 2)).sum()), winners=int((wins > 0).sum()), largest_size=float(k['observed_0.005'].max()), own=own, repaired=told,
         slope=dict(base=float(base.slope.median()), chat=float(chat.slope.median())), promising_less=dict(affected=int(less[plain.case].sum()), others=int(less[~plain.case].sum()), of_others=int((~plain.case).sum())))


def events():
    """Forecasts of real events: 841 entrants, but only those with 2,000 common questions can be compared."""
    pairs, counts, models = (decisive(gather('forecasters', t)) for t in ('pairs', 'counts', 'models'))
    every = analyse.with_cases(pairs, counts)
    k = every[every.case]
    assert set(k.version) == {'as trained'}
    clear = every[every.version == 'as trained']
    wins = k.worse.value_counts()
    m = models[models.version == 'as trained']
    slope = pd.concat([m[[side, f'slope_{side}']].set_axis(['who', 'slope'], axis=1) for side in ('first', 'second')]).groupby('who').slope.median()
    slope = slope[slope.index.isin({*clear.worse, *clear.better})].sort_values()
    letter = dict(zip((w for w in slope.index if w in wins.index), 'ABCDEF'))                        # the surer models of the demanding pairs, the surest first

    P = Page(5.3, 1.66)
    P.title('A', 'Every pair', .02, .13)
    ax = P.axes(.42, .27, 1.75, 1.0)
    lines(ax, pairs, counts, set(zip(k.worse, k.better)))
    P.title('B', 'How sure', 2.5, .13)
    ax = P.axes(2.6, .27, 2.6, 1.0)
    soft_grid(ax, 'x')
    ax.axvline(1, color=INK, lw=.7, ls=(0, (3, 2)), zorder=1)
    y = np.linspace(1, 0, len(slope))
    for (who, v), h in zip(slope.items(), y):
        red = who in wins.index
        ax.plot([v], [h], 'o', ms=4.4 if red else 3.4, color=WRONG if red else CALM, mec='white', mew=.4, zorder=4 if red else 3)
    ax.set(xlim=(.15, 1.62), ylim=(-.06, 1.06), yticks=[], xticks=[.25, .5, .75, 1, 1.25, 1.5])
    ax.xaxis.set_major_formatter(lambda v, _: f'{v:g}')
    ax.spines['left'].set_visible(False)
    ax.set_xlabel('Calibration slope', labelpad=1)
    told = repaired(pairs, counts, 'forecasters-repair')
    P.save('events')
    ratio = k['law_0.005'] / k['observed_0.005']
    tell('events', clear=len(clear), competitors=len(slope), cases=len(k), within=int(((ratio > .5) & (ratio < 2)).sum()), after=int((every[every.version == 'recalibrated']).case.sum()), clear_after=int((every.version == 'recalibrated').sum()), wins={letter[w]: int(wins[w]) for w in letter},
         bad={str(q): float(100 * clear[f'bad_{q}'].mean()) for q in analyse.SMALL}, slopes={letter[w]: float(slope[w]) for w in letter}, median_slope=float(slope.median()), sizes=sorted(float(v) for v in k['observed_0.005']), repaired=told)


if __name__ == '__main__':
    events() if sys.argv[1:] == ['events'] else draw()
