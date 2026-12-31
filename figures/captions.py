"""Captions of the supplement's figures. Every number is read from what the figure programs saved, never typed.

A caption has a short title that says what the figure shows, then one or two sentences for each panel, "(a)" first. It explains its abbreviations and stands alone.
Output: drawn/captions.json, from which the paper takes them. The captions of the article's figures stand in the text of the paper.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import look  # noqa: E402

PLACE = {'income': 'income', 'coverage': 'health insurance', 'mobility': 'moving house', 'employment': 'employment', 'travel': 'commuting time'}
STATE = {'ca': 'California', 'ny': 'New York', 'tx': 'Texas'}
COUNT = 'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen'.split()


def n(name):
    return json.loads((look.NUMBERS / f'{name}.json').read_text())


def pc(v, digits=0):
    """A percentage in the text."""
    return f'{v:.{digits}f}\\%'


def words(items):
    items = [str(i) for i in items]
    return items[0] if len(items) == 1 else ', '.join(items[:-1]) + ' and ' + items[-1]


def where(data):
    task, state = data.split('-')
    return f'{PLACE[task]} in {STATE[state]}'


def all_of(some, every):
    return f'all {every}' if some == every else f'{some} of the {every}'


def exact():
    v = n('exact')
    return 'A case that can be solved exactly.', (
        rf'(a)~Each dot is a test set of two examples; its position gives the two loss differences, drawn from an exponential distribution shifted to a mean of {v["mean"]:g}. '
        rf'The better model is ahead on the positive side. A $t$ beyond $\pm{v["cut"]:g}$ needs two nearly equal differences (the two wedges), and the differences are densest on the negative side. '
        rf'(b)~Share of the significant results that name the worse model, by cut-off, for 2, 10 and 20 examples. With skewed differences it rises from {pc(v["share_at_1"])} to '
        rf'{pc(v["share_limit"])} at two examples (closed form); with normal differences of the same mean it stays level or falls.')


def beyond():
    v = n('beyond')
    s, w = v['0.005'], v['0.05']
    mid = lambda q, m: q[m][1]                                                               # noqa: E731
    assert mid(s['wrong'], '2') < 6 and mid(s['wrong'], '3') < 1 and mid(w['wrong'], '3') < 6 and mid(w['wrong'], '5') < 1.5                                  # the title says so
    return 'Beyond the safe size, significant results soon name the better model alone.', (
        rf'All {s["pairs"]} demanding pairs of the {COUNT[len(n("overview")) - 1]} studies, each with its test sets counted in units of its own safe size; lines: the middle pair, bands: 10 to 90\% of the pairs at $p<.005$. '
        rf'(a)~Of the significant results, the share that names the worse model. At $p<.005$ it falls from one half to {pc(mid(s["wrong"], "2"), 1)} at twice the safe size and {pc(mid(s["wrong"], "3"), 1)} at three times; at $p<.05$ it is {pc(mid(w["wrong"], "3"), 1)} at three times and {pc(mid(w["wrong"], "5"), 1)} at five. '
        rf'(b)~Test sets that name the better model: {pc(mid(s["right"], "1"), 1)} and {pc(mid(w["right"], "1"), 1)} at the safe size, {pc(mid(s["right"], "10"))} and {pc(mid(w["right"], "10"))} at ten times this size.')


def cause():
    v = n('cause')
    p, s, q = v['pairs'], v['slopes'], v['away']
    share = lambda some, every: 100 * some / every                                           # noqa: E731
    return 'A model’s own probabilities tell which comparisons need more examples.', (
        rf'(a)~All {p["affected"] + p["others"]} clear pairs of the 13 test data sets: difference in the log loss that the models promise and in the one they have. In {all_of(p["affected_promising_less"], p["affected"])} demanding pairs (red) the worse model promises the smaller loss, as against {p["others_promising_less"]} of the {p["others"]} others. '
        rf'For models tested in another state it is {all_of(q["affected_promising_less"], q["affected"])} against {q["others_promising_less"]} of {q["others"]} ({pc(share(q["others_promising_less"], q["others"]))}). '
        rf'(b)~Recalibrated models against copies made surer or less sure (14 development data sets). At ten examples {pc(s["0.25"][0])} of clear pairs are demanding at slope 0.25, {pc(s["0.5"][0])} at 0.5 and {pc(s["1.2"][0])} at 1.2.')


def census_pairs():
    return 'Every pair of the census models.', (
        r'Nine models tuned for log loss on five tasks in three states, in this order: base rate, naive Bayes, logistic regression, nearest neighbours, decision tree, neural net, extra trees, random forest, boosting. Each tile compares every pair with a clear order. '
        r'Colour: how often a significant test set of 10 examples ($p<.005$) names the worse model, as trained (lower triangle) and after recalibration (upper). White: no clear order. Dashed tiles are development data and do not count.')


def network_pairs():
    return 'Every pair of the networks that outline skin lesions.', (
        r'Which network the significant results of 62 photographs ($p<.005$) name, with Student’s test of the mean above the diagonal and with Wilcoxon’s test of ranks below, (a)~by surface distance and (b)~by overlap. The networks stand in the order of their mean distance.')


def moved():
    w = n('moved')['warned']
    h, a = w['at home'], w['away']
    return 'Models tested in another state than the one they were trained in.', (
        rf'(a)~Per cent of clear pairs that are demanding at ten test examples, as trained (lower left) and after recalibration at home (upper right). Incomes in New York and Texas are development data. '
        rf'(b)~The average by test-set size, at home and away. '
        rf'(c)~Demanding pairs that the calibration rows from home flag in advance (ten examples): {h["found"]} of {h["affected"]} at home and {a["found"]} of {a["affected"]} away; also flagged are {h["flagged"] - h["found"]} of {h["others"]} other pairs at home and {a["flagged"] - a["found"]} of {a["others"]} away.')


def checks():
    few, many = (n('checks')['rows'][k] for k in ('100 rows', '3,000 rows'))
    assert max(few['wrong']) < 2.5 and few['right'][0] > .9 * many['right'][0]                                                                          # the title says so
    return 'Other scores, cut-offs borrowed from a hundred calibration rows, and eight tests on the other pairs.', (
        r'(a)~Clear pairs that are demanding at 10, 20 and 50 examples (growing dots), for five scores of the same models. The wider cap clips probabilities at $10^{-6}$ instead of $10^{-3}$. '
        r'(b)~Student’s cut-offs and those borrowed from 100 to 3,000 calibration rows. Test sets in demanding pairs that name the worse model (red; dashed: 2.5\%) and the better one (blue) at $p<.05$. Panels (a) and~(b) use the 14 development data sets. (c)~Eight tests on the census pairs that are not demanding: test sets that name the worse model (logarithmic axis) and the better one.')


def rare_outcomes():
    v = n('rare-outcomes')
    c, t, r = v['studies']['census'], v['studies']['tables'], v['under_ten_per_cent']
    assert 4 < c['events'][1] < 15 and 4 < t['events'][1] < 15 and v['band'] == [4, 15] and abs(max(v['theory']['limit']) - 15) < .5 and min(v['theory']['limit']) > 4                    # the caption says so
    return 'For rare outcomes, count events.', (
        rf'(a)~The safe size of every demanding pair ($p<.005$) against the share of the rarer outcome. The rarer the outcome, the larger the size: below 10\% it is typically {r["median"]:.0f} examples and at most {r["largest"]:,.0f}. '
        rf'Counted in expected events it stays the same: {c["events"][1]:.0f} in the middle census pair (of {c["pairs"]}) and {t["events"][1]:.0f} in the public tables (of {t["pairs"]}). Grey: 4 to 15 events, which hold {pc(v["inside_band"])} of the pairs. '
        rf'(b)~The safe size in events if a model wins a little on every ordinary example and loses much on every event, by how much more it loses than it wins in total. It is nearly the same however rare the events are (colours); black: the limit of very rare events.')


def campaigns():
    v = n('campaigns')
    (worse, better), hit, last = v['pair'], v['affected'], sorted(v['last'])
    assert sum(.5 < x < 2 for x in v['ratio']) == hit                                                                                                   # the caption says so
    return 'Banner views, counted in expected purchases.', (
        rf'Ten models predict whether someone who saw a banner goes on to buy; {pc(v["rate"], 1)} of the views led to a purchase. (a)~Test sets that name the worse model ({worse}) and the better one ({better}) at $p<.005$, by the purchases they are expected to hold. Dashed: the computed size, {v["computed"]:.0f} purchases. '
        rf'(b)~All {v["clear"]} clear pairs, one row each: share of the significant results that name the worse model (grey: hardly any are significant); black: the computed size. {COUNT[hit].capitalize()} pairs are demanding, all of them networks against the factorization machine. Their safe sizes are {last[0]:.0f} to {last[-1]:.0f} expected purchases, and the computed size is within a factor of two for all {COUNT[hit]}. '
        rf'(c)~The same models judged on whole campaigns at $p<.05$, by the number of purchases in them (1 to 2, 3 to 10, 11 to 30, 31 to 100, more).')


def language_models():
    v = n('language-models')
    clear, again = (v['tiles'][w]['clear'] for w in ('as trained', 'recalibrated'))
    (who, wins), = v['false_winners'].items()                                                                          # the text knows a single one
    place, sizes = 1 + sorted(v['loss'], key=v['loss'].get).index(who), sorted(round(x) for x in v['sizes'].values())
    assert wins == v['cases']['as trained'] and v['within'] == wins and v['cases']['recalibrated'] == 0
    return 'Base models keep their order on few exam questions.', (
        rf'(a)~{v["competitors"]} base models on {v["questions"]:,} multiple-choice questions from 57 exams, numbered by log loss, with their parameters in billions (B). Colour: how often a set of ten questions that is significant at $p<.005$ names the worse model, as published (lower triangle) and after recalibration on other questions (upper). White: no clear order. '
        rf'(b)~The log loss each model promises and the one it has. '
        rf'(c)~Of all significant results, the share that names the worse model: one line per clear pair. {clear - wins} of {clear} pairs keep their order at every size; {COUNT[wins]} are demanding (red), both with model {place} as the surer one, red in~(b); circles: the sizes computed for them, {words(sizes)} questions. After recalibration none of {again} is demanding.')


def chat_models():
    v = n('chat-models')
    own, less = v['own'].values(), v['promising_less']
    steady = sum(abs(q['error'][1] - q['error'][0]) < .04 for q in own)
    assert all(q['loss'][1] > q['loss'][0] and q['slope'][1] < q['slope'][0] for q in own)                                # the caption says so
    return 'Base models and their instruct versions.', (
        rf'(a)~{len(own)} base models (open) and the versions that the same makers trained to follow instructions (filled) on {v["questions"]:,} exam questions. The log loss rises in all of them, while the share of wrong answers moves by less than four points in {steady}. '
        rf'Red: instruct models that small sets favour over better ones. (b)~All significant results of the {v["competitors"]} instruct models at $p<.005$: the share that names the worse model, one line per clear pair. {v["cases"]} of {v["clear"]} are demanding (red); the computed size is within a factor of two for {v["within"]}. '
        rf'(c)~Every pair at ten questions, models numbered by log loss, with their parameters in billions (B): share of the significant results that name the worse model, as published (lower triangle) and after recalibration (upper); grey: hardly ever significant. '
        rf'(d)~The log loss each model promises and the one it has. In {all_of(less["affected"], v["cases"])} demanding pairs the worse model promises less, in {less["others"]} of the {less["of_others"]} others.')


def events():
    v = n('events')
    assert v['wins'] == {'A': 2, 'B': 1, 'C': 1}                                                                        # the caption says so
    return f'Forecasts of real events keep their order in {v["clear"] - v["cases"]} of {v["clear"]} pairs.', (
        rf'(a)~Language models forecast elections, prices and other events. Of all significant results, the share that names the worse model: one line per clear pair with at least 2,000 common test questions. {COUNT[v["cases"]].capitalize()} pairs are demanding (red) '
        rf'and need {v["sizes"][0]:.0f} to {v["sizes"][-1]:.0f} questions; after recalibration it is none of {v["clear_after"]}. '
        rf'(b)~Calibration slope of the {v["competitors"]} models in these pairs; below 1 a model is too sure. Red: the surer models of the demanding pairs; the surest of the three is in two of them.')


def forecasts():
    v = n('forecasts')
    a, b = v['cases']['as trained'], v['cases']['recalibrated']
    better = {k.split(' > ')[1] for k in v['sizes']}
    assert better == {'entry 118'} and {'ARIMA', 'ETS'} <= set(v['false_winners']) and v['within'] == a + b                                       # the caption says so
    return 'Prediction intervals of a forecasting competition.', (
        rf'(a)~{v["competitors"]} methods give 95\% intervals for the 100,000 series of the M4 competition, best first, named by first author. Colour: how often a set of ten series that is significant at $p<.005$ names the worse method, as published (lower triangle) and with rescaled widths (upper). White: no clear order. '
        rf'All {a} demanding pairs of {v["tiles"]["as trained"]["clear"]} have the same better method, Smyl’s, which also came first in the competition’s own ranking of intervals. '
        rf'(b)~The factor each method’s intervals need; red: methods that small sets favour over Smyl’s, ARIMA and ETS among them. '
        rf'(c, d)~Of all significant results, the share that names the worse method, one line per clear pair, as published and with rescaled widths. Red: demanding pairs ({a} and {b}); circles: the sizes computed for them, all within a factor of two.')


def flu():
    v = n('flu')
    a, b = v['flu_old'], v['flu_new']
    assert a['upside_down'] < .05 * a['clear'] and b['upside_down'] == 0 and max(b['random'].values()) < 5                                       # the caption says so
    team, (s, S), (w, W) = sum(c for m, c in a['winners'].items() if m.startswith('FluOutlook')), a['ways']['borrowed from other seasons'], a['ways']['t-test']
    enough = 100 * (a['clear'] - a['upside_down']) / a['clear']
    return f'One flu season is long enough for {pc(enough)} of the comparisons.', (
        rf'(a)~Two models of the old flu challenge, one week ahead, in seven seasons and eleven regions: the test sets of about 30 weeks that exist in practice. The pair is one of the {a["upside_down"]} above the dashed line in~(b). A bar is one week: up, the worse model ({v["pair"][0]}) did better; down, it did worse. '
        rf'The background shows what a paired $t$-test ($p<.05$) says about each: {v["pair_wrong"]} name the worse model, {v["pair_right"]} the better one. '
        rf'(b)~All comparisons with a clear order. A whole season names the better model more often than the worse one in all {b["clear"]} comparisons by the interval score, which is used today, and in {a["clear"] - a["upside_down"]:,} of {a["clear"]:,} by the older log score; of the other {a["upside_down"]} (red), {team} are with models of one team. '
        rf'(c)~Share of comparisons in which the worse model is ahead if only the first weeks of each season had counted: {pc(b["early"]["10"])} and {pc(a["early"]["10"])} after ten weeks. Dashed, weeks drawn at random from all seasons: {pc(b["random"]["10"], 1)} and {pc(a["random"]["10"])}. '
        rf'(d)~Whole seasons, $p<.05$: test sets that name the worse (red) and the better model (blue). By the log score, cut-offs borrowed from the other six seasons name the worse one in {pc(s, 1)} and the better one in {pc(S, 1)}, the $t$-test in {pc(w, 1)} and {pc(W, 1)}.')


def gallery():
    v = n('gallery')
    return f'All {v["pairs"]} demanding pairs of the census data.', (
        rf'One map for each pair of models tuned for log loss, the surer one first. Colour: how often an observed difference (vertical, in standard deviations) names the worse model, by the number of test examples (horizontal). Pairs are sorted by the safe size at $p<.005$, from {v["smallest"]:.0f} to {v["largest"]:.0f} examples. '
        rf'Net: neural net; kNN: nearest neighbours; CA, NY and TX: California, New York and Texas.')


def groups():
    v = n('groups')
    a, b, tenth, last = v['sizes']['10'], v['sizes']['50'], v['leaders']['10'], v['leaders']['30']
    assert a['pairs'] - a['sizes'] == 2 and b['pairs'] == b['sizes'] and max(1 / a['least'], a['most']) < 1.3 and v['tables'] == 11                    # the caption says so
    return 'Units tested in groups of ten or fifty from one county, fleet or stretch of time.', (
        rf'(a)~Safe size ($p<.005$) with groups against the one with single units, for the {a["pairs"]} demanding pairs of the failure records that need at least {a["smallest"]} units (tens) and the {b["pairs"]} that need at least {b["smallest"]} (fifties). '
        rf'Two pairs are not drawn: in groups of ten their size falls below {a["smallest"]} units. Grey: within a factor of 1.25. '
        rf'(b)~How often the worse model is ahead when a comparison ends at the tenth or at the thirtieth failure: each of the eleven tables (thin) and their mean (thick), over all {v["clear"]} clear pairs.')


ALL = {'exact': exact, 'beyond': beyond, 'cause': cause, 'moved': moved, 'checks': checks, 'rare-outcomes': rare_outcomes, 'campaigns': campaigns, 'language-models': language_models, 'chat-models': chat_models, 'events': events, 'forecasts': forecasts,
       'flu': flu, 'census-pairs': census_pairs, 'network-pairs': network_pairs, 'gallery': gallery, 'groups': groups}

if __name__ == '__main__':
    (look.OUT / 'captions.json').write_text(json.dumps({k: ' '.join(f()) for k, f in ALL.items()}, indent=1, ensure_ascii=False) + '\n')
    print(len(ALL), 'captions')
