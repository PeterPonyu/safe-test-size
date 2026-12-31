# Definitions, criteria and results

The size formula, the definitions and the limits below were developed on two census tables (income in New York and Texas) and 12 air-quality stations, and are the same in all fourteen studies. This page gives the definitions and the criteria of every study with their results; Table S2 of the article shows the same list.

## Definitions

- **Clear pair**: the mean losses of two models differ by at least five standard errors over examples and by at least three over blocks. A block is what may share an error: a census area, a county, a week, a patient, ten neighbouring classes, a campaign, one of 200 stretches of neighbouring rows.
- **Small test set**: n examples drawn at random from the large pool that stands in for the truth, a million sets per size up to 50.
- **Mostly wrong at n**: more than half of the results with p < .005 name the worse model. A size counts if at least 0.05% of its test sets are significant.
- **Demanding pair** (`affected` or `case` in the programs): a clear pair that is mostly wrong at 10, 20 or 50 examples; for banner views at one of the sizes up to 10 expected purchases; for skin images at 25 or 62 photographs.
- **Size formula**: most significant results are wrong until n = 1 + (c / d\*)², where c is the cut-off of the t-test and d\* the reversal effect size, computed from the loss differences (`smallsets/law.py`).
- **Mistake**: the right answer was not the model's first choice; for an outcome that happens or not, it got a probability below one half.
- **Borrowed cut-offs** (`borrowed shape`): the cut-offs of the t statistic come from the loss differences on calibration examples, shifted to mean zero.
- **Tie**: the member of the family p_w ~ p_worse^w · p_better^(1−w) under which both models lose the same on the examples at hand; labels drawn from it give the cut-offs without calibration data.
- Log loss with probabilities kept between 0.001 and 0.999, for banner views between 0.000001 and 0.999999. The models that count are tuned for log loss and used as trained; other settings, recalibrated models and further scores are reported beside them.

## Studies

| Study | Data and models | Split |
|---|---|---|
| Census | five tasks of the American Community Survey 2018 in California, New York and Texas; nine model families, settings by 3-fold cross-validation over 12 random tries | 6,000 rows to train, 3,000 to calibrate, 40,000 as the truth; also tested in the two other states |
| Public tables | every table of six OpenML suites with at least 20,000 rows and at most 200 columns, without census tables; the largest version of each | the same, at least 11,000 rows as the truth |
| Photographs | the 60 most downloaded ImageNet classifiers of `timm` up to 120 MB and 300 pixels; ImageNet-V2 (ordinary) and ImageNet-A (hard) | a quarter calibrates |
| Exam questions | published answers of 19 base models and 29 instruct models to MMLU | a quarter calibrates |
| Real events | all entrants of ForecastBench with their own forecasts; pairs with at least 2,000 common questions | a quarter calibrates |
| Competition series | 95% intervals of 20 methods for the 100,000 series of the M4 competition, interval score | a quarter calibrates |
| Flu, old challenge | FluSight Network, seasons 2010/11 to 2016/17, log score; one region, one season and one horizon as a test set | cut-offs from the other seasons |
| Flu, new challenge | CDC FluSight hub, seasons 2023/24 to 2025/26, weighted interval score | |
| Skin images | HAM10000; 24 networks, six encoders times four decoders; overlap (1 − Dice) and distance (95% Hausdorff) | by lesion: 1,500 photographs to train, 500 to calibrate, 8,000 as the truth |
| Banner views | Criteo attribution data, ten models of the trade | days 1 to 19 to train, 20 to choose, 21 and 22 to calibrate, 23 to 31 as the truth |
| Failure records | bridges, water points, software changes, hard drives and road collisions: eleven tables with at least 20,000 units, of each source the three largest groups or the one there is | as the public tables; test sets up to 10,240 units |

## Criteria and results

| Number | Study | Predicted | Observed |
| --- | --- | --- | --- |
| Demanding pairs | census, 13 data sets | at least 5% | 14.7% |
|  | census, other states | at least 5% | 21.4% |
|  | public tables | at least 5% | 12.4% |
|  | ordinary photographs | at most half of hard ones | 13.2% \* |
|  | hard photographs | at least 5% | 0.1% \* |
|  | exams, base models | at least 5% | 1.2% \* |
|  | exams, instruct models | at least 5% | 6.0% |
|  | real events | at least 5% | 3.8% \* |
|  | competition series | at least 5% | 11.3% |
|  | flu, old challenge, random weeks | at least 5% | 23.5% |
|  | skin images, overlap | fewer than 5% | 0.5% |
|  | skin images, distance | at least 5% | 0.5% \* |
|  | banner views | at least 5% | 14.8% |
| Computed size within a factor of two | every study | at least 80% of the pairs | 96% or more |
| Whole seasons that mostly name the worse model | flu, old challenge | at least 5% | 1.6% \* |
|  | of these, also in random sets of 28 weeks | at least half | 14 of 23 |
|  | flu, new challenge | fewer than 2% | 0% |
| Worse model promises the smaller loss | other states, demanding pairs | at least 90% | 100% |
|  | other states, other pairs | at most 15% | 18% \* |
| Borrowed cut-offs name the worse model | nine studies | at most 2.5% | at most 1.8% |
|  | banner views, 1 and 2 purchases | at most 2.5% | 2.9 and 2.8% \* |
|  | banner views, 5 to 50 purchases | at most 2.5% | at most 2.4% |
| Borrowed cut-offs name the better model | ten studies | at least as often as Student's | more often |
|  | flu, whole seasons | as often as Student's (16.4%) | 2.7% \* |
| Middle safe size | banner views | 3 to 12 mistakes | 24 \* |
| Safe size | banner views | 3 to 30 purchases | 4 to 52 \* |
| Clear pairs that need more than 30 mistakes | banner views | at most 2% | 1 of 27 \* |
| Worse model named, three mistakes of the winner | banner views | at most 2.5% | 2.2% |
| Ranks name the worse network more often than means | skin images | more pairs | 30 against 0 of 204 |

An asterisk marks a result outside its limit. Further criteria:

- **Count of mistakes** (failure records): the middle demanding pair needs 5 to 25 mistakes of the worse model (found: 5.6), and with thirty of them at most 2% of the clear pairs need more (found: none of 294).
- **Plans** (failure records, failures made rarer down to one unit in a thousand): at the tenth failure wrong leaders are at most 5 points more frequent than at the table's own rate, in every table; after 200 units they reach at least 40% on average, and at least 30% in four tables of five (met).
- **Limit for the leader**: the chance that the worse model leads at any time after its k-th mistake stays below exp(−kI) (met in all comparisons).
- **Tie** (seven studies): the worse model in at most 2.5% of the test sets of 10, 20 and 50 examples and the better one at least as often as Student's test, in every study; at least 95% of all clear pairs at or below 3.5%; at fifty examples at least three quarters of the right winners of Student's test in the other pairs (met).

`results/verdicts/` holds the full tables for each study; `./run score NAME`, `python -m smallsets.ties_judge` and `python -m smallsets.failures judge` write them.
