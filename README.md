# Thirty failures usually suffice to compare two failure-prediction models


- **Code archive (Zenodo):** https://doi.org/10.5281/zenodo.25826721
- **Results and source data (Figshare):** https://doi.org/10.6084/m9.figshare.35527252

Code, numbers and figures of the paper "Thirty failures usually suffice to compare two failure-prediction models".

**What it gives**

1. **A formula for the safe size:** the number of test examples from which on most significant differences in log loss name the better of two models. It needs the loss differences of the two models and nothing else. In fourteen studies with 8,583 clearly ordered pairs of models, 990 need more than 10, 20 or 50 examples, and for 986 of them the computed size lies within a factor of two of the observed one. Computed beforehand, from calibration data of the same source, it does so for 446 of 494.
2. **A count of failures that stands for it.** Between the fields the typical size runs from 16 to 514 examples, and from 5.6 to 24 in failures, or mistakes, of the worse model. Thirty are enough for nearly every pair (6 of 3,717 need more), and a significant winner that has made three mistakes itself can be believed.
3. **A guarantee for comparisons that end at a number of failures.** Once the leader has made k mistakes, it is the worse model with a probability that falls exponentially in k, however rare failures are. With one failure in a thousand units the leader after ten failures is the worse model in 15% of the cases, after 200 units in 56%.
4. **Two tests for smaller sets.** One borrows its cut-offs from calibration data, the other takes them from the two forecasts alone. On average they name the worse model in at most 2.2 and 1.9% of the test sets, against up to 8.5% for Student's test, and in every study they find the better one more often.
5. **A program for your own models:** two columns of losses in, the safe size out.

```bash
./run size losses.csv
```

## The studies

[CRITERIA.md](CRITERIA.md) holds the definitions and the criteria of every study with their results, `results/verdicts/` the full tables behind them; Table S2 of the paper shows the same list.

| Name | Question | Answer | Shown in |
|---|---|---|---|
| `failures` | How many units does a comparison of failure models need? Bridges, water points, software changes, hard drives and road collisions in eleven tables | 39 of 294 pairs need more than 10, 20 or 50; in the middle one 56 units, which hold 5.6 failures; formula within a factor of two for all 39 | Figs. 1, 4 to 7, Table S1 |
| `census` | How many test examples does a comparison of tuned models need? | 57 of 396 pairs need more than 10, 20 or 50; formula within a factor of two for 57 | Figs. 2, 3, 7, S13, S15 |
| `shift` | And when the models are tested in another state? | 164 of 786 pairs; formula 164 of 164 | Figs. 4, S4 |
| `tables` | The same on tables that others chose for comparing models | 128 of 1,094 pairs; formula 126 of 128 | Figs. 4 to 6 |
| `photos`, `photos-hard` | What makes a pair need more examples? 60 image classifiers on two sets of photographs | A surer model together with rare mistakes: 208 of 1,558 pairs on ordinary photographs, 1 of 1,636 on hard ones; formula 208 of 209 | Fig. 7 |
| `questions`, `chat` | How many exam questions for language models? | Base models: 2 of 161 pairs need more than ten. Chat models: 25 of 348, typically 18 questions; formula 26 of 27 | Figs. S8, S9 |
| `forecasters` | Language models that forecast real events | 102 of 106 pairs keep their order; four need up to 105 questions | Fig. S10 |
| `series` | Interval forecasts of the M4 competition | 6 of 53 pairs need more; in all of them the better method is the one that came first in the competition's own ranking; formula 6 of 6 | Fig. S11 |
| `flu-old`, `flu-new` | Is one season in one region long enough to compare flu forecasts? | Yes for 1,363 of 1,386 comparisons by the log score and for all 350 by the interval score | Fig. S12 |
| `masks` | Do 25 or 62 photographs name the better network for outlining skin lesions? | Yes with a test of the mean, which matches the means in the tables: 386 of 388 pairs at 25, all from 50 on | Figs. 9, S14 |
| `campaigns` | How many purchases must a test set of banner views hold? | 4 of 27 pairs are demanding, with safe sizes of 4 to 52 purchases; formula 4 of 4 | Fig. S7 |
| `mistakes`, `mistakes-campaigns` | Is the mistake the unit to count? | Yes: thirty of the worse model, three of the winner. The limit for rare mistakes, without a free constant, gives the number within a factor of two for 384 of 422 pairs | Fig. 5 |
| `ahead` | How sure is a leader that has made k mistakes? | The limit of the theorem holds in all 39,067 comparisons of eight studies | Fig. 6 |
| `rarer` | What happens to a comparison when failures become rare? | At the tenth failure the leader stays as good as before; after 200 units it becomes the worse model in 56% of the cases | Fig. 6 |
| `remedies`, `borrowing-away`, and `-repair` or `-remedies` after a study's name | Which test serves below the safe size? | Cut-offs borrowed from calibration data, also in another state | Fig. 8 |
| `groups` | Does the count hold when units are tested in groups from one county, fleet or stretch of time? | Yes: in groups of ten the size stays within 22% for 20 of 22 pairs, and the leader at the tenth failure is the worse model in 17% of the cases instead of 16% | Fig. S16 |
| `ties` | Can the two forecasts give the cut-offs without any other data? | Yes, in seven studies: the worse model is named in at most 1.9% of the test sets on average | Fig. 8 |
| `slopes`, `controls`, `clipping`, `borrowing` | What do confidence, the score and the number of calibration examples do? | Confidence alone sets the size; under absolute error and error rate ten examples are enough for nearly every pair; 100 calibration examples are nearly enough | Figs. S3, S5 |
| `benchmarks` | How many mistakes do public image test sets hold? | 36 of 41 hold thirty or more of their second-best network ([sources](figures/published/README.md)) | Fig. 5, Table S4 |
| `rehearsal` | Development data: 2 census sets, 12 air-quality stations | | |

## Running it

Python 3.13 with NumPy, SciPy, pandas, scikit-learn and matplotlib. The programs that run networks also need PyTorch, timm and one graphics card.

| Command | What it does |
|---|---|
| `./run size losses.csv` | the safe size and borrowed cut-offs for two models, from two columns of losses on calibration examples |
| `./run list` | every experiment, the question it answers, and how much of it has been computed on your machine |
| `./run plan census` | its jobs, inputs and remaining machine time |
| `./run go census` | runs what is missing, eight jobs at a time; stop and restart at will |
| `./run score census` | applies the criteria |
| `python -m smallsets.failures run "bridges Texas"` | all steps for one table of failure records; `smallsets/sources/failures.json` lists the eleven names |
| `python -m smallsets.ties ties "yes or no" income-ca` | cut-offs from the forecasts alone; `ahead` in place of `ties` follows the leader's mistakes |
| `python -m smallsets.rarer income-ca` | the same comparison with rarer failures |
| `python -m smallsets.groups "bridges Texas"` | the failure records again, tested in groups of ten and fifty units from one place |
| `./run promise shift` | which of two models promises itself the smaller loss, without labels |
| `./run fetch series` | lists a download; `--go` starts it |
| `python -m smallsets.sources.get_tables` | fetches the public tables; start it again if it stops |
| `python -m pytest -q tests` | the tests |

The figures and their numbers, under a minute (set `FONTS` to a folder with the Arial files):

```bash
cd figures && printf '%s\n' story census remedies photos masks benchmarks mistakes exact beyond cause moved checks rare campaigns "later questions" "later series" chat "chat events" flu gallery groups overview objects pairs | xargs -P 6 -I{} sh -c 'set -- {}; f=$1; shift; python -W ignore $f.py "$@"' ; python -W ignore article.py && python -W ignore wide.py && python -W ignore captions.py
```

`python prepare.py story|gallery|skin|ratio|sizes|skewed` draws the test sets behind six of them again; their numbers are saved in `results/figures`.

`python recheck.py census moved` works out the numbers of the figures named a second time, from the raw tables and with separate code; without names it does all of them in some minutes.

## Data

All data are public: the [National Bridge Inventory](https://www.fhwa.dot.gov/bridge/nbi/ascii2023.cfm), the [Water Point Data Exchange](https://www.waterpointdata.org) (CC BY 4.0), [software changes](https://github.com/donaldjoe/Effort-Aware-and-Just-in-Time-Defect-Prediction-with-Neural-Network) of three projects, the [drive records of Backblaze](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data), [road collisions](https://www.data.gov.uk/dataset/cb7ae6f0-4be6-4935-9277-47e5ce24a11f/road-accidents-safety-data) in Great Britain (Open Government Licence), American Community Survey 2018 through [folktables](https://github.com/socialfoundations/folktables), Beijing air quality, 38 tables of [OpenML](https://www.openml.org), [ImageNet-V2](https://huggingface.co/datasets/vaishaal/ImageNetV2) and [ImageNet-A](https://github.com/hendrycks/natural-adv-examples), the published answers of the [Open LLM Leaderboard](https://huggingface.co/open-llm-leaderboard-old) to MMLU, [ForecastBench](https://www.forecastbench.org) (CC BY-SA 4.0), [M4](https://github.com/Mcompetitions/M4-methods), [FluSight Network](https://github.com/FluSightNetwork/cdc-flusight-ensemble) (CC BY-NC-SA 4.0) and the [FluSight forecast hub](https://github.com/cdcepi/FluSight-forecast-hub), [HAM10000](https://doi.org/10.7910/DVN/DBW86T) (CC BY-NC 4.0), and the [attribution data of Criteo](https://huggingface.co/datasets/criteo/criteo-attribution-dataset) (CC BY-NC-SA 4.0). This repository holds none of them; `smallsets/sources/` names every file with its checksum and fetches it from its owner.

The results of every run lie on Figshare (`results.zip`). Unpacked in this folder they give Figures 2 to 6 and 8, all figures of the supplement and all tables again. Figures 1, 7 and 9 also show single units and photographs, so they need the bridges (`failures`) and the skin lesions (`masks`); without them, end the command above with `python -W ignore wide.py plans remedies`. To draw these or to compute a study again, name a folder for the downloads in `DATA_FOLDER`:

| Study | Source | How to get it |
|---|---|---|
| `failures` | bridges, water points, software, hard drives, road collisions (90 MB are kept) | `python -m smallsets.sources.get_failures get`, then `make` |
| `census`, `shift` | American Community Survey 2018, person files of California, New York and Texas (150 MB) | `csv_pca.zip`, `csv_pny.zip` and `csv_ptx.zip` from https://www2.census.gov/programs-surveys/acs/data/pums/2018/1-Year/ into `acs-pums-2018-1yr/` |
| `tables` | OpenML, 38 tables (424 MB) | `python -m smallsets.sources.get_tables` |
| `photos`, `photos-hard` | ImageNet-V2, ImageNet-A and 60 classifiers of timm (5.4 GB) | `python -m smallsets.sources.run_images fetch` |
| `questions`, `chat` | published answers of the Open LLM Leaderboard (1 GB) | `./run fetch questions --go`, `./run fetch chat --go` |
| `forecasters` | ForecastBench (91 MB) | `./run fetch forecasters --go` |
| `series` | M4 competition (632 MB) | `./run fetch series --go` |
| `flu-old` | FluSight Network (71 MB) | `./run fetch flu-old --go` |
| `flu-new` | CDC FluSight forecast hub (2.8 GB) | `git clone https://github.com/cdcepi/FluSight-forecast-hub flusight-hub` |
| `masks` | HAM10000 (2.8 GB) | `./run fetch masks --go` |
| `campaigns` | Criteo attribution data (653 MB) | `./run fetch campaigns --go` |

Of the 40 tables that the rule chose, `helena` and `albert` are left out, because their copies on the OpenML server are cut off.

## Layout

- `smallsets/`: `failures` (the failure records: rules, runs, criteria) · `ties`, `ties_judge` (cut-offs from the forecasts, the leader's mistakes) · `rarer` (failures made rarer) · `groups` (units tested in groups) · `images` (published image classifiers) · `public` (reader and rules for the public tables) · `forecasters` (events) · `data`, `models`, `losses` (sets, nine model families, scores) · `resample` (millions of test sets) · `law` (reversal effect
  size, closed forms) · `decide` (eight tests) · `analyse`, `score` (tables, criteria) · `stages`, `jobs`, `experiments`, `store` (what runs, and what
  is up to date) · `promise` (the loss a model expects for itself) · `more`, `readers`, `repair`, `surer`, `fetch` (the studies of published results; `readers` only knows how other groups wrote their files) · `flu`, `flu_files` · `campaigns`, `campaign_files` · `skin` · `mistakes` (counting the winner's mistakes) · `limit` (how many mistakes a pair needs when they are rare)
- `smallsets/sources/`: what is downloaded, with checksums, and the programs that need the graphics card: `run_images`, `run_swins`, `run_masks`, `run_outlines`; `get_failures` and `get_tables` fetch and prepare tables
- `figures/`: `objects`, `article` and `wide` (the nine figures of the article at print size) · `exact`, `beyond`, `cause`, `moved`, `checks`, `rare`, `campaigns`, `later` (base models, forecasting competition), `chat` (chat models, real events), `flu`, `pairs` (every pair of the census models and of the networks for skin images), `gallery`, `groups` (the sixteen of the supplement) · `captions` (their captions) · `look` (page, lettering, colours: Arial of at least 7.5 pt) · `prepare` (slow steps) · `kept` (small extracts of model outputs) · `recheck` (every quoted number, worked out a second time without the engine) · `drawn/` (the figures and `numbers/`, one file of numbers per figure) · `published/` (accuracies of 41 public test sets, with sources). The other programs hold parts that these use.
- `tests/`: `python -m pytest -q tests`
