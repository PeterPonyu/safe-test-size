"""What is run, on which data. An experiment is a list of jobs; `needs` names what has to be on disk first."""
from dataclasses import dataclass, field

from . import campaigns, data, fetch, images, public, skin

STATES = tuple(data.CENSUS)
PARTS = 24                               # the pairs of forecasters are shared among this many jobs
HUB = fetch.DATA / 'flusight-hub'


@dataclass(frozen=True)
class Job:
    key: str
    stage: str
    params: dict
    after: tuple = ()                    # keys of fit jobs whose predictions it reads


@dataclass(frozen=True)
class Experiment:
    name: str
    question: str
    jobs: tuple
    needs: tuple = ()                    # (path, what it is, size, where it comes from)
    ask: str = ''                        # what has to be downloaded first
    notes: str = ''
    group: str = field(default='')


def _files(names):
    return tuple(dict.fromkeys((str(data.source(n)), 'raw data', '', 'on disk') for n in names if not n.startswith('toy')))


def _later(name):
    """Files another group published; `run fetch` gets them."""
    return ((str(fetch.FOLDER[name]), 'published results', '', f'./run fetch {name}'),)


def _collect(name):
    """All published answers of a group of language models in one array."""
    return Job(f'fit-{name}', 'collect', {'name': name, 'folder': str(fetch.FOLDER[name])})


def _events():
    return Job('fit-forecasters', 'gather', {'name': 'forecasters', 'archive': str(fetch.FOLDER['forecasters'] / 'processed_forecast_sets.tar.gz')})


def _photos(name):
    return Job(f'fit-{name}', 'develop', {'name': name})


def _shown(name):
    """One file of outputs per classifier; `python -m smallsets.sources.run_images fetch`, then `run`, makes them."""
    return tuple((str(images.outputs(name) / f'{m["name"]}.npz'), m['name'], '', 'python -m smallsets.sources.run_images') for m in images.listed())


def _flu(name, stage, horizons, parts=4, **where):
    """One region, one season and one horizon at a time, and small sets of weeks drawn at random."""
    fit = f'fit-{name}'
    return (Job(fit, stage, {'name': name, **where}), Job(f'seasons-{name}', 'seasons', {'name': name}, (fit,)),
            *(Job(f'drawn-{h}-{k}', 'drawn', {'name': name, 'horizon': h, 'part': k, 'of': parts}, (fit,)) for h in horizons for k in range(parts)))


def _skin(parts=8):
    """24 networks that outline skin lesions, by overlap and by distance."""
    out = fetch.FOLDER['masks'] / 'outputs'
    fit = Job('fit-skin', 'outlines', {'name': 'skin', 'folder': str(out)})
    n = fetch.HERE / 'masks.json'
    return (fit, *(Job(f'masks-{s}', 'masks', {'name': 'skin', 'score': s}, (fit.key,)) for s in skin.SCORES),
            *(Job(f'maskfix-{s}-{k}', 'maskfix', {'name': 'skin', 'score': s, 'part': k, 'of': parts}, (fit.key,)) for s in skin.SCORES for k in range(parts))), \
        ((str(n), 'list of files', '', ''), (str(out / 'ConvNeXt-T SegFormer.npz'), 'scores of 24 networks', '', 'python -m smallsets.sources.run_masks run'))


def _campaigns(parts=6):
    fits = [Job(f'fit-campaigns-{k:02d}', 'train', {'name': f'campaigns-{k:02d}', 'data': 'campaigns', 'kind': kind}, ('fit-campaigns',)) for k, kind in enumerate(campaigns.KINDS)]
    after = tuple(j.key for j in fits)
    return (Job('fit-campaigns', 'views', {'name': 'campaigns', 'path': str(fetch.FOLDER['campaigns'] / 'criteo_attribution_dataset.tsv.gz')}), *fits,
            *(Job(f'{stage}-{a}-{v}'.replace(' ', '_'), stage, {'name': 'campaigns', 'arm': a, 'version': v}, after) for stage in ('ad_compare', 'ad_sets') for a in campaigns.ARMS for v in campaigns.VERSIONS),
            *(Job(f'ad_repair-{k}', 'ad_repair', {'name': 'campaigns', 'part': k, 'of': parts}, after) for k in range(parts)))


def _trust(study, kind, fits, parts=1, name=None):
    """Student's test, believed only if the winner made a few mistakes, for one study"""
    return tuple(Job(f'trust-{study}' + (f'-{k:02d}' if parts > 1 else ''), 'trust', {'name': name or study, 'kind': kind, 'part': k, 'of': parts}, fits) for k in range(parts))


def _fit(name, others=()):
    return Job(f'fit-{name}', 'fit', {'name': name, 'others': list(others)})


def _tables():
    """Public tables whose file is on this disk. The run starts with these; `./run plan tables` names the ones still to come."""
    return [t['name'] for t in public.listed().values() if (public.HOME / f'{t["number"]}.pq').exists()]


def _neighbours(name):
    """The same task in the other states."""
    task, state = name.split('-')
    return [f'{task}-{s}' for s in STATES if s != state]


def _each(stage, names, label='', **params):
    return [Job(f'{stage}{label}-{n}', stage, {'name': n, **params}, (f'fit-{n}',)) for n in names]


REHEARSAL = (*data.USED, *data.STATIONS)


def build():
    first = [_fit(n) for n in REHEARSAL]                                             # development data
    fits = [_fit(n, _neighbours(n)) for n in data.UNUSED]
    tables = _tables()
    fit_tables = [Job(f'fit-{n}', 'table', {'name': n}) for n in tables]
    all_tables = tuple((str(public.HOME / f'{public.listed()[n]["number"]}.pq'), n, '', 'python -m smallsets.sources.get_tables') for n in tables)
    to_come = [n for n in public.listed() if n not in tables]
    to_come = f'still to come (python -m smallsets.sources.get_tables): {", ".join(to_come)}' if to_come else ''
    e = [
        Experiment('toy', 'Does the whole path work, from made-up data to tables?',
                   (Job('fit-toy', 'fit', {'name': 'toy', 'others': ['toy-2'], 'tries': 2}), *_each('compare', ['toy'], sizes=[5, 10, 20, 50], draws=20_000), *_each('judge', ['toy'], sizes=[10], draws=5000, slow_draws=500, resamples=399),
                    *_each('slopes', ['toy'], values=[.5, 1.5], sizes=[10, 20], draws=20_000))),
        Experiment('rehearsal', 'How do ordinary, tuned models behave on the development data?', (*first, *_each('compare', REHEARSAL)), _files(REHEARSAL)),
        Experiment('census', 'How often do small test sets name the worse of two ordinary models?', (*fits, *_each('compare', data.UNUSED)), _files(data.UNUSED)),
        Experiment('shift', 'And when the models are tested in another state?',
                   (*fits, *(Job(f'compare-shift-{n}', 'compare', {'name': n, 'pools': _neighbours(n)}, (f'fit-{n}',)) for n in data.UNUSED)), _files(data.UNUSED)),
        Experiment('remedies-used', 'Which test avoids the wrong winner, and what does it cost in right ones? (development data)', (*first, *_each('judge', REHEARSAL, slow_draws=2000)), _files(REHEARSAL)),
        Experiment('remedies', 'Which test avoids the wrong winner, and what does it cost in right ones?', (*fits, *_each('judge', data.UNUSED, slow_draws=2000)), _files(data.UNUSED)),
        Experiment('borrowing', 'How many calibration rows are enough to borrow the loss shape from?',
                   (*first, *(j for m in (100, 300, 1000, 3000) for j in _each('judge', REHEARSAL, f'-{m}', reference_rows=m, slow_draws=0, versions=['as trained'], sizes=[10, 20, 50]))), _files(REHEARSAL)),
        Experiment('borrowing-away', 'Does a loss shape borrowed at home still work in another state?',
                   (*fits, *(Job(f'judge-{n}-in-{other[-2:]}', 'judge', {'name': n, 'pool': other, 'slow_draws': 0, 'versions': ['as trained'], 'sizes': [10, 20, 50]}, (f'fit-{n}',))
                             for n in data.UNUSED for other in _neighbours(n))), _files(data.UNUSED)),
        Experiment('slopes', 'How overconfident must a model be?', (*first, *_each('slopes', REHEARSAL, sizes=[10, 20, 50])), _files(REHEARSAL)),
        Experiment('controls', 'Does it also happen with bounded scores?',
                   (*first, *(j for s in ('Brier score', 'absolute error', 'error rate') for j in _each('compare', REHEARSAL, '-' + s.replace(' ', '_'), score=s, versions=['as trained'], arms=['log loss'], sizes=[10, 20, 50]))),
                   _files(REHEARSAL)),
        Experiment('clipping', 'Does the cap on the log loss matter?', (*first, *_each('compare', REHEARSAL, '-loose', clip=1e-6, arms=['log loss'], versions=['as trained'])), _files(REHEARSAL)),
        Experiment('questions', 'Does it happen between open language models on multiple-choice questions?',
                   (_collect('questions'), Job('answers-questions', 'answers', {'name': 'questions'}, ('fit-questions',))),
                   _later('questions'), 'a download of 447 MB: published answers of 19 open models to MMLU'),
        Experiment('questions-repair', 'Does a loss shape borrowed from other questions help there?',
                   (_collect('questions'), Job('repair-questions', 'repair', {'name': 'questions'}, ('fit-questions',))), _later('questions')),
        Experiment('questions-surer', 'Would it happen there if the models were surer of themselves? (exploratory)',
                   (_collect('questions'), *(Job(f'surer-{s:g}', 'surer', {'name': 'questions', 'values': [s]}, ('fit-questions',)) for s in (.25, .35, .5, .7, .85, 1.2, 1.5))), _later('questions')),
        Experiment('chat', 'Does it happen between chat models, which are trained in a way that makes them surer?',
                   (_collect('chat'), Job('answers-chat', 'answers', {'name': 'chat'}, ('fit-chat',))),
                   _later('chat'), 'a download of 637 MB: published answers of 29 chat models to MMLU'),
        Experiment('chat-repair', 'Does a borrowed loss shape help there?',
                   (_collect('chat'), Job('repair-chat', 'repair', {'name': 'chat'}, ('fit-chat',))), _later('chat'), 'the same download as `chat`'),
        Experiment('forecasters', 'Does it happen between language models that forecast real events?',
                   (_events(), *(Job(f'forecasters-{k:02d}', 'forecasters', {'name': 'forecasters', 'part': k, 'of': PARTS}, ('fit-forecasters',)) for k in range(PARTS))),
                   _later('forecasters'), 'a download of 95 MB: all forecasts of ForecastBench'),
        Experiment('forecasters-repair', 'Does a borrowed loss shape help there?',
                   (_events(), *(Job(f'borrowed-{k:02d}', 'borrowed', {'name': 'forecasters', 'part': k, 'of': PARTS}, ('fit-forecasters',)) for k in range(PARTS))), _later('forecasters'), 'the same download as `forecasters`'),
        Experiment('tables', 'Does it happen on the tables other people chose to compare models on?', (*fit_tables, *_each('compare', tables)), all_tables, notes=to_come),
        Experiment('tables-remedies', 'Does a borrowed loss shape help there?', (*fit_tables, *_each('judge', tables, slow_draws=2000)), all_tables, notes=to_come),
        *(Experiment(n, f'Does it happen between published image classifiers on {words} photographs?', (_photos(n), Job(f'photos-{n}', 'photos', {'name': n}, (f'fit-{n}',))), _shown(n)) for n, words in (('photos', 'ordinary'), ('photos-hard', 'hard'))),
        *(Experiment(f'{n}-repair', 'Does a borrowed loss shape help there?',
                     (_photos(n), *(Job(f'photofix-{k:02d}', 'photofix', {'name': n, 'part': k, 'of': images.PARTS}, (f'fit-{n}',)) for k in range(images.PARTS))), _shown(n)) for n in images.SETS),
        Experiment('mistakes', 'Is it enough to ask the winner for a few mistakes? (four kinds of studies)',
                   (*fits, *fit_tables, *(_collect(n) for n in ('questions', 'chat')), *(_photos(n) for n in images.SETS),
                    *(j for n in (*data.UNUSED, *tables) for j in _trust(n, 'yes or no', (f'fit-{n}',))), *(j for n in ('questions', 'chat') for j in _trust(n, 'questions', (f'fit-{n}',))),
                    *(j for n in images.SETS for j in _trust(n, 'photographs', (f'fit-{n}',), 8))), (*_files(data.UNUSED), *all_tables)),
        Experiment('mistakes-campaigns', 'Is it enough there?', (*_campaigns()[:11], *_trust('campaigns', 'views', _campaigns()[-1].after, 6))),
        Experiment('masks', 'Do test sets of the usual size name the right network for outlining skin lesions?', *_skin()),
        Experiment('campaigns', 'Do a few purchases among banner views name the wrong model?', _campaigns(),
                   ((str(fetch.FOLDER['campaigns'] / 'criteo_attribution_dataset.tsv.gz'), 'Criteo attribution data', '653 MB', './run fetch campaigns'),)),
        Experiment('flu-old', 'Does one region and one season of flu forecasts name the wrong model by log score?',
                   _flu('flu-old', 'old_scores', (1, 2, 3, 4), path=str(fetch.FOLDER['flu-old'] / 'scores.csv')),
                   ((str(fetch.FOLDER['flu-old'] / 'scores.csv'), 'scores of the FluSight Network, 2010 to 2017', '71 MB', './run fetch flu-old'),)),
        Experiment('flu-new', 'And by the interval score that replaced it?', _flu('flu-new', 'new_scores', (0, 1, 2, 3), folder=str(HUB)),
                   ((str(HUB / 'target-data/target-hospital-admissions.csv'), 'CDC FluSight forecast hub', '2.8 GB', 'git clone https://github.com/cdcepi/FluSight-forecast-hub'),)),
        Experiment('series', 'Does it happen between forecasting methods on small sets of series?',
                   (Job('fit-series', 'intervals', {'name': 'series', 'folder': str(fetch.FOLDER['series'])}), Job('series-series', 'series', {'name': 'series'}, ('fit-series',))),
                   _later('series'), 'a download of 662 MB: 23 sets of prediction intervals from the M4 competition, with the series'),
    ]
    return {x.name: x for x in e}


ALL = build()
