"""Run what is missing, skip what is done, never leave half a result."""
import inspect
import os
import subprocess
import sys
import time
import traceback
from statistics import median

import numpy as np

from . import campaign_files, campaigns, flu, flu_files, forecasters, images, mistakes, more, public, repair, skin, stages, store, surer
from .resample import draws_for

PLACES = (stages, more, repair, surer, forecasters, public, images, flu, flu_files, campaigns, campaign_files, skin, mistakes)
CODE = {k: v for m in PLACES for k, v in m.CODE.items()}
STORED = ('fit', *more.PREPARES, *forecasters.PREPARES, *public.PREPARES, *images.PREPARES, *flu_files.PREPARES, *campaign_files.PREPARES, *skin.PREPARES)                                                    # stages whose result is read by later jobs
GUESS = {'trust': 120, 'outlines': 20, 'masks': 300, 'maskfix': 400, 'exam': 30, 'views': 180, 'train': 600, 'ad_compare': 600, 'ad_repair': 600, 'ad_sets': 60, 'old_scores': 60, 'new_scores': 600, 'seasons': 60, 'drawn': 400, 'fit': 300, 'table': 300, 'compare': 150, 'judge': 600, 'slopes': 1200, 'collect': 60, 'answers': 300, 'intervals': 900, 'series': 300, 'repair': 900, 'surer': 60, 'gather': 120, 'forecasters': 900, 'borrowed': 900, 'develop': 300, 'photos': 3600, 'photofix': 900}                    # seconds on one efficiency core, until receipts say better


def function(stage):
    return getattr(next(m for m in PLACES if stage in m.CODE), stage)


def home(experiment, job):
    return store.PREDICTIONS if job.stage in STORED else store.RESULTS / experiment.name


def receipt_path(experiment, job):
    return home(experiment, job) / (job.params['name'] + '.json' if job.stage in STORED else job.key + '.json')


def mark(experiment, job):
    """Changes whenever the parameters, the code of this stage or the predictions it reads change."""
    made_from = [store.read_receipt(store.PREDICTIONS / f'{a[4:]}.json') for a in job.after]
    return store.fingerprint(job.stage, [job.params, [r and r['outputs'] for r in made_from]], CODE[job.stage])


def state(experiment, job):
    r = store.read_receipt(receipt_path(experiment, job))
    if r is None:
        return 'failed' if receipt_path(experiment, job).with_suffix('.error.txt').exists() else 'to do'
    if r['fingerprint'] != mark(experiment, job):
        return 'outdated'
    return 'done' if store.intact(receipt_path(experiment, job)) else 'damaged'


def work(experiment, job):
    """Run one job in this process."""
    path = receipt_path(experiment, job)
    path.with_suffix('.error.txt').unlink(missing_ok=True)
    try:
        fields = dict(experiment=experiment.name, job=job.key, stage=job.stage, params=job.params, fingerprint=mark(experiment, job), code=store.code(*CODE[job.stage]))
        if job.stage == 'fit' and not job.params['name'].startswith('toy'):
            fields['inputs'] = {str(p): store.sha(p) for p in {stages.data.source(n) for n in (job.params['name'], *job.params['others'])}}
        if job.stage == 'table':
            p = public.HOME / f'{public.listed()[job.params["name"]]["number"]}.pq'
            fields['inputs'] = {str(p): store.sha(p)}
        with store.Receipt(path, **fields) as r:
            made = function(job.stage)(**job.params)
            if job.stage in STORED:
                arrays, notes = made
                r.fields['notes'] = notes
                out = path.with_suffix('.npz')
                store.save_arrays(out, **arrays)
                r.outputs.append(out)
            else:
                for name, table in made.items():
                    out = path.with_name(f'{job.key}.{name}.csv')
                    store.save_table(out, table)
                    r.outputs.append(out)
    except Exception:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.with_suffix('.error.txt').write_text(traceback.format_exc())
        raise


def effort(stage, params):
    """How much a job draws, in random numbers; only ratios between jobs of one stage matter."""
    p = {k: v.default for k, v in inspect.signature(function(stage)).parameters.items()} | params
    if stage not in ('compare', 'judge', 'slopes'):
        return 1.
    many = {'compare': lambda n: p['draws'] or draws_for(n), 'slopes': lambda n: p['draws'],
            'judge': lambda n: 100_000 + p['draws'] + .07 * p['slow_draws'] * p['resamples']}[stage]                    # weights: measured running times
    return float(sum(n * many(n) for n in p['sizes']) * np.prod([len(p[k]) for k in ('arms', 'versions', 'pools', 'values') if k in p]))


def seconds(job):
    """What a job should take on one core here, from the finished jobs of the same stage."""
    done = [r['seconds'] / effort(job.stage, r['params']) for f in (store.PREDICTIONS.glob('*.json') if job.stage in STORED else store.RESULTS.glob(f'*/{job.stage}*.json'))
            if (r := store.read_receipt(f)) and r.get('stage') == job.stage and 'toy' not in r['job']]
    return effort(job.stage, job.params) * (median(done) if done else GUESS[job.stage] / effort(job.stage, {}))


def run(experiment, at_once=8, redo=False, say=print):
    """Start every job that is not done, a few at a time, each in its own process. -> number of failures."""
    waiting = [j for j in experiment.jobs if redo or state(experiment, j) != 'done']
    say(f'{experiment.name}: {len(waiting)} of {len(experiment.jobs)} jobs to run', flush=True)
    keys, running, failed, t0 = {j.key for j in waiting}, {}, set(), time.time()
    env = os.environ | {k: '1' for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')}
    while waiting or running:
        for j in [j for j in waiting if any(a in failed for a in j.after)]:
            waiting.remove(j)
            failed.add(j.key)
            say(f'  skipped {j.key}: its predictions are missing', flush=True)
        ready = [j for j in waiting if not any(a in keys for a in j.after)]
        while ready and len(running) < at_once:
            j = ready.pop(0)
            waiting.remove(j)
            running[j.key] = subprocess.Popen([sys.executable, '-W', 'ignore', '-m', 'smallsets', 'job', experiment.name, j.key], cwd=store.HOME, env=env,
                                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL), time.time()
        for k, (p, t) in list(running.items()):
            if p.poll() is not None:
                del running[k]
                keys.discard(k)
                if p.returncode:
                    failed.add(k)
                say(f'  {"FAILED " if p.returncode else "done   "}{k}  {time.time() - t:.0f} s   ({len(waiting) + len(running)} left, {time.time() - t0:.0f} s so far)', flush=True)
        time.sleep(.2)
    return len(failed)
