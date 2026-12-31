"""Command line. `run list` shows everything; `run plan X` is the dry run; `run go X` computes what is missing."""
import argparse
import sys
from pathlib import Path

from . import experiments, fetch, images, jobs, public, store


def gather(name, table):
    """All tables of one kind that an experiment has produced so far."""
    import pandas as pd
    files = sorted((store.RESULTS / name).glob(f'*.{table}.csv'))
    if not files:
        raise SystemExit(f'no {table} results for {name} yet')
    return pd.concat([pd.read_csv(f) for f in files if f.stat().st_size > 2], ignore_index=True)


def decisive(t):
    """Scores that are only reported do not decide."""
    return t[t.score != 'Brier score']


def missing(x):
    return [n for n in x.needs if not Path(n[0]).exists()]


def show_plan(x):
    from collections import Counter
    print(f'{x.name}: {x.question}')
    if x.notes:
        print(' ', x.notes)
    c = Counter((j.stage, jobs.state(x, j)) for j in x.jobs)
    for (stage, s), k in sorted(c.items()):
        print(f'  {k:3d} {stage:8s} {s}')
    left = sum(jobs.seconds(j) for j in x.jobs if jobs.state(x, j) != 'done')
    print(f'  machine time left: {left / 60:.0f} min on one core, about {left / 60 / 8:.0f} min on eight')
    for path, what, size, origin in x.needs:
        print(f'  {"have   " if Path(path).exists() else "MISSING"} {what} {size} {path}' + ('' if Path(path).exists() else f'   from {origin}'))
    if x.ask:
        print('  first:', x.ask)


def main(argv=None):
    p = argparse.ArgumentParser(prog='run', description=__doc__)
    s = p.add_subparsers(dest='do', required=True)
    s.add_parser('list')
    for name in ('plan', 'score', 'promise'):
        s.add_parser(name).add_argument('experiment')
    g = s.add_parser('go')
    g.add_argument('experiment')
    g.add_argument('--at-once', type=int, default=8)
    g.add_argument('--redo', action='store_true')
    j = s.add_parser('job')
    j.add_argument('experiment')
    j.add_argument('key')
    f = s.add_parser('fetch', help='what a study would download; --go downloads it')
    f.add_argument('experiment', choices=list(fetch.FOLDER))
    f.add_argument('--go', action='store_true')
    f.add_argument('--first', action='store_true', help='one small file, to check the layout')
    f.add_argument('--at-once', type=int, default=6)
    t = s.add_parser('size', help='two CSV columns of per-example losses -> how large a test set has to be')
    t.add_argument('csv')
    t.add_argument('--alpha', type=float, default=.005)
    a = p.parse_args(argv)
    if a.do == 'list':
        for x in experiments.ALL.values():
            done = sum(jobs.state(x, j) == 'done' for j in x.jobs)
            print(f'{x.name:17s} {done:3d}/{len(x.jobs):<3d} {("to download   " if x.ask else "inputs missing") if missing(x) else "             "} {x.question}')
        return 0
    if a.do == 'fetch':
        return fetch.main(a.experiment, a.go, a.first, a.at_once)
    if a.do == 'size':
        from . import planner
        return planner.main(a.csv, a.alpha)
    x = experiments.ALL[a.experiment]
    if a.do == 'plan':
        show_plan(x)
    elif a.do == 'job':
        jobs.work(x, next(j for j in x.jobs if j.key == a.key))
    elif a.do == 'go':
        if missing(x):
            show_plan(x)
            return 2
        return 1 if jobs.run(x, a.at_once, a.redo) else 0
    elif a.do == 'promise':
        from . import promise
        return promise.verdict(a.experiment, gather(a.experiment, 'pairs'), gather(a.experiment, 'counts'))
    elif a.do == 'score':
        from . import score
        base = {'remedies': 'census', 'remedies-used': 'rehearsal', 'borrowing': 'rehearsal', 'borrowing-away': 'shift', 'tables-remedies': 'tables'}.get(a.experiment)
        if base:
            return 0 if score.show_remedies(gather(a.experiment, 'tests'), gather(base, 'pairs'), gather(base, 'counts')) else 1
        if a.experiment in ('questions-repair', 'chat-repair', 'forecasters-repair', 'photos-repair', 'photos-hard-repair'):
            from . import repair
            base = a.experiment.removesuffix('-repair')
            return repair.verdict(gather(a.experiment, 'tests'), decisive(gather(base, 'pairs')), decisive(gather(base, 'counts')))
        if a.experiment in ('mistakes', 'mistakes-campaigns'):
            from . import mistakes
            t, bad = gather(a.experiment, 'trust'), 0
            for base in {'mistakes-campaigns': ('campaigns',)}.get(a.experiment, ('census', 'tables', 'chat', 'questions', 'photos', 'photos-hard')):
                p, c = (gather(base, k) for k in ('pairs', 'counts'))
                if a.experiment == 'mistakes':
                    print(f'\n{base}')
                bad += mistakes.verdict(base, t[t.data.isin(p.data.unique())], p, c)
            return bad
        if a.experiment == 'masks':
            from . import skin
            return skin.verdict(*(gather('masks', k) for k in ('pairs', 'counts', 'tests')))
        if a.experiment == 'campaigns':
            from . import campaigns
            return campaigns.verdict(*(gather('campaigns', k) for k in ('pairs', 'counts', 'tests', 'sets')))
        if a.experiment in ('flu-old', 'flu-new'):
            from . import flu
            return flu.verdict(a.experiment, *(gather(a.experiment, k) for k in ('sets', 'pairs', 'counts')))
        if a.experiment in fetch.FOLDER:
            from . import more
            return more.verdict(a.experiment, decisive(gather(a.experiment, 'pairs')), decisive(gather(a.experiment, 'counts')))
        if a.experiment in images.SETS:
            from . import more
            both = {n: [decisive(gather(n, k)) for k in ('pairs', 'counts')] for n in images.SETS}
            bad = more.verdict(a.experiment, *both[a.experiment])
            print()
            return images.compare(both['photos'], both['photos-hard']) or bad
        if a.experiment == 'tables':
            return public.verdict(gather('tables', 'pairs'), gather('tables', 'counts'))
        return score.show(a.experiment, gather(a.experiment, 'pairs'), gather(a.experiment, 'counts'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
