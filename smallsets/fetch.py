"""Get the files of a study. Without --go it only says what would be downloaded; with --go it downloads.

Every file is checked against the published checksum. Finished files are skipped, so a broken download can simply be started again.
"""
import os
import hashlib
import json
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).with_name('sources')
DATA = Path(os.environ.get('DATA_FOLDER', 'data'))
FOLDER = {'questions': DATA / 'open-llm-leaderboard-mmlu', 'chat': DATA / 'open-llm-leaderboard-mmlu-chat', 'series': DATA / 'm4-intervals', 'forecasters': DATA / 'forecastbench',
          'flu-old': DATA / 'flusight-network', 'campaigns': DATA / 'criteo-attribution', 'masks': DATA / 'ham10000'}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_sha(path):
    b = path.read_bytes()
    return hashlib.sha1(b'blob %d\0' % len(b) + b).hexdigest()


def md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def md5_of_parts(path, part=50 << 20):
    """What Amazon's store gives for a file that was sent there in parts."""
    sums = []
    with open(path, 'rb') as f:
        while b := f.read(part):
            sums.append(hashlib.md5(b).digest())
    return f'{hashlib.md5(b"".join(sums)).hexdigest()}-{len(sums)}'


def wanted(name, models=None):
    """-> [(address, target, size, checksum, function that computes it)]"""
    s, home = json.loads((HERE / f'{name}.json').read_text()), FOLDER[name]
    if name in ('series', 'flu-old', 'campaigns'):
        return [(s['address'].format(file=urllib.parse.quote(f)), home / f, size, sha, sha256 if name == 'campaigns' else git_sha) for f, size, sha in s['files']]
    if name == 'forecasters':
        return [(s['address'], home / s['file'], s['size'], s['md5'], md5)]
    if name == 'masks':
        return [(url, home / f, size, sha, md5 if kind == 'md5' else md5_of_parts) for f, url, size, kind, sha in s['files']]
    out = []
    for m, r in s['models'].items():
        if models and m not in models:
            continue
        org, model = m.split('/')
        for f, size, sha in r['files']:
            out.append((s['address'].format(org=org, model=model, run=urllib.parse.quote(r['run']), file=urllib.parse.quote(f)), home / f'{org}__{model}' / f, size, sha, sha256))
    return out


PIECE, SLOW = 1 << 20, ('https://www.forecastbench.org/', 'https://raw.githubusercontent.com/FluSightNetwork/', 'https://huggingface.co/datasets/criteo/',
                        'https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task3_Training_Input')


def in_pieces(url, path, size, at_once=16, say=print):
    """For one large file on a slow line: pieces of 1 MB side by side, each written when it is complete, so nothing is fetched twice."""
    home = path.with_name(path.name + '.pieces')
    home.mkdir(parents=True, exist_ok=True)

    def piece(k):
        out, a, b = home / f'{k:05d}', k * PIECE, min((k + 1) * PIECE, size) - 1
        got = out.with_suffix('.part')
        for t in range(200):
            if out.exists():
                return
            have = got.stat().st_size if got.exists() else 0
            try:
                ask = urllib.request.Request(url, headers={'User-Agent': 'research-download', 'Range': f'bytes={a + have}-{b}'})
                with urllib.request.urlopen(ask, timeout=40) as r, open(got, 'ab') as f:
                    if r.status != 206:
                        raise OSError(f'HTTP {r.status} instead of a piece')
                    while c := r.read(1 << 14):
                        f.write(c)
                if got.stat().st_size == b - a + 1:
                    got.rename(out)
                    say(f'  piece {k + 1} of {-(-size // PIECE)}', flush=True)
            except OSError:
                time.sleep(min(t + 1, 10))
        raise OSError(f'piece {k} of {path.name} could not be fetched')
    n = -(-size // PIECE)
    with ThreadPoolExecutor(at_once) as pool:
        list(pool.map(piece, range(n)))
    with open(path.with_name(path.name + '.part'), 'wb') as f:
        for k in range(n):
            f.write((home / f'{k:05d}').read_bytes())


def one(job):
    url, path, size, sha, check = job
    if path.exists() and path.stat().st_size == size and check(path) == sha:
        return 'had it'
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.part')
    for k in range(5):
        try:
            if url.startswith(SLOW):
                in_pieces(url, path, size)
            else:
                with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'research-download'}), timeout=60) as r, open(tmp, 'wb') as f:
                    while b := r.read(1 << 18):
                        f.write(b)
            if tmp.stat().st_size == size and check(tmp) == sha:
                tmp.rename(path)
                return 'done'
            why = 'checksum differs'
        except OSError as e:
            why = str(e)
        time.sleep(2 * k + 1)
    tmp.unlink(missing_ok=True)
    return f'FAILED {path.name}: {why}'


def main(name, go=False, first=False, at_once=6, say=print):
    """first: one file only, to check the layout before the rest is fetched."""
    jobs = wanted(name)
    if first:
        jobs = sorted(jobs, key=lambda j: j[2])[:1]
    have = sum(p.exists() and p.stat().st_size == size for _, p, size, *_ in jobs)
    say(f'{name}: {len(jobs)} files, {sum(j[2] for j in jobs) / 1e6:.1f} MB, {have} already here')
    say(f'  from {urllib.parse.urlsplit(jobs[0][0]).netloc} to {FOLDER[name]}')
    if not go:
        say('  nothing downloaded; to download, add --go')
        return 2
    with ThreadPoolExecutor(at_once) as pool:
        r = list(pool.map(one, jobs))
    bad = [v for v in r if v.startswith('FAILED')]
    say(f'  {r.count("done")} fetched, {r.count("had it")} were here, {len(bad)} failed')
    for b in bad[:10]:
        say('  ' + b)
    return 1 if bad else 0
