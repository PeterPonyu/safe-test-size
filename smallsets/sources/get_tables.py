"""Fetches the files listed in tables.json, many pieces side by side because the line gives each connection only a few kB/s.   python -m smallsets.sources.get_tables

Finished files are skipped, and pieces that have arrived are kept, so it can be started again at any time.
"""
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from smallsets import public

LARGEST, PIECE, AT_ONCE = 200e6, 1 << 19, 40


def curl(*more):
    return subprocess.run(['curl', '-sL', '--connect-timeout', '60', *more], capture_output=True, text=True)


def size(t):
    """Bytes of the file, from the answer to a request for its first byte."""
    for _ in range(10):
        head = curl('-m', '90', '-r', '0-0', '-D', '-', '-o', '/dev/null', t['address']).stdout.lower()
        found = [line.split('/')[-1].strip() for line in head.splitlines() if line.startswith('content-range:')]
        if found and found[-1].isdigit():
            return int(found[-1])
    return 0


def piece(t, a, b):
    """Bytes a to b - 1 of a table, in a file of their own."""
    out = public.HOME / f'{t["number"]}.pieces' / f'{a:010d}'
    tmp = out.with_suffix('.part')
    for _ in range(40):
        if out.exists():
            break
        have = tmp.stat().st_size if tmp.exists() else 0
        if have < b - a:
            with open(tmp, 'ab') as f:
                r = subprocess.run(['curl', '-sLf', '--connect-timeout', '60', '-m', '240', '-r', f'{a + have}-{b - 1}', t['address']], stdout=f)
                have = f.tell()
        if have == b - a:
            tmp.rename(out)
        elif have > b - a:                                                      # the server sent more than was asked for
            tmp.unlink()
    return out.exists()


def finish(t, n):
    """Puts the pieces together, reads the file once and only then gives it its name."""
    home, p = public.HOME / f'{t["number"]}.pieces', public.HOME / f'{t["number"]}.pq'
    parts = sorted(q for q in home.iterdir() if q.suffix != '.part')
    if sum(q.stat().st_size for q in parts) != n:
        return 'not complete'
    tmp = p.with_suffix('.whole')
    with open(tmp, 'wb') as f:
        for q in parts:
            f.write(q.read_bytes())
    try:
        pd.read_parquet(tmp, columns=[t['target']])
    except (OSError, ValueError, KeyError) as e:
        tmp.unlink()
        return f'LEFT OUT, all {n} bytes are here but cannot be read: {str(e)[:60]}'
    tmp.rename(p)
    for q in parts:
        q.unlink()
    home.rmdir()
    return f'{n / 1e6:.1f} MB'


def main():
    public.HOME.mkdir(parents=True, exist_ok=True)
    want = [t for t in json.loads(public.SOURCE.read_text())['tables'] if not (public.HOME / f'{t["number"]}.pq').exists()]
    with ThreadPoolExecutor(AT_ONCE) as pool:
        total = dict(zip((t['number'] for t in want), pool.map(size, want)))
        jobs, left = {}, {}
        for t in sorted(want, key=lambda t: total[t['number']]):                # small files first, so that work can begin
            n = total[t['number']]
            if not 0 < n <= LARGEST:
                print(t['name'], 'left out:', 'no answer' if not n else 'larger than 200 MB', flush=True)
                continue
            home = public.HOME / f'{t["number"]}.pieces'
            home.mkdir(exist_ok=True)
            old = public.HOME / f'{t["number"]}.part'                          # a file fetched from its start in one piece
            if old.exists():
                b = old.read_bytes()
                for a in range(0, len(b) - PIECE + 1, PIECE):
                    (home / f'{a:010d}').write_bytes(b[a:a + PIECE])
                old.unlink()
            cuts = [(a, min(a + PIECE, n)) for a in range(0, n, PIECE)]
            left[t['number']] = len(cuts)
            jobs |= {pool.submit(piece, t, a, b): t for a, b in cuts}
        print(f'{len(left)} files, {sum(total[k] for k in left) / 1e6:.0f} MB, {len(jobs)} pieces', flush=True)
        for k, j in enumerate(as_completed(jobs), 1):
            t = jobs[j]
            left[t['number']] -= 1
            if not left[t['number']]:
                print(f'{t["name"]:40s} {finish(t, total[t["number"]])}   ({k} of {len(jobs)} pieces)', flush=True)


if __name__ == '__main__':
    main()
