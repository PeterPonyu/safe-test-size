"""Results on disk. Every result has a receipt: what went in, which code made it, how long it took. Nothing is half-written."""
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HOME = Path(__file__).resolve().parents[1]
PREDICTIONS = Path(os.environ.get('SMALLSETS_STORE', HOME / 'store'))
RESULTS = Path(os.environ.get('SMALLSETS_RESULTS', HOME / 'results'))


def sha(path, size=1 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while b := f.read(size):
            h.update(b)
    return h.hexdigest()


def code(*modules):
    """Checksums of the source files that shape a result."""
    return {m: sha(Path(__file__).with_name(f'{m}.py')) for m in modules}


def fingerprint(stage, params, modules):
    text = json.dumps([stage, params, code(*modules)], sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _replace(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp.{os.getpid()}')
    write(tmp)
    os.replace(tmp, path)


def save_arrays(path, **arrays):
    def write(tmp):
        with open(tmp, 'wb') as f:
            np.savez_compressed(f, **arrays)
    _replace(Path(path), write)


def save_table(path, table):
    _replace(Path(path), lambda tmp: table.to_csv(tmp, index=False, float_format='%.6g'))


def save_json(path, value):
    _replace(Path(path), lambda tmp: tmp.write_text(json.dumps(value, indent=1, default=str) + '\n'))


def versions():
    import importlib.metadata as m
    return {'python': sys.version.split()[0]} | {p: m.version(p) for p in ('numpy', 'scipy', 'pandas', 'scikit-learn', 'numba', 'folktables')}


class Receipt:
    """with Receipt(path, ...) as r: r.outputs = [...]   -> written only when the block succeeds."""

    def __init__(self, path, **fields):
        self.path, self.fields, self.outputs = Path(path), fields, []

    def __enter__(self):
        self.t0, self.started = time.time(), datetime.now(timezone.utc).isoformat(timespec='seconds')
        return self

    def __exit__(self, kind, *_):
        if kind is None:
            save_json(self.path, self.fields | {'started': self.started, 'seconds': round(time.time() - self.t0, 1), 'versions': versions(),
                                                'outputs': {Path(p).name: sha(p) for p in self.outputs}})


def read_receipt(path):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return None


def intact(receipt_path):
    """Do the files a receipt lists still have the recorded checksums?"""
    r = read_receipt(receipt_path)
    return bool(r) and all((Path(receipt_path).parent / f).exists() and sha(Path(receipt_path).parent / f) == h for f, h in r['outputs'].items())
