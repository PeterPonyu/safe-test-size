"""How other groups wrote their files down. Only reading."""
import hashlib
import json
import re
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


KEYS = 'open-llm-leaderboard-mmlu'                                                 # the folder of the base models


def _name(subject, texts):
    """One name per question, the same for every model. A question asked twice gets a counter."""
    k = pd.Series([hashlib.sha1((subject + '\n' + t.strip()).encode()).hexdigest()[:16] for t in texts])
    return (k + '-' + k.groupby(k).cumcount().astype(str)).tolist()


@lru_cache(None)
def right_options(folder, subject):
    """The answer key of a subject. Runs up to September 2023 wrote it down (`gold`, a number); later ones left it empty. If no run in this folder has it,
    the base models' runs next to it do. -> {question: option}"""
    folder = Path(folder)
    for p in (*sorted(folder.glob(f'*/*hendrycksTest-{subject}|*.parquet')), *sorted((folder.parent / KEYS).glob(f'*/*hendrycksTest-{subject}|*.parquet'))):
        columns = pq.read_schema(p)
        if 'gold' in columns.names and columns.field('gold').type == pa.int64():
            t = pq.read_table(p, columns=['example', 'gold'])
            return dict(zip(_name(subject, t['example'].to_pylist()), t['gold'].to_pylist()))
    raise ValueError(f'no file in {folder} says which answers are right in {subject}')


def read_answers(path):
    """One subject answered by one model. -> table with a name per question, the right option and the log-likelihoods of all options.
    Every file also says whether the model's favourite was right (`acc`), so a wrong answer key cannot go unnoticed. One model's files hold all numbers as text."""
    path = Path(path)
    have = pq.read_schema(path).names
    says = 'acc' if 'acc' in have else 'metrics'
    for c in ('example', 'predictions', says):
        if c not in have:
            raise ValueError(f'{path.name}: no column {c!r}, only {have}')
    t = pq.read_table(path, columns=['example', 'predictions', says]).to_pydict()
    logp = [json.loads(v) if isinstance(v, str) else v for v in t['predictions']]
    marks = [float(a['acc'] if isinstance(a, dict) else a) for a in t[says]]
    if any(len(v) < 2 or None in v or not np.isfinite(v).all() or max(v) > 1e-6 for v in logp):
        raise ValueError(f'{path.name}: not log-likelihoods')
    subject = re.search(r'hendrycksTest-([a-z_]+)', path.name).group(1)
    names, key = _name(subject, t['example']), right_options(path.parent.parent, subject)
    gold = [key[q] for q in names]
    wrong = sum((int(np.argmax(v)) == g) != (a > .5) for v, g, a in zip(logp, gold, marks))
    if wrong:
        raise ValueError(f'{path.name}: {wrong} questions whose published mark does not fit the answer key')
    return pd.DataFrame({'key': names, 'subject': subject, 'gold': np.array(gold, int), 'logp': logp})


def read_steps(path):
    """A competition file: one series per row, its name first, then one value per step."""
    t = pd.read_csv(path)
    t = t.set_index(t.columns[0]).apply(pd.to_numeric, errors='coerce')
    t.index = t.index.astype(str).str.strip().str.strip('"')
    return t


def unpack(rar, folder):
    """RAR archives are opened with bsdtar. -> the lower and the upper file."""
    subprocess.run(['bsdtar', '-xf', str(rar), '-C', str(folder)], check=True)
    f = [p for p in Path(folder).rglob('*.csv') if not p.name.startswith('.')]
    side = {s: [p for p in f if s in p.name.lower()] for s in ('lower', 'upper')}
    if any(len(v) != 1 for v in side.values()):
        raise ValueError(f'{Path(rar).name}: expected one lower and one upper file, found {[p.name for p in f]}')
    return side['lower'][0], side['upper'][0]
