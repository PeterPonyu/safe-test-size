"""Data sets.

Each set is split once: training rows, calibration rows, and a large held-out pool that stands in for the truth.
Small test sets are later drawn from that pool. A block is the unit that may share an error: a census area, a week, a patient.
"""
import os
import io
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get('DATA_FOLDER', 'data'))
CENSUS = {s: ROOT / 'acs-pums-2018-1yr' / f'csv_p{s}.zip' for s in ('ca', 'ny', 'tx')}
AIR = ROOT / 'uci-beijing-air-501/beijing+multi+site+air+quality+data.zip'
PARKINSONS = ROOT / 'uci-parkinsons-telemonitoring-189/parkinsons+telemonitoring.zip'

TASKS = {'income': 'ACSIncome', 'coverage': 'ACSPublicCoverage', 'mobility': 'ACSMobility',
         'employment': 'ACSEmployment', 'travel': 'ACSTravelTime'}
NUMERIC = {'AGEP', 'SCHL', 'WKHP', 'JWMNP', 'PINCP', 'POVPIP'}          # every other census column is a category code

ALL_CENSUS = tuple(f'{t}-{s}' for t in TASKS for s in CENSUS)
USED = ('income-ny', 'income-tx')                                        # development data
UNUSED = tuple(d for d in ALL_CENSUS if d not in USED)
STATIONS = tuple(f'air-{i:02d}' for i in range(12))                      # Beijing stations in alphabetical order, development data
TRAIN, CALIBRATE, HELD = 6000, 3000, 40_000


@dataclass(frozen=True)
class Part:
    X: np.ndarray
    y: np.ndarray
    block: np.ndarray

    def __len__(self):
        return len(self.y)


@dataclass(frozen=True)
class DataSet:
    name: str
    features: tuple
    categorical: tuple          # column numbers that hold category codes
    train: Part
    calibrate: Part
    held: Part


def source(name):
    """The raw file a set is read from."""
    if name.startswith('air-'):
        return AIR
    return PARKINSONS if name == 'parkinsons' else CENSUS[name.split('-')[1]]


def _split(X, y, block, seed):
    p = np.random.default_rng(seed).permutation(len(y))
    cut = np.cumsum([0, TRAIN, CALIBRATE, HELD])
    return [Part(X[i], y[i], block[i]) for i in (p[a:b] for a, b in zip(cut, cut[1:]))]


def _census(name, seed):
    import folktables
    task, state = name.split('-')
    problem = getattr(folktables, TASKS[task])
    need = {*problem.features, problem.target, 'PUMA', 'PWGTP', 'AGEP', 'PINCP', 'WKHP', 'ESR', 'RAC1P'}
    with zipfile.ZipFile(CENSUS[state]) as z:
        csv = next(n for n in z.namelist() if n.lower().endswith('.csv'))
        table = pd.read_csv(z.open(csv), usecols=lambda c: c in need)
    X, y, _ = problem.df_to_numpy(table)
    area = problem._preprocess(table)['PUMA'].to_numpy()
    features = tuple(problem.features)
    assert problem.target not in features and len(area) == len(y)
    return DataSet(name, features, tuple(i for i, f in enumerate(features) if f not in NUMERIC),
                   *_split(X.astype(float), y.astype(np.int8), area, seed))


def _air(name, seed):
    outer = zipfile.ZipFile(AIR)
    inner = zipfile.ZipFile(io.BytesIO(outer.read('PRSA2017_Data_20130301-20170228.zip')))
    csv = sorted(n for n in inner.namelist() if n.endswith('.csv'))[int(name[4:])]
    features = ('month', 'hour', 'TEMP', 'PRES', 'DEWP', 'RAIN', 'WSPM')
    d = pd.read_csv(inner.open(csv))[[*features, 'PM2.5']].dropna()
    return DataSet(name, features, (), *_split(d[list(features)].to_numpy(float), (d['PM2.5'] > 75).to_numpy(np.int8),
                                               d.index.to_numpy() // 168, seed))


def load(name, seed=3):
    if name.startswith('air-'):
        return _air(name, seed)
    if name in ALL_CENSUS:
        return _census(name, seed)
    raise KeyError(f'unknown data set {name!r}')
