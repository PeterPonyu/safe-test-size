"""The files of a forecasting tournament: what is read, what is left out, and whether a made-up tournament gives the right answer."""
import io
import json
import tarfile

import numpy as np
import pytest

from smallsets import forecasters, more, store


def tournament(path, rounds=6, each=500, seed=0):
    """`calm` is honest; `sure` knows as much and doubles its log-odds; `weak` knows less and is honest."""
    rng = np.random.default_rng(seed)
    with tarfile.open(path, 'w:gz') as tar:
        for r in range(rounds):
            day, n = f'2026-0{r + 1}-05', each
            z = rng.normal(0, 1.6, n)
            y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
            weak = .55 * z + rng.normal(0, .3, n)
            says = {'calm': z, 'sure': 1.7 * z, 'weak': weak, 'always-0.5': 0 * z, 'random-uniform': rng.normal(0, 2, n), 'Imputed Forecaster': z}
            for who, v in says.items():
                f = []
                for k in range(n):
                    base = {'source': 'yfinance' if k % 2 else 'kalshi', 'id': f'q{k}' if k % 2 else f'm{r}-{k}', 'direction': [], 'forecast': float(1 / (1 + np.exp(-v[k]))), 'imputed': False}
                    f += [base | {'resolution_date': f'2026-1{h}-01T00:00:00', 'resolved': True, 'resolved_to': float(y[k] if h == 0 else 1 - y[k])} for h in (1, 0)]      # the later date comes first and says the opposite
                if who == 'weak':                                                                  # one entrant skipped the earliest date of one question: no answer, not the later one
                    del f[1]
                f.append(base | {'id': ['a', 'b'], 'direction': [1, -1], 'resolution_date': '2026-10-01T00:00:00', 'resolved': True, 'resolved_to': 1.})
                f.append(base | {'id': 'open', 'resolution_date': '2026-10-01T00:00:00', 'resolved': False, 'resolved_to': .4})
                f.append(base | {'id': 'filled', 'resolution_date': '2026-10-01T00:00:00', 'resolved': True, 'resolved_to': 1., 'imputed': True})
                f.append(base | {'source': 'kalshi', 'id': 'same event every round', 'resolution_date': '2026-10-01T00:00:00', 'resolved': True, 'resolved_to': 1.})
                b = json.dumps({'organization': 'lab', 'model': who, 'forecast_due_date': day, 'forecasts': f}).encode()
                m = tarfile.TarInfo(f'x/{day}/{day}.lab.{who}.json')
                m.size = len(b)
                tar.addfile(m, io.BytesIO(b))


def test_a_made_up_tournament(tmp_path, monkeypatch):
    monkeypatch.setattr(store, 'PREDICTIONS', tmp_path / 'store')
    tournament(tmp_path / 'f.tar.gz')
    a, notes = forecasters.gather('forecasters', tmp_path / 'f.tar.gz')
    assert sorted(a['names']) == ['lab / calm', 'lab / sure', 'lab / weak'] and len(notes['left out']) == 3
    assert notes['questions'] == 6 * 501 and notes['rounds'] == 6                           # single, decided, answered by the entrant itself
    assert np.isnan(a['p']).sum(0)[[list(a['names']).index(f'lab / {w}') for w in ('calm', 'sure', 'weak')]].tolist() == [0, 0, 6]
    assert a['p'][:, list(a['names']).index('lab / calm')][a['y'] == 1].mean() > .55                                      # the earliest date decides
    s = dict(a)
    (i, j, rows), *rest = forecasters.common(s, least=500)
    assert len(rest) == 2 and len(rows) == 6 * 500 + 1                                                                    # the event asked in every round counts once
    assert forecasters.common(s, least=2300) == []
    store.save_arrays(tmp_path / 'store/forecasters.npz', **a)
    r = [forecasters.forecasters('forecasters', part=k, of=2, sizes=(10, 20, 50), least=500, draws=20_000) for k in (0, 1)]
    pairs, counts = (more.stack([x[k] for x in r]) for k in ('pairs', 'counts'))
    p = pairs[pairs.score == 'log loss'].set_index(['version', 'worse', 'better'])
    assert ('as trained', 'lab / weak', 'lab / calm') in p.index and ('recalibrated', 'lab / sure', 'lab / calm') not in p.index
    m = more.stack([x['models'] for x in r]).query("version == 'as trained' and score == 'log loss'")
    slope = dict(zip([*m['first'], *m['second']], [*m.slope_first, *m.slope_second]))
    assert slope['lab / sure'] == pytest.approx(1 / 1.7, abs=.12) and slope['lab / calm'] == pytest.approx(1, abs=.15)
    t = more.stack([forecasters.borrowed('forecasters', part=k, of=2, least=500, draws=20_000)['tests'] for k in (0, 1)])
    assert set(t.test) >= {'t-test', 'borrowed shape'} and {'Brier score', 'log loss'} == set(pairs.score)
