"""The image stages on made-up classifiers: recalibration finds the confidence that was put in, and the sure but worse classifier wins small tests."""
import numpy as np
import pytest

from smallsets import images, more


@pytest.fixture
def made_up(tmp_path, monkeypatch):
    monkeypatch.setattr(images, 'HOME', tmp_path)
    rng, n, c = np.random.default_rng(0), 4000, 20
    gold = rng.integers(0, c, n)
    out = tmp_path / 'outputs' / 'imagenet-v2'
    out.mkdir(parents=True)
    for name, skill, sure in (('honest', 3., 1.), ('sure', 2.9, 3.)):
        z = rng.normal(size=(n, c)) * 1.
        z[np.arange(n), gold] += skill
        z = z * skill                                                         # the log likelihood ratio of a shift by `skill` in unit noise
        np.savez(out / f'{name}.npz', z=(sure * z).astype(np.float32), gold=gold.astype(np.int16), classes=np.arange(c) * 50)
    return images.develop('photos')


def test_recalibration(made_up):
    a, notes = made_up
    assert notes == {'classifiers': 2, 'photographs': 4000, 'classes': 20}
    assert list(a['names']) == ['honest', 'sure']
    assert abs(a['factor'][0] - 1) < .12 and abs(a['factor'][1] - 1 / 3) < .05
    assert a['plain'][:, 1].mean() > a['fixed'][:, 1].mean() + .05
    assert a['calibration'].sum() == 1000 and len(np.unique(a['block'])) == 20


def test_small_tests(made_up, monkeypatch):
    monkeypatch.setattr(more, 'stored', lambda name: made_up[0])
    t = images.photos('photos', sizes=[10, 20, 50], draws=20_000)
    p = t['pairs'][t['pairs'].version == 'as trained']
    assert len(p) == 1 and p.worse.iloc[0] == 'sure'
    r = images.photofix('photos', draws=5000)['tests']
    assert set(r.n) == {10, 20, 50} and (r.wrong >= 0).all()
    ordinary = t['pairs'], t['counts']
    share = images.affected(*ordinary)
    assert set(share) == {10, 20, 50} and share[20] == 100
    assert images.compare((t['pairs'].assign(z_blocks=0.), t['counts']), ordinary, say=lambda *_: None) == 0
