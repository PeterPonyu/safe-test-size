"""Outlining: the measures against slow and simple versions, the random turns, the split, a short training, and the five rules on made-up scores."""
import numpy as np
import pandas as pd
import pytest

from smallsets import skin, store
from smallsets.sources import run_masks as rm

torch = pytest.importorskip('torch')


def blobs(k, h=rm.HIGH, w=rm.WIDE, seed=0):
    from scipy.ndimage import gaussian_filter
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(k):
        z = gaussian_filter(rng.normal(size=(h, w)), 25)
        out.append(z > np.quantile(z, rng.uniform(.6, .97)))
    return np.array(out)


def test_distance_and_overlap():
    from scipy import ndimage
    p, t = blobs(12, seed=1), blobs(12, seed=2)
    p[3] = t[3]
    p[4] = False
    p[5] = np.roll(t[5], 7, 1)
    for a, b in zip(p, t):
        if not a.any():
            assert rm.distance(torch.tensor(a), torch.tensor(b)) == 750
            continue
        edge = [m & ~ndimage.binary_erosion(m) for m in (a, b)]                                      # SciPy also counts pixels at the border
        far = [np.quantile(ndimage.distance_transform_edt(~edge[1 - k])[edge[k]], .95) for k in (0, 1)]
        assert rm.distance(torch.tensor(a), torch.tensor(b)) == pytest.approx(max(far), rel=1e-4)

    class Shown(torch.nn.Module):
        """Takes the picture itself for the answer, so the outline it returns is known."""

        def forward(self, x):
            return x[:, :1]
    seen = np.zeros((2, rm.H, rm.W, 3), np.uint8)
    seen[0, 48:144, 64:192] = 255                                                                    # at full size: rows 112.5 to 337.5, columns 150 to 450
    truth = np.zeros((2, rm.HIGH, rm.WIDE), bool)
    truth[0, 113:337, 150:450] = truth[1, 10:20, 10:20] = True
    over, far, area = rm.measure(Shown(), seen, np.packbits(truth.reshape(2, -1), axis=1), device='cpu')
    assert over[0] < .02 and far[0] < 3 and area[0] == pytest.approx(truth[0].sum(), rel=.03)
    assert over[1] == 1 and far[1] == 750 and area[1] == 0


def test_split_keeps_lesions_together():
    rng = np.random.default_rng(0)
    lesion = np.array([f'L{k}' for k in rng.integers(0, 7000, 10_015)])
    part = rm.split(np.arange(len(lesion)), lesion)
    assert pd.Series(part).groupby(lesion).nunique().max() == 1
    assert 1500 <= (part == 0).sum() <= 1510 and 490 <= (part == 1).sum() <= 510


def test_turns_move_photograph_and_outline_together():
    rng = torch.Generator().manual_seed(0)
    y = torch.tensor(blobs(16, rm.H, rm.W, seed=3))[:, None].float()
    x, z = rm.bend(y.repeat(1, 3, 1, 1), y, rng)
    m = x[:, :1]
    middle = (m.amax((1, 2, 3), keepdim=True) + m.amin((1, 2, 3), keepdim=True)) / 2
    assert ((m > middle).float() - z).abs().mean() < .02
    r = torch.zeros(1, 1, rm.H, rm.W)                                                                 # a turned circle stays a circle
    a, b = torch.meshgrid(torch.arange(rm.H), torch.arange(rm.W), indexing='ij')
    r[0, 0] = ((a - 95.5) ** 2 + (b - 127.5) ** 2 < 40 ** 2)
    _, z = rm.bend(r.repeat(8, 3, 1, 1), r.repeat(8, 1, 1, 1), rng)
    for v in z[:, 0]:
        i = v.nonzero().float()
        i = i[(i - torch.tensor([95.5, 127.5])).norm(dim=1) < 60]
        e = torch.linalg.eigvalsh(torch.cov(i.T))
        assert e[1] / e[0] < 1.05


def test_training_learns(monkeypatch):
    monkeypatch.setattr(rm, 'BATCH', 8)                                    # short: 48 steps, most of them while the step size still grows
    monkeypatch.setattr(rm, 'STEP', 3e-3)
    if not (rm.WEIGHTS / 'mobilenetv2_100.ra_in1k.safetensors').exists():
        pytest.skip('no weights here')
    torch.set_num_threads(4)
    truth = blobs(48, seed=5)
    seen = np.stack([np.repeat((60 + 120 * t[::1])[:, :, None], 3, 2) for t in truth]).astype(np.uint8)
    seen = torch.nn.functional.interpolate(torch.tensor(seen).permute(0, 3, 1, 2).float(), (rm.H, rm.W), mode='area').permute(0, 2, 3, 1).numpy().astype(np.uint8)
    bits = np.packbits(truth.reshape(48, -1), axis=1)
    net = rm.build('MobileNetV2', 'FPN')
    rm.train(net, seen[:32], bits[:32], 0, rounds=12, device='cpu')
    over = rm.measure(net, seen[32:], bits[32:], device='cpu')[0]
    assert over.mean() < .35, over.mean()


@pytest.fixture
def made(tmp_path, monkeypatch):
    """Three networks. `blind` is a little closer than `good` on most photographs, but misses one lesion in 40 completely; `plain` is worse by a normal amount."""
    monkeypatch.setattr(store, 'PREDICTIONS', tmp_path)
    rng, n = np.random.default_rng(0), 9000
    miss, hard = rng.random(n) < 1 / 40, rng.normal(0, .02, n)
    lesion = np.array([f'L{k}' for k in rng.integers(0, 6500, n)])
    part = rm.split(np.arange(n), lesion, 500, 500)
    np.savez(tmp_path / 'split.npz', photo=np.arange(n), lesion=lesion, part=part)
    k = part > 0
    for name, shift, far, lost in (('good', 0, 0, False), ('blind', -.001, -3, True), ('plain', .004, 1, False)):
        d = np.where(miss & lost, 300., 14 + far + rng.normal(0, 3, n))
        np.savez(tmp_path / f'{name}.npz', photo=np.arange(n)[k], overlap=(.1 + hard + shift + rng.normal(0, .02, n))[k], distance=np.clip(d, 0, 750)[k], area=np.where(miss & lost, 0, 5000)[k])
    a, notes = skin.outlines('skin', tmp_path)
    store.save_arrays(tmp_path / 'skin.npz', **a)
    return a, notes


def test_rules(made):
    a, notes = made
    assert notes['networks'] == 3 and a['overlap'].shape == (notes['photographs'], 3) and a['empty'][list(a['names']).index('blind')] > 100
    parts = [skin.masks('skin', s, draws=20_000) for s in skin.SCORES]
    pairs, counts = (pd.concat([p[k] for p in parts]) for k in ('pairs', 'counts'))
    tests = pd.concat([skin.maskfix('skin', s, k, 2, draws=20_000)['tests'] for s in skin.SCORES for k in range(2)])
    says = []
    skin.verdict(pairs, counts, tests, says.append)
    text = '\n'.join(says)
    assert 'met     1.' in text and 'met     2.' in text and 'met     4.' in text, text
    calm, says = [t[(t.worse != 'blind') & (t.better != 'blind')] for t in (pairs, counts, tests)], []         # nothing affected, nothing to repair
    assert skin.verdict(*calm, says.append) >= 3 and 'nothing to repair' in '\n'.join(says)
    k = pairs[(pairs.score == 'distance') & (pairs.better == 'good') & (pairs.worse == 'blind')]
    assert len(k) == 1 and 25 < k['observed_0.005'].iloc[0] < 400
    t = tests[(tests.worse == 'blind') & (tests.better == 'good') & (tests.score == 'distance') & (tests.alpha == .05) & (tests.n == 62)].set_index('test')
    assert t.loc['t-test', 'wrong'] > t.loc['t-test', 'right'] and t.loc['borrowed shape', 'wrong'] < .025 * t.loc['borrowed shape', 'draws']
