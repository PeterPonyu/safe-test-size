"""Trains 24 networks to outline skin lesions and measures each on every photograph that did not train.

./run fetch masks --go                            2.8 GB
python -m smallsets.sources.run_masks run         needs the graphics card, about 3 minutes per network; finished networks are skipped
python -m smallsets.sources.run_masks run 6 12    only these of the 24, counted from 0, so that several cards can share the work
"""
import csv
import io
import math
import os
import re
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from smallsets import fetch, images

HOME = fetch.DATA / 'ham10000'
OUT = HOME / 'outputs'
WEIGHTS = images.HOME / 'weights'
ENCODERS = {'ResNet-34': 'resnet34.tv_in1k', 'ResNet-50': 'resnet50.tv_in1k', 'EfficientNet-B0': 'efficientnet_b0.ra_in1k', 'EfficientNet-B3': 'efficientnet_b3.ra2_in1k',
            'MobileNetV2': 'mobilenetv2_100.ra_in1k', 'ConvNeXt-T': 'convnext_tiny.fb_in1k'}
DECODERS = {'U-Net': 'Unet', 'FPN': 'FPN', 'DeepLabV3+': 'DeepLabV3Plus', 'SegFormer': 'Segformer'}
WIDE, HIGH, W, H = 600, 450, 256, 192                                             # photographs, and what the networks see
TRAIN, CALIBRATE = 1500, 500
ROUNDS, BATCH, STEP, DECAY = 40, 32, 3e-4, 1e-4
MEAN, SPREAD = (.485, .456, .406), (.229, .224, .225)


def split(photo, lesion, train=TRAIN, calibrate=CALIBRATE, seed=7):
    """Whole lesions in random order: the first ones train until there are enough photographs, the next calibrate. -> 0 train, 1 calibrate, 2 the rest"""
    names, which = np.unique(lesion, return_inverse=True)
    order = np.random.default_rng(seed).permutation(len(names))
    before = np.empty(len(names), int)
    many = np.bincount(which)[order]
    before[order] = np.cumsum(many) - many                                         # photographs in the lesions drawn earlier
    return np.where(before[which] < train, 0, np.where(before[which] < train + calibrate, 1, 2)).astype(np.int8)


def read():
    """-> names, lesions, photographs at 256 x 192 (uint8), outlines at 600 x 450 (packed bits). Kept in one file, because decoding takes a while."""
    from PIL import Image
    keep = HOME / 'read.npz'
    if keep.exists():
        a = np.load(keep)
        return a['photo'], a['lesion'], a['seen'], a['truth']
    lesion = {r['image']: r['lesion_id'] for r in csv.DictReader(io.StringIO((HOME / 'lesions.csv').read_text()))}
    with zipfile.ZipFile(HOME / 'photographs.zip') as a, zipfile.ZipFile(HOME / 'outlines.zip') as b:
        p, q = ({m[1]: n for n in z.namelist() if '__MACOSX' not in n and (m := re.search(end, n))} for z, end in ((a, r'(ISIC_\d+)\.jpg$'), (b, r'(ISIC_\d+)_segmentation\.png$')))
        photo = sorted(p.keys() & q.keys() & lesion.keys())
        print(len(p), 'photographs,', len(q), 'outlines,', len(photo), 'with both', flush=True)
        seen, truth = np.empty((len(photo), H, W, 3), np.uint8), np.empty((len(photo), HIGH * WIDE // 8), np.uint8)
        for k, i in enumerate(photo):
            with Image.open(io.BytesIO(a.read(p[i]))) as im:
                assert im.size == (WIDE, HIGH), (i, im.size)
                seen[k] = np.asarray(im.convert('RGB').resize((W, H), Image.Resampling.BILINEAR))
            with Image.open(io.BytesIO(b.read(q[i]))) as im:
                assert im.size == (WIDE, HIGH), (i, im.size)
                truth[k] = np.packbits(np.asarray(im.convert('L')) > 127)
    there = np.array([t.any() for t in truth])                                     # an empty outline has no distance
    print(int((~there).sum()), 'photographs without any outlined pixel left out', flush=True)
    photo = np.array(photo)[there]
    a = dict(photo=photo, lesion=np.array([lesion[i] for i in photo]), seen=seen[there], truth=truth[there])
    tmp = keep.with_suffix('.tmp.npz')
    np.savez(tmp, **a)
    tmp.rename(keep)
    return tuple(a.values())


def build(encoder, decoder, weights=WEIGHTS):
    import segmentation_models_pytorch as smp
    from safetensors.torch import load_file
    net = getattr(smp, DECODERS[decoder])(encoder_name='tu-' + ENCODERS[encoder].split('.')[0], encoder_weights=None, classes=1)
    if weights:
        w = {re.sub(r'^(stem|stages)\.', r'\1_', k): v for k, v in load_file(weights / f'{ENCODERS[encoder]}.safetensors').items()}         # ConvNeXt's parts are renamed there
        r = net.encoder.model.load_state_dict(w, strict=False)
        assert not r.missing_keys and {k.split('.')[0] for k in r.unexpected_keys} <= {'fc', 'classifier', 'conv_head', 'bn2', 'head'}, r
    return net


def bend(x, y, rng):
    """The same random turn, flip and zoom for photographs and outlines; brightness and contrast for the photographs."""
    import torch
    import torch.nn.functional as F
    n, (h, w) = len(x), x.shape[-2:]
    a, z = 2 * math.pi * torch.rand(n, generator=rng, device=x.device), torch.exp((2 * torch.rand(n, generator=rng, device=x.device) - 1) * math.log(1.25))
    f = 1 - 2 * torch.randint(0, 2, (n,), generator=rng, device=x.device)
    c, s = torch.cos(a) / z, torch.sin(a) / z
    t = torch.stack([torch.stack([c * f, -s * h / w, 0 * c], 1), torch.stack([s * f * w / h, c, 0 * c], 1)], 1)                          # turned in pixels, not in halves of the picture
    g = F.affine_grid(t, x.shape, align_corners=False)
    x, y = F.grid_sample(x, g, padding_mode='reflection', align_corners=False), F.grid_sample(y, g, mode='nearest', padding_mode='reflection', align_corners=False)
    up, by = (torch.rand(2, n, 1, 1, 1, generator=rng, device=x.device) * .4 - .2)
    m = x.mean((1, 2, 3), keepdim=True)
    return ((x - m) * (1 + by) + m) * (1 + up), y


def distance(p, t):
    """95 % quantile of the distances from the outline of one mask to that of the other, the larger of both directions. Pixels at the edge belong to the outline."""
    import torch
    import torch.nn.functional as F

    def rim(m):
        q = F.pad(m, (1, 1, 1, 1))
        return (m & ~(q[:-2, 1:-1] & q[2:, 1:-1] & q[1:-1, :-2] & q[1:-1, 2:])).nonzero().float()
    a, b = rim(p), rim(t)
    if not len(a):
        return math.hypot(*t.shape)
    d = torch.cdist(a, b, compute_mode='donot_use_mm_for_euclid_dist')
    return max(float(torch.quantile(d.amin(k), .95)) for k in (0, 1))


def measure(net, seen, truth, device='cuda'):
    """-> 1 - Dice, distance and outlined area of every photograph, at full size"""
    import torch
    import torch.nn.functional as F
    net.eval()
    out = []
    mean, spread = (torch.tensor(v, device=device)[:, None, None] for v in (MEAN, SPREAD))
    for a in range(0, len(seen), 64):
        x = (torch.from_numpy(seen[a:a + 64]).to(device).permute(0, 3, 1, 2).float() / 255 - mean) / spread
        with torch.inference_mode(), torch.autocast(device, torch.bfloat16, enabled=device == 'cuda'):
            z = net(x)
        p = F.interpolate(z.float(), (HIGH, WIDE), mode='bilinear', align_corners=False)[:, 0] > 0
        t = torch.from_numpy(np.unpackbits(truth[a:a + 64], axis=1).reshape(-1, HIGH, WIDE)).to(device).bool()
        area = p.sum((1, 2))
        over = 1 - 2 * (p & t).sum((1, 2)) / (area + t.sum((1, 2)))
        out += zip(over.tolist(), (distance(u, v) for u, v in zip(p, t)), area.tolist())
    return np.array(out).T


def train(net, seen, truth, seed, rounds=ROUNDS, device='cuda'):
    import torch
    import torch.nn.functional as F
    torch.manual_seed(seed)
    rng, order = torch.Generator(device).manual_seed(seed), np.random.default_rng(seed)
    X = torch.from_numpy(seen).to(device)
    Y = torch.from_numpy(np.unpackbits(truth, axis=1).reshape(-1, 1, HIGH, WIDE)).to(device).float()
    Y = F.interpolate(Y, (H, W), mode='area') > .5
    mean, spread = (torch.tensor(v, device=device)[:, None, None] for v in (MEAN, SPREAD))
    steps = rounds * (len(X) // BATCH)
    opt = torch.optim.AdamW(net.parameters(), STEP, weight_decay=DECAY)
    plan = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min(1, (k + 1) / 50) * .5 * (1 + math.cos(math.pi * k / steps)))
    net.train()
    for _ in range(rounds):
        o = order.permutation(len(X))
        for a in range(0, len(X) - BATCH + 1, BATCH):
            i = torch.from_numpy(o[a:a + BATCH]).to(device)
            x, y = bend(X[i].permute(0, 3, 1, 2).float() / 255, Y[i].float(), rng)
            with torch.autocast(device, torch.bfloat16, enabled=device == 'cuda'):
                z = net((x - mean) / spread)
            z = z.float()
            p = torch.sigmoid(z)
            loss = F.binary_cross_entropy_with_logits(z, y) + 1 - ((2 * (p * y).sum((1, 2, 3)) + 1) / ((p + y).sum((1, 2, 3)) + 1)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            plan.step()
    return float(loss.detach())


def run(*only):
    import torch
    photo, lesion, seen, truth = read()
    part = split(photo, lesion)
    OUT.mkdir(parents=True, exist_ok=True)
    if not (OUT / 'split.npz').exists():
        tmp = OUT / f'split.{os.getpid()}.tmp.npz'
        np.savez(tmp, photo=photo, lesion=lesion, part=part)
        tmp.rename(OUT / 'split.npz')
    print({k: int((part == v).sum()) for k, v in (('train', 0), ('calibrate', 1), ('the rest', 2))}, flush=True)
    fit, rest = part == 0, part > 0
    for k, (e, d) in enumerate((e, d) for e in ENCODERS for d in DECODERS):
        path = OUT / f'{e} {d}.npz'
        if path.exists() or (only and k not in only):
            continue
        t0 = time.time()
        torch.manual_seed(100 + k)
        net = build(e, d).cuda()
        last = train(net, seen[fit], truth[fit], 100 + k)
        over, far, area = measure(net, seen[rest], truth[rest])
        tmp = path.with_suffix('.tmp.npz')
        np.savez(tmp, photo=photo[rest], overlap=over, distance=far, area=area)
        tmp.rename(path)
        print(time.strftime('%T', time.gmtime()), path.stem, f'finished in {time.time() - t0:.0f} s', 'training loss is not a number' if not math.isfinite(last) else '', flush=True)


if __name__ == '__main__':
    {'run': run}[sys.argv[1]](*map(int, sys.argv[2:]))
