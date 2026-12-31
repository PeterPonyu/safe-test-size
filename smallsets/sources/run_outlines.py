"""The outlines behind the figure of the skin lesions. `run_masks` keeps the scores of every network; this program trains the two networks of the example pair with the same seeds, compares their scores with those kept, and saves what they outline on some photographs.

python -m smallsets.sources.run_outlines store/outlines.npz          needs the graphics card, about 6 minutes
The photographs are chosen by the scores kept: 13 places in the order of the difference in distance, from the 1st to the 99th per cent, five neighbours at each.
"""
import sys
import time

import numpy as np
import torch

from smallsets.sources import run_masks as r

PAIR = (('MobileNetV2', 'U-Net'), ('MobileNetV2', 'DeepLabV3+'))
PLACES, NEAR = (.01, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, .99), 5


def outlines(net, seen):
    net.eval()
    mean, spread = (torch.tensor(v, device='cuda')[:, None, None] for v in (r.MEAN, r.SPREAD))
    x = (torch.from_numpy(seen).cuda().permute(0, 3, 1, 2).float() / 255 - mean) / spread
    with torch.inference_mode(), torch.autocast('cuda', torch.bfloat16):
        z = net(x)
    p = torch.nn.functional.interpolate(z.float(), (r.HIGH, r.WIDE), mode='bilinear', align_corners=False)[:, 0] > 0
    return np.packbits(p.cpu().numpy().reshape(len(seen), -1), axis=1)


photo, lesion, seen, truth = r.read()
part = r.split(photo, lesion)
fit, rest = part == 0, part > 0
every = [(e, d) for e in r.ENCODERS for d in r.DECODERS]
old = [np.load(r.OUT / f'{e} {d}.npz') for e, d in PAIR]
judge = part[rest] == 2
gap = old[0]['distance'] - old[1]['distance']
place = np.flatnonzero(judge)[np.argsort(gap[judge], kind='stable')]
pick = np.unique([place[min(max(int(q * len(place)) + k - NEAR // 2, 0), len(place) - 1)] for q in PLACES for k in range(NEAR)])
got = dict(photo=photo[rest][pick], truth=truth[rest][pick], old=np.stack([o['distance'][pick] for o in old], 1), rank=np.argsort(np.argsort(gap[judge], kind='stable'))[np.searchsorted(np.flatnonzero(judge), pick)] / judge.sum())
for (e, d), o in zip(PAIR, old):
    k, t = every.index((e, d)), time.time()
    torch.manual_seed(100 + k)
    net = r.build(e, d).cuda()
    r.train(net, seen[fit], truth[fit], 100 + k)
    over, far, area = r.measure(net, seen[rest], truth[rest])
    print(e, d, f'{time.time() - t:.0f} s; same distance on {100 * np.mean(far == o["distance"]):.1f}% of the photographs, mean {far[judge].mean():.3f} against {o["distance"][judge].mean():.3f}, '
          f'overlap loss {over[judge].mean():.4f} against {o["overlap"][judge].mean():.4f}, rank correlation of distances {np.corrcoef(np.argsort(np.argsort(far)), np.argsort(np.argsort(o["distance"])))[0, 1]:.3f}', flush=True)
    got |= {f'mask {d}': outlines(net, seen[rest][pick]), f'far {d}': far[pick]}
np.savez_compressed(sys.argv[1], **got)
print('saved', len(pick), flush=True)
