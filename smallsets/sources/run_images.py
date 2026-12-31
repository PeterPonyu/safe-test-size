"""Fetches weights and photographs and writes every classifier's outputs, one file per classifier and set.

python -m smallsets.sources.run_images fetch          5.4 GB, in pieces side by side; finished files are skipped
python -m smallsets.sources.run_images run            needs the graphics card; finished classifiers are skipped, so it can run while weights still arrive
"""
import json
import subprocess
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from smallsets import images

PIECE, AT_ONCE, BATCH = 1 << 20, 40, 64
WEIGHTS, PHOTOS = images.HOME / 'weights', images.HOME / 'photographs'


def size(url):
    for _ in range(12):
        head = subprocess.run(['curl', '-sL', '--connect-timeout', '60', '-m', '120', '-r', '0-0', '-D', '-', '-o', '/dev/null', url], capture_output=True, text=True).stdout.lower()
        found = [v.split('/')[-1].strip() for v in head.splitlines() if v.startswith('content-range:')]
        if found and found[-1].isdigit():
            return int(found[-1])
    raise OSError(f'no answer for {url}')


def piece(url, home, a, b):
    out = home / f'{a:012d}'
    tmp = out.with_suffix('.part')
    for _ in range(60):
        if out.exists():
            return
        have = tmp.stat().st_size if tmp.exists() else 0
        if have < b - a:
            with open(tmp, 'ab') as f:
                subprocess.run(['curl', '-sLf', '--connect-timeout', '60', '-m', '300', '-r', f'{a + have}-{b - 1}', url], stdout=f)
                have = f.tell()
        if have == b - a:
            tmp.rename(out)
        elif have > b - a:
            tmp.unlink()
    raise OSError(f'{out} could not be fetched')


def fetch():
    s = json.loads(images.SOURCE.read_text())
    want = [(PHOTOS / u.split('/')[-1], u) for u in s['photographs'].values()] + [(WEIGHTS / f'{m["name"]}.safetensors', f'https://huggingface.co/{m["repository"]}/resolve/{m["revision"]}/model.safetensors') for m in s['models']]
    with ThreadPoolExecutor(AT_ONCE) as pool:
        for path, url in want:                                                 # one file after the other, its pieces side by side
            if path.exists():
                continue
            n, home = size(url), path.with_name(path.name + '.pieces')
            home.mkdir(parents=True, exist_ok=True)
            list(pool.map(lambda a: piece(url, home, a, min(a + PIECE, n)), range(0, n, PIECE)))
            tmp = path.with_suffix('.whole')
            with open(tmp, 'wb') as f:
                for q in sorted(home.iterdir()):
                    f.write(q.read_bytes())
            assert tmp.stat().st_size == n
            tmp.rename(path)
            for q in home.iterdir():
                q.unlink()
            home.rmdir()
            print(time.strftime('%T', time.gmtime()), path.name, round(n / 1e6, 1), 'MB', flush=True)


def photographs(which):
    """-> [(path, class number)] in a fixed order"""
    if which == 'imagenet-v2':
        home, archive = PHOTOS / 'imagenetv2-matched-frequency-format-val', PHOTOS / 'imagenetv2-matched-frequency.tar.gz'
        number = int
    else:
        from pathlib import Path

        import timm.data
        home, archive = PHOTOS / 'imagenet-a', PHOTOS / 'imagenet-a.tar'
        words = (Path(timm.data.__file__).parent / '_info/imagenet_synsets.txt').read_text().split()
        number = words.index
    if not home.exists():
        with tarfile.open(archive) as t:
            t.extractall(PHOTOS, filter='data')                               # refuses paths that leave the folder
    return [(p, number(d.name)) for d in sorted(q for q in home.iterdir() if q.is_dir()) for p in sorted(d.iterdir()) if p.suffix.lower() in ('.jpeg', '.jpg', '.png')]


def run():
    import timm
    import torch
    from PIL import Image
    from safetensors.torch import load_file
    for which in images.SETS.values():
        if not any((PHOTOS / n).exists() for n in (('imagenetv2-matched-frequency.tar.gz',) if which == 'imagenet-v2' else ('imagenet-a.tar',))):
            print(which, 'is not here yet')
            continue
        files = photographs(which)
        classes = np.unique([c for _, c in files])
        gold = np.searchsorted(classes, [c for _, c in files]).astype(np.int16)
        out = images.HOME / 'outputs' / which
        out.mkdir(parents=True, exist_ok=True)
        for m in images.listed():
            path, w = out / f'{m["name"]}.npz', WEIGHTS / f'{m["name"]}.safetensors'
            if path.exists() or not w.exists():
                continue
            t0 = time.time()
            net = timm.create_model(m['name'])
            net.load_state_dict(load_file(w))
            net = net.eval().cuda()
            look = timm.data.create_transform(**timm.data.resolve_model_data_config(net), is_training=False)

            def one(k):
                with Image.open(files[k][0]) as im:
                    return look(im.convert('RGB'))
            z = []
            with ThreadPoolExecutor(8) as pool, torch.inference_mode(), torch.autocast('cuda', torch.float16):
                for a in range(0, len(files), BATCH):
                    z.append(net(torch.stack(list(pool.map(one, range(a, min(a + BATCH, len(files)))))).cuda()).float().cpu().numpy()[:, classes])
            z = np.concatenate(z)
            tmp = path.with_suffix('.tmp.npz')
            np.savez_compressed(tmp, z=z.astype(np.float32), gold=gold, classes=classes)
            tmp.rename(path)
            print(which, m['name'], f'{100 * (z.argmax(1) == gold).mean():.1f} % right,', round(time.time() - t0), 's', flush=True)


if __name__ == '__main__':
    {'fetch': fetch, 'run': run}[sys.argv[1]]()
