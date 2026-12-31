"""Chooses the classifiers by rule and writes images.json.   python -m smallsets.sources.make_images RANKING.json

RANKING.json is the answer of https://huggingface.co/api/models?author=timm&pipeline_tag=image-classification&sort=downloads&direction=-1&limit=500
"""
import json
import sys
import time
from pathlib import Path

import timm
import torch
from timm.models import get_pretrained_cfg

HOW_MANY, LARGEST, WIDEST = 60, 120, 300                         # classifiers, MB of weights, pixels


def main(ranking):
    at_home = {}
    for name in timm.list_pretrained():
        c = get_pretrained_cfg(name)
        if c is not None and c.hf_hub_id and c.num_classes == 1000:
            at_home.setdefault(c.hf_hub_id.split('/')[-1], (name, c.input_size[-1]))
    out, unbuilt = [], []
    for x in json.loads(Path(ranking).read_text()):
        short = x['id'].split('/')[-1]
        if short not in at_home or short.startswith('test_') or len(out) == HOW_MANY:
            continue
        name, pixels = at_home[short]
        try:
            with torch.device('meta'):
                m = timm.create_model(name)
        except (RuntimeError, NotImplementedError):               # two RegNets cannot be built without their weights
            unbuilt.append(short)
            continue
        mb = sum(p.numel() for p in m.parameters()) * 4e-6 + sum(b.numel() * b.element_size() for b in m.buffers()) * 1e-6
        if mb <= LARGEST and pixels <= WIDEST:
            out.append(dict(name=name, repository=x['id'], revision=x['sha'], downloads=x['downloads'], mb=round(mb, 1), pixels=pixels))
    made = dict(what='the most downloaded image classifiers with 1000 classes', ranked=time.strftime('%F', time.gmtime(Path(ranking).stat().st_mtime)), not_built=unbuilt,
                photographs={'imagenet-v2': 'https://huggingface.co/datasets/vaishaal/ImageNetV2/resolve/main/imagenetv2-matched-frequency.tar.gz', 'imagenet-a': 'https://people.eecs.berkeley.edu/~hendrycks/imagenet-a.tar'}, models=out)
    Path(__file__).with_name('images.json').write_text(json.dumps(made, indent=1) + '\n')
    print(len(out), 'classifiers,', round(sum(v['mb'] for v in out) / 1000, 2), 'GB, at least', out[-1]['downloads'], 'downloads; not built:', unbuilt)


if __name__ == '__main__':
    main(sys.argv[1])
