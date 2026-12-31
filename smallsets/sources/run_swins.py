"""The two Swin Transformers of the image study. Runs `run_images.py` for these two classifiers only.

Their published weight files also hold tables that the library works out itself (which patches lie next to each other). `run_images.py` loads strictly and stops at
them. Here the tables are left out, as the library's own loader does, after checking that they equal the library's. Nothing else differs.

python -m smallsets.sources.run_swins check | run
"""
import sys

import safetensors.torch as store
import torch

from smallsets import images
from smallsets.sources import run_images

TABLES = ('relative_position_index', 'attn_mask')
everything = store.load_file


def without_tables(path):
    return {k: v for k, v in everything(path).items() if k.split('.')[-1] not in TABLES}


def check():
    import timm
    for m in images.listed():
        net, path = timm.create_model(m['name']), run_images.WEIGHTS / f'{m["name"]}.safetensors'
        own, n = dict(net.named_buffers()), 0
        for k, v in everything(path).items():
            if k.split('.')[-1] in TABLES:
                assert torch.equal(v.to(own[k].dtype), own[k]), f'{m["name"]}: {k} differs from the library'
                n += 1
        net.load_state_dict(without_tables(path))                              # strict: anything else that does not fit stops the program
        print(m['name'], n, 'tables, all equal to the library\'s; every weight fits', flush=True)


if __name__ == '__main__':
    two = [m for m in images.listed() if m['name'].startswith('swin_tiny_')]
    assert len(two) == 2
    images.listed, store.load_file = (lambda: two), without_tables
    check()
    if sys.argv[1] == 'run':
        run_images.run()
