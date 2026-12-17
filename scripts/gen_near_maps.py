#!/usr/bin/env python3
"""
Build NEAR .wonderdraft_map files: near_template_<height> + land mask from
tiles_png_fixed/near + ground colours (far_colored) + sea colour (far).

Existing maps are skipped, so manual edits are safe; --force overwrites them.

Usage:
  python3 scripts/gen_near_maps.py                 # all covered tiles
  python3 scripts/gen_near_maps.py 10_14 10_9      # selected tiles
  python3 scripts/gen_near_maps.py 10_14 --force
"""
import argparse
import functools
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

from common import WD, MASKS, CLASSES, N, rc, far_mosaic, near_layer
from wonderdraft_map import load, save, parse


@functools.lru_cache(None)
def template(h):
    raw = load(WD / f'near_template_{h}.wonderdraft_map')
    return raw, parse(raw)


def build(job):
    name, out = job
    r, c = rc(name)
    land = np.array(Image.open(MASKS / f'{name}.png').convert('L'))
    h    = land.shape[0]
    mask = np.zeros((h, N, 4), np.uint8)
    mask[..., 3] = land
    raw, v = template(h)
    b = bytearray(raw)
    for key, a in {'mask': mask, 'ground': near_layer(GROUND, r, c, h),
                   'water_tint': near_layer(TINT, r, c, h)}.items():
        _, offset, size = v[key]['data']['data']
        assert a.nbytes == size, (name, key)
        b[offset:offset+size] = a.tobytes()
    save(bytes(b), out)
    assert load(out) == bytes(b), name


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Build NEAR Wonderdraft maps')
    ap.add_argument('tiles', nargs='*', metavar='R_C', help='tiles to build (default: all covered)')
    ap.add_argument('--out', default=WD / 'near', type=Path, help='output directory')
    ap.add_argument('--force', action='store_true', help='overwrite existing maps')
    args = ap.parse_args()

    classes = json.loads(CLASSES.read_text())
    jobs    = [(t, args.out / f'{t}.wonderdraft_map') for t in args.tiles or classes['map'] + classes['edge']]
    todo    = [j for j in jobs if args.force or not j[1].exists()]
    print(f'{len(todo)} maps to build, {len(jobs) - len(todo)} existing skipped')
    if todo:
        args.out.mkdir(parents=True, exist_ok=True)
        GROUND, TINT = far_mosaic('far_colored', 'ground'), far_mosaic('far', 'water_tint')
        with Pool() as p:      # forked workers share the mosaics
            for i, _ in enumerate(p.imap_unordered(build, todo, chunksize=4), 1):
                if i % 100 == 0 or i == len(todo):
                    print(f'  {i}/{len(todo)}', flush=True)
