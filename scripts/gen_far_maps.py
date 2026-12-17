#!/usr/bin/env python3
"""
Copy tiles_wonderdraft/far maps to far_colored with the ground painted in AGA
colours. Sea, symbols and the rest of each map are kept; the original ground
painting is replaced.

Existing maps are skipped, so manual edits are safe; --force overwrites them.

Usage:
  python3 scripts/gen_far_maps.py                  # all 32 tiles
  python3 scripts/gen_far_maps.py 1_3 --force      # selected tiles
"""
import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import ndimage as nd

from aga_ground import ground_layer
from common import WD, FAR_COLS, FAR_ROWS, rc
from wonderdraft_map import load, save, parse

# Position of the AGA map on the world, both at 1/4 size:
# world = aga * scale + offset. Fitted by overlapping AGA land with Terra.png.
SCALE_X, SCALE_Y   = 0.6064640933572711, 0.6044872280037842
OFFSET_X, OFFSET_Y = 178.01391382405745, 160.8945127719962
TILE = 1024 / 4     # FAR tile size in 1/4-size world pixels


def paint(job):
    name, out = job
    r, c = rc(name)
    b = bytearray(load(WD / 'far' / f'{name}.wonderdraft_map'))
    d = parse(bytes(b))['ground']['data']
    w, h = d['width'], d['height']
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    ax = ((c + (x + .5) / w) * TILE - OFFSET_X) / SCALE_X - .5
    ay = ((r + (y + .5) / h) * TILE - OFFSET_Y) / SCALE_Y - .5
    q  = np.dstack([nd.map_coordinates(GROUND[..., i], [ay, ax], order=1, mode='constant') for i in range(4)])
    rgb = q[..., :3] / np.maximum(q[..., 3:] / 255, 1e-3)
    a   = np.dstack([rgb, q[..., 3]]).clip(0, 255).astype(np.uint8)
    _, offset, size = d['data']
    assert a.nbytes == size, name
    b[offset:offset+size] = a.tobytes()
    save(bytes(b), out)
    assert load(out) == bytes(b), name


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Paint FAR Wonderdraft maps with AGA colours')
    ap.add_argument('tiles', nargs='*', metavar='R_C', help='tiles to paint (default: all)')
    ap.add_argument('--out', default=WD / 'far_colored', type=Path, help='output directory')
    ap.add_argument('--force', action='store_true', help='overwrite existing maps')
    args = ap.parse_args()

    names = args.tiles or [f'{r}_{c}' for r in range(FAR_ROWS) for c in range(FAR_COLS)]
    jobs  = [(t, args.out / f'{t}.wonderdraft_map') for t in names]
    todo  = [j for j in jobs if args.force or not j[1].exists()]
    print(f'{len(todo)} maps to paint, {len(jobs) - len(todo)} existing skipped')
    if todo:
        args.out.mkdir(parents=True, exist_ok=True)
        g = ground_layer()[0].astype(np.float32)
        GROUND = np.dstack([g[..., :3] * g[..., 3:] / 255, g[..., 3]])    # premultiplied
        with Pool() as p:
            p.map(paint, todo, chunksize=1)
        print('done →', args.out)
