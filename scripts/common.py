"""Paths, grid and colour layers shared by the tile scripts."""
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import ndimage as nd

from wonderdraft_map import load, parse, img

ROOT    = Path(__file__).resolve().parent.parent
WD      = ROOT / 'tiles_wonderdraft'
MASKS   = ROOT / 'tiles_png_fixed' / 'near'
CLASSES = Path(__file__).resolve().parent / 'near_classes.json'

GRID       = json.loads((ROOT / 'grid.json').read_text())
N          = GRID['tile_out']
COLS, ROWS = GRID['views']['near']['cols'], GRID['views']['near']['rows']
FAR_COLS, FAR_ROWS = GRID['views']['far']['cols'], GRID['views']['far']['rows']


def rc(name):
    return tuple(map(int, name.split('_')))


def _far_layer(job):
    folder, key, r, c = job
    b = load(WD / folder / f'{r}_{c}.wonderdraft_map')
    a = img(b, parse(b), key).astype(np.float32)
    a = np.dstack([a[..., :3] * a[..., 3:] / 255, a[..., 3]])   # premultiplied
    k = a.shape[0] // N                                         # some maps are 2048 px
    return r, c, a.reshape(N, k, N, k, 4).mean((1, 3))


def far_mosaic(folder, key):
    """One image layer of all FAR maps joined into a whole-world image."""
    out  = np.zeros((FAR_ROWS * N, FAR_COLS * N, 4), np.float32)
    jobs = [(folder, key, r, c) for r in range(FAR_ROWS) for c in range(FAR_COLS)]
    with Pool() as p:
        for r, c, a in p.imap_unordered(_far_layer, jobs):
            out[r*N:(r+1)*N, c*N:(c+1)*N] = a
    return out


def near_layer(mosaic, r, c, h):
    """Cut NEAR tile r_c out of a FAR mosaic as an N × h RGBA image."""
    x = (c + (np.arange(N) + .5) / N) * (mosaic.shape[1] / COLS) - .5
    y = (r + (np.arange(h) + .5) / h) * (mosaic.shape[0] / ROWS) - .5
    yy, xx = np.meshgrid(y, x, indexing='ij')
    q = np.dstack([nd.map_coordinates(mosaic[..., i], [yy, xx], order=1, mode='nearest')
                   for i in range(4)])
    rgb = q[..., :3] / np.maximum(q[..., 3:] / 255, 1e-3)
    return np.dstack([rgb, q[..., 3]]).round().clip(0, 255).astype(np.uint8)
