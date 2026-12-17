#!/usr/bin/env python3
"""
Render NEAR tiles without Wonderdraft (an approximation of its look).
Follow with compress_tiles.py:

  python3 scripts/render_near.py --out /tmp/near_png
  python3 compress_tiles.py /tmp/near_png --out tiles/near --webp-quality 80
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as nd

from common import MASKS, CLASSES, N, COLS, rc, far_mosaic, near_layer

CREAM   = np.array([255, 236, 199.])   # bare land
OUTLINE = np.array([91, 69, 22.])      # landmass_outline_color
HALO    = np.array([222, 205, 160.])   # coastline_color
PAPER   = 222.5                        # brightness of the water texture
PAD     = 20                           # px of neighbouring tiles, for coastlines

WHITE = set(json.loads(CLASSES.read_text())['white'])
rng   = np.random.default_rng(7)


def noise(sigma):
    k = np.fft.fftfreq(N)[:, None]**2 + np.fft.fftfreq(N)[None]**2
    n = np.fft.ifft2(np.fft.fft2(rng.standard_normal((N, N))) * np.exp(-k*(sigma*np.pi)**2*2)).real
    return n / n.std()


GRAIN = (.6*noise(40) + .3*noise(8) + .1*noise(1.5))[..., None]   # periodic, so tiles join


def land_mask(r, c):
    def one(r, c):
        f = MASKS / f'{r}_{c % COLS}.png'
        if f.stem in WHITE or not f.exists():
            return np.zeros((N, N), np.float32)
        return np.array(Image.open(f).convert('L').resize((N, N), Image.LANCZOS), np.float32) / 255
    m = np.block([[one(r+i, c+j) for j in (-1, 0, 1)] for i in (-1, 0, 1)])
    return m[N-PAD:2*N+PAD, N-PAD:2*N+PAD]


def over(base, layer):
    a = layer[..., 3:] / 255
    return base * (1-a) + layer[..., :3] * a


def render(job):
    name, out = job
    r, c = rc(name)
    m = land_mask(r, c)
    L = m > .5
    if L.any() and not L.all():
        d = np.where(L, nd.distance_transform_edt(L), nd.distance_transform_edt(~L))
    else:
        d = np.full(m.shape, 99.)
    d, m, L = (a[PAD:-PAD, PAD:-PAD, None] for a in (d, nd.gaussian_filter(m, .7), L))

    sea  = over(255, near_layer(TINT, r, c, N).astype(float)) * PAPER/255 * (1 + .02*GRAIN)
    land = over(CREAM, near_layer(GROUND, r, c, N).astype(float)) * (1 + .035*GRAIN)
    halo = np.where(L, 0, np.clip(1 - d/14, 0, 1) * .35)
    im   = (sea*(1-halo) + HALO*halo) * (1-m) + land*m
    line = np.clip(1 - np.abs(d-.5)/2.2, 0, 1) * .85
    im   = im*(1-line) + OUTLINE*line
    Image.fromarray(im.clip(0, 255).astype(np.uint8)).save(out / f'{name}.png', compress_level=1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Render NEAR tiles to PNG')
    ap.add_argument('tiles', nargs='*', metavar='R_C', help='tiles to render (default: all)')
    ap.add_argument('--out', required=True, type=Path, help='output directory for PNG files')
    args = ap.parse_args()

    names = args.tiles or sorted((f.stem for f in MASKS.glob('*_*.png')), key=rc)
    args.out.mkdir(parents=True, exist_ok=True)
    GROUND, TINT = far_mosaic('far_colored', 'ground'), far_mosaic('far', 'water_tint')
    with Pool() as p:
        for i, _ in enumerate(p.imap_unordered(render, [(n, args.out) for n in names], chunksize=4), 1):
            if i % 100 == 0 or i == len(names):
                print(f'  {i}/{len(names)}', flush=True)
