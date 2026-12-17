#!/usr/bin/env python3
"""
Recolour land in FAR tiles exported from Wonderdraft, using the ground layer of
far_colored (an approximation of a real Wonderdraft export). Sea, coastlines,
rivers and ships come from the exported tiles.

--renders must hold the ORIGINAL exports, not tiles already recoloured by this
script. They are in the first commit:

  mkdir -p /tmp/orig && git archive cdd3632 tiles/far | tar -x -C /tmp/orig
  python3 scripts/render_far.py --renders /tmp/orig/tiles/far --out /tmp/far_webp
"""
import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as nd

from common import WD, N, FAR_COLS, FAR_ROWS
from wonderdraft_map import load, parse, img

PLAIN = '1_3'     # tile with unpainted land, gives the colour of bare parchment


def layers(name):
    b = load(WD / 'far_colored' / f'{name}.wonderdraft_map')
    v = parse(b)
    return [np.array(Image.fromarray(img(b, v, k)).resize((N, N), Image.BILINEAR)).astype(np.float32)
            for k in ('mask', 'ground')]


def picture(folder, name):
    return np.array(Image.open(folder / f'{name}.webp').convert('RGB')).astype(np.float32)


def render(job):
    name, renders, out, cream = job
    mask, ground = layers(name)
    im  = picture(renders, name)
    lum = im.mean(-1)
    # Paper grain = brightness relative to its surroundings
    grain = np.clip(lum / np.maximum(nd.gaussian_filter(lum, 12, mode='nearest'), 1), .5, 1.3)[..., None]
    a     = ground[..., 3:] / 255
    land  = np.clip((cream * (1-a) + ground[..., :3] * a) * grain, 0, 255)
    # Leave the coastline itself as exported
    w = nd.binary_erosion(mask[..., 3] / 255 > .5, iterations=2, border_value=1).astype(np.float32)
    w = nd.gaussian_filter(w, 1, mode='nearest')[..., None]
    Image.fromarray((im * (1-w) + land * w).astype(np.uint8)).save(out / f'{name}.webp', quality=80, method=6)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Recolour exported FAR tiles')
    ap.add_argument('tiles', nargs='*', metavar='R_C', help='tiles to render (default: all)')
    ap.add_argument('--renders', required=True, type=Path, help='directory with original Wonderdraft exports')
    ap.add_argument('--out', required=True, type=Path, help='output directory for WebP files')
    args = ap.parse_args()
    if args.out.resolve() == args.renders.resolve():
        ap.error('--out must differ from --renders')

    mask, _ = layers(PLAIN)
    inland  = nd.binary_erosion(mask[..., 3] > 128, iterations=6)
    cream   = np.median(picture(args.renders, PLAIN)[inland], 0)
    names   = args.tiles or [f'{r}_{c}' for r in range(FAR_ROWS) for c in range(FAR_COLS)]
    args.out.mkdir(parents=True, exist_ok=True)
    with Pool() as p:
        p.map(render, [(n, args.renders, args.out, cream) for n in names], chunksize=1)
    print(len(names), 'tiles →', args.out)
