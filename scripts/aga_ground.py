#!/usr/bin/env python3
"""
Turn RESOURCES/AGA60001MAP.png into a soft ground colour layer (forest, desert,
mountains) without labels and icons. Colours and thresholds are set here.

Usage: python3 scripts/aga_ground.py preview.png     # preview only
gen_far_maps.py uses ground_layer() directly.
"""
import sys

import numpy as np
from PIL import Image
from scipy import ndimage as nd

from common import ROOT

Image.MAX_IMAGE_PIXELS = None

PALETTE = {
    'green': (22, 111, 61),     # forest
    'tan':   (206, 172, 98),    # desert, steppe
    'brown': (159, 124, 86),    # mountains
    'grey':  (125, 108, 91),    # dark mountains
}


def classify(r, g, b):
    """Masks for smoothed AGA colours; whatever is left stays bare parchment."""
    lum   = (r + g + b) / 3
    green = (g - r >= 4) & (g - b >= 20)
    tan   = (r - b >= 62) & (r - g >= 8) & ~green
    brown = (r - g >= 6) & (r - b < 62) & (lum < 145) & ~green
    grey  = (lum < 115) & ~green & ~brown & ~tan
    return {'green': green, 'tan': tan, 'brown': brown, 'grey': grey}


def ground_layer():
    """Returns (RGBA ground colours, land mask), both at 1/4 of the AGA size."""
    aga  = Image.open(ROOT / 'RESOURCES/AGA60001MAP.png')
    full = np.array(aga.convert('RGBA'))
    land = ((full[..., 3] > 128) & ~(full[..., :3] > 245).all(-1))[::4, ::4]
    land = nd.binary_opening(land, iterations=2)
    h, w = land.shape

    small = np.array(aga.convert('RGB').resize((w, h), Image.BOX)).astype(float)
    # The median removes labels and icons, the blur evens out the paper
    smooth = [nd.gaussian_filter(nd.median_filter(small[..., i], size=9).astype(np.uint8).astype(np.float32), 3)
              for i in range(3)]

    rgb, weight = np.zeros((h, w, 3), np.float32), np.zeros((h, w), np.float32)
    for name, m in classify(*smooth).items():
        m = nd.binary_opening(m & land, iterations=2)
        p = nd.gaussian_filter(m.astype(np.float32), 4)      # soft brush edge
        rgb    += p[..., None] * np.array(PALETTE[name], np.float32)
        weight += p
    rgb  /= np.maximum(weight, 1e-6)[..., None]
    alpha = np.clip(weight * 1.15, 0, 1) * 0.9
    return np.dstack([rgb, alpha * 255]).clip(0, 255).astype(np.uint8), land


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    ground, land = ground_layer()
    base = np.where(land[..., None], (255, 236, 199, 255), (82, 147, 178, 255)).astype(np.uint8)
    out  = Image.fromarray(base)
    out.alpha_composite(Image.fromarray(ground))
    out.convert('RGB').save(sys.argv[1])
