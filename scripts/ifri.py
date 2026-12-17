#!/usr/bin/env python3
"""
Details of Ifri and Numa from RESOURCES/ifri.png, bent to the shape that they
have on the world map. Used by make_aga_canvas.py.

The picture is small, so the coast of Ifri stays as it is on AGA, which is
finer. Taken from here: ground colours, islands and lakes that AGA lacks, and
all of Numa, whose coast on AGA is cut up by town names.

Usage: python3 scripts/ifri.py preview.png
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as nd
from scipy.interpolate import RBFInterpolator

from common import ROOT
from theah import SEA, fill_in

# places matched on both maps: AGA x, y, ifri.png x, y
POINTS = np.array(json.loads((Path(__file__).parent / 'ifri_points.json').read_text()))

WINDOW = (3130, 1290, 5420, 2860)        # part of AGA that is replaced: x0, y0, x1, y1
NORTH  = (4416, 1376)                    # east of this x only below this y: above lies Sarmion
NUMA   = (4040, 1290, 4392, 1545)
FINE   = 2                               # results have this many px per AGA px
UP     = 3                               # the picture is worked on enlarged this much

FILL = {'light': (178, 214, 153), 'dense': (116, 180, 82), 'tan': (210, 186, 157),
        'desert': (249, 242, 214), 'deep': (231, 219, 203), 'snow': (245, 242, 236)}
PAINT = {'light': ((132, 168, 98), .75), 'dense': ((22, 111, 61), .9), 'tan': ((214, 182, 136), .8),
         'desert': ((224, 190, 120), .75), 'deep': ((206, 172, 98), .9), 'snow': ((247, 246, 242), .95)}
HILLS     = ((159, 124, 86), .75)
MOUNTAINS = ((125, 108, 91), .7)

BOXES = [(1500, 425, 1632, 1056), (1318, 1000, 1505, 1045), (0, 995, 275, 1045), (10, 15, 100, 105)]


def components(mask, least):
    label, _ = nd.label(mask)
    size = np.bincount(label.ravel())
    size[0] = 0
    return size[label] >= least


def extract():
    """(share of land 0…1, premultiplied RGBA ground), both enlarged UP times."""
    rgb = np.asarray(Image.open(ROOT / 'RESOURCES/ifri.png').convert('RGB')).astype(np.int16)
    sea = [c for c in SEA if c[0] < 240]                 # without the colours of ice
    best, kind = np.full(rgb.shape[:2], 999, np.int16), np.zeros(rgb.shape[:2], np.int8)
    for i, c in enumerate(sea + list(FILL.values())):
        d = np.abs(rgb - np.array(c, np.int16)).max(-1)
        kind[d < best] = i
        best = np.minimum(best, d)
    known = best <= 11
    for x0, y0, x1, y1 in BOXES:
        kind[y0:y1, x0:x1], known[y0:y1, x0:x1] = 0, True
    water = known & (kind < len(sea))
    parts = [known & (kind == len(sea) + i) for i in range(len(FILL))]
    # single light spots are town signs and edges of lettering, not snow
    parts[-1] &= nd.gaussian_filter(parts[-1].astype(np.float32), 5) > .16
    parts[-1] = components(nd.binary_dilation(parts[-1], iterations=2), 150) & parts[-1]
    solid = np.any(parts, 0)
    parts[4] = components(nd.binary_opening(parts[4], np.ones((2, 2))), 60)  # not the rim of snow

    def grow(shares, total, sigmas, source):
        for sigma in sigmas:
            more, t = fill_in(source, sigma)
            shares = [np.where(total < .05, m, s) for m, s in zip(more, shares)]
            total  = np.where(total < .05, t, total)
        return shares

    r, g, b = (rgb[..., i].astype(int) for i in range(3))
    line = (b - r > 30) & (b - r > 2.2 * (g - r)) & (r > 70) & ~known      # coast outline
    share, total = fill_in((solid + .45 * line, water), .7)
    land = grow(share, total, (2, 5, 12), (solid, water))[0]

    # ground: the strongest colour wins, with edges softened afterwards
    share, total = fill_in(parts, 1.3)
    share = grow(share, total, (3, 8, 25), parts)
    big   = np.stack([nd.zoom(s, UP, order=1, grid_mode=True, mode='nearest') for s in share])
    big   = np.stack([nd.gaussian_filter(s, 2) for s in big])
    first = big.argmax(0)
    ground = np.zeros((*first.shape, 4), np.float32)
    for i, name in enumerate(FILL):
        c, a = PAINT[name]
        ground += nd.gaussian_filter((first == i).astype(np.float32), 1.8)[..., None] * a \
            * np.array([*c, 255], np.float32)

    # hill and mountain symbols become soft patches of colour; they stand on tan or snow
    rough = (share[2] + share[5]) > .6
    red   = nd.binary_dilation(r - g > 70, iterations=2)
    brown = (r - b > 45) & (r - g > 18) & (r - g < 70) & (r < 190) & rough & ~red
    dark  = (r + g + b < 330) & (abs(r - b) < 60) & rough & ~red
    for mask, (c, a), low, high in ((brown, HILLS, .05, .2), (dark, MOUNTAINS, .12, .34)):
        k = nd.gaussian_filter(mask.astype(np.float32), 3.2)
        k = nd.zoom(((k - low) / (high - low)).clip(0, 1), UP, order=1, grid_mode=True, mode='nearest')
        k = nd.gaussian_filter(k, 4)[..., None] * a
        ground = ground * (1 - k) + k * np.array([*c, 255], np.float32)
    # between mountain strokes snow looks like water
    white = nd.gaussian_filter(parts[-1].astype(np.float32), 4)
    land  = np.maximum(land, (white > .16) & ~nd.binary_opening(water, np.ones((5, 5))))
    return nd.zoom(land.astype(np.float32), UP, order=3, grid_mode=True, mode='nearest'), ground


def signed(mask):
    d = np.where(mask, nd.distance_transform_edt(mask) - .5, .5 - nd.distance_transform_edt(~mask))
    return nd.gaussian_filter(d.astype(np.float32), 1.6).clip(-60, 60)


class Ifri:
    def __init__(self, aga):
        """aga: land mask of the whole AGA map."""
        x0, y0, x1, y1 = WINDOW
        land, ground = extract()
        step = 20
        gx, gy = np.arange(x0, x1 + step, step), np.arange(y0, y1 + step, step)
        bend = RBFInterpolator(POINTS[:, :2], POINTS[:, 2:], smoothing=200)
        grid = bend(np.stack(np.meshgrid(gx, gy), -1).reshape(-1, 2)).reshape(len(gy), len(gx), 2)
        h, w = (y1 - y0) * FINE, (x1 - x0) * FINE
        at = np.mgrid[0:h, 0:w].astype(np.float32)
        ay, ax = y0 + (at[0] + .5) / FINE, x0 + (at[1] + .5) / FINE
        at = (at + .5) / FINE / step
        mx, my = (nd.map_coordinates(grid[..., i], at, order=1, mode='nearest') for i in (0, 1))
        H, W = land.shape
        to   = (my * UP - .5, mx * UP - .5)
        inside = np.minimum.reduce([mx, my, W / UP - mx, H / UP - my])
        mine = (inside > 3) & ((ax < NORTH[0]) | (ay > NORTH[1]))
        new  = (nd.map_coordinates(land, to, order=1, mode='nearest') > .5) & mine
        old  = aga[y0:y1, x0:x1].repeat(FINE, 0).repeat(FINE, 1)

        # Numa: whatever lies wholly in its box
        box = (ax > NUMA[0]) & (ax < NUMA[2]) & (ay > NUMA[1]) & (ay < NUMA[3])

        def within(mask):
            label, _ = nd.label(mask)
            out = np.bincount(label.ravel(), (~box).ravel()) > 0
            out[0] = True
            return ~out[label]
        numa, gone = components(within(new), 24), within(old)

        # islands and lakes with nothing like them on AGA
        def apart(mask, other, least):
            label, _ = nd.label(mask)
            size = np.bincount(label.ravel())
            hit  = np.bincount(label.ravel(), other.ravel()) > 0
            good = (size >= least) & ~hit
            good[0] = False
            return good[label]
        near  = lambda m, n: nd.binary_dilation(m, iterations=n)
        isles = apart(new & ~box, near(old, 5), 24)
        water = nd.binary_opening(~new & mine, np.ones((7, 7)))
        lakes = apart(water, near(~old, 7), 110)
        self.counts = [nd.label(m)[1] for m in (isles, lakes, numa)]

        self.add  = signed(isles | numa)
        self.cut  = signed(lakes | near(gone, 8))       # the old coast of Numa goes with its outline
        # the colours fade towards the south, where the picture ends
        weight = ((H / UP - my) / 130).clip(0, 1) * mine
        self.weight = (weight * weight * (3 - 2 * weight)).astype(np.float32)
        self.ground = np.dstack([nd.map_coordinates(ground[..., i], to, order=1, mode='nearest')
                                 for i in range(4)]) * self.weight[..., None]

    def touches(self, ay, ax):
        x0, y0, x1, y1 = WINDOW
        return ay[-1] > y0 and ay[0] < y1 and ax[-1] > x0 and ax[0] < x1

    def _sample(self, layer, ay, ax, outside):
        x0, y0 = WINDOW[:2]
        at = np.meshgrid((ay + .5 - y0) * FINE - .5, (ax + .5 - x0) * FINE - .5, indexing='ij')
        return nd.map_coordinates(layer, at, order=1, mode='constant', cval=outside)

    def coast(self, ay, ax, L):
        """Land mask L with lakes cut out and islands added."""
        return L & (self._sample(self.cut, ay, ax, -60) <= 0) | (self._sample(self.add, ay, ax, -60) > 0)

    def paint(self, ay, ax, tint):
        """Ground colours laid over tint, both premultiplied RGBA."""
        w = self._sample(self.weight, ay, ax, 0)[..., None]
        return tint * (1 - w) + np.dstack([self._sample(self.ground[..., i], ay, ax, 0) for i in range(4)])


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    from make_aga_canvas import land_mask
    aga  = land_mask(np.asarray(Image.open(ROOT / 'RESOURCES/AGA60001MAP.png').convert('RGB')))
    ifri = Ifri(aga)
    print('islands added: {}, lakes added: {}, islands of Numa: {}'.format(*ifri.counts))
    x0, y0, x1, y1 = WINDOW
    ay, ax = np.arange(y0, y1), np.arange(x0, x1)
    L    = ifri.coast(ay, ax, aga[y0:y1, x0:x1])
    tint = ifri.paint(ay, ax, np.zeros((*L.shape, 4)))
    out  = np.where(L[..., None], np.array([255, 236, 199]) * (1 - tint[..., 3:] / 255) + tint[..., :3],
                    (82, 147, 178))
    out[L ^ nd.binary_erosion(L)] = (91, 69, 22)
    Image.fromarray(out.clip(0, 255).astype(np.uint8)).save(sys.argv[1])
