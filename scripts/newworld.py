#!/usr/bin/env python3
"""
Coastline and ground colours of Aztlan from RESOURCES/NewWorld.png, bent to the
shape that it has on the world map. Used by make_aga_canvas.py.

The picture ends in Nahuacan; further north comes another one, see woven.py.

Usage: python3 scripts/newworld.py preview.png     # the extracted map, not bent yet
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as nd
from scipy.interpolate import RBFInterpolator

from common import ROOT
from ifri import FILL, HILLS, MOUNTAINS, PAINT, components, signed
from theah import SEA, fill_in

UP     = 2                               # the picture is worked on enlarged this much
ICE_SOUTH = 3850                         # below this row the sea is covered with white ice

# title, compass rose, both legends, scale bar
BOXES = [(2170, 60, 2830, 330), (2850, 40, 3140, 340), (180, 4420, 1600, 4940),
         (2740, 4420, 3140, 4940), (2130, 4820, 2760, 4930)]

# big names of mountains, which would pass for mountains themselves
NAMES = [(1870, 4225, 1980, 4270), (1875, 4305, 1975, 4355), (1840, 4388, 2010, 4432),
         (2235, 3205, 2375, 3250), (2215, 3285, 2390, 3330), (2045, 3720, 2180, 3765),
         (2030, 3800, 2200, 3848), (1865, 2620, 1985, 2692)]


def extract():
    """(signed distance to the coast, + on land; premultiplied RGBA ground), both enlarged UP times."""
    rgb = np.asarray(Image.open(ROOT / 'RESOURCES/NewWorld.png').convert('RGB')).astype(np.int16)
    best, kind = np.full(rgb.shape[:2], 999, np.int16), np.zeros(rgb.shape[:2], np.int8)
    for i, c in enumerate(SEA + list(FILL.values())):
        d = np.abs(rgb - np.array(c, np.int16)).max(-1)
        kind[d < best] = i
        best = np.minimum(best, d)
    known = best <= 11
    for x0, y0, x1, y1 in BOXES:
        kind[y0:y1, x0:x1], known[y0:y1, x0:x1] = 0, True
    r, g, b = (rgb[..., i].astype(int) for i in range(3))
    # ice at sea is bluish white, snow on land is yellowish white
    known &= ~((kind == len(SEA) + 5) & (r - b < 3))
    known &= ~((kind >= len(SEA) - 2) & (kind < len(SEA)) & (r - b > 1))
    south = np.arange(rgb.shape[0])[:, None] > ICE_SOUTH
    # elsewhere pure white next to black is a town sign
    known &= south | (rgb.min(-1) < 247) | ~nd.binary_dilation(rgb.max(-1) < 70, iterations=6)
    # edges of snow look like desert, but there is none that far south
    sandy = (kind == len(SEA) + 3) | (kind == len(SEA) + 4)
    snowy = nd.gaussian_filter((known & (kind == len(SEA) + 5)).astype(np.float32), 8) > .12
    known &= ~(sandy & (south | snowy & ~(nd.uniform_filter((known & sandy).astype(np.float32), 15) > .5)))
    water = known & (kind < len(SEA))
    parts = [known & (kind == len(SEA) + i) for i in range(len(FILL))]
    solid = np.any(parts, 0)
    enlarge = lambda a: nd.zoom(a.astype(np.float32), UP, order=1, grid_mode=True, mode='nearest')

    # land or sea: small islands are mostly outline, so it counts as land, if less so
    line = (b - r > 30) & (b - r > 2.2 * (g - r)) & (r > 60) & ~known
    (p, _), total = fill_in((solid + .45 * line, water), .8)
    for sigma in (2.5, 7, 18):
        (q, _), t = fill_in((solid, water), sigma)
        p = np.where(total < .03, q, p)
        total = np.where(total < .03, t, total)
    L = nd.gaussian_filter(enlarge(p), .8) > .5
    big = lambda m: m.repeat(UP, 0).repeat(UP, 1)

    label, _ = nd.label(L)               # lettering has no land colour inside
    size  = np.bincount(label.ravel())
    count = lambda m: np.bincount(label.ravel(), big(m).ravel())
    ground_ = parts[0] | parts[1] | parts[2] | south & parts[5]
    good  = (size >= 40) & (count(ground_) >= np.maximum(4, .04 * size)) & (count(r - g > 80) < .1 * size)
    good |= size > 20000
    good[0] = False
    L = good[label]
    W = ~L                               # river lines are not straits
    wide = nd.binary_dilation(nd.binary_opening(W, np.ones((7, 7))), iterations=4) & W
    thin, _ = nd.label(W & ~wide, np.ones((3, 3)))
    size = np.bincount(thin.ravel())
    size[0] = 0
    L |= size[thin] > 150
    label, _ = nd.label(~L)              # lakes: big enough and really blue
    size = np.bincount(label.ravel())
    blue = np.bincount(label.ravel(), big(water & (b - r > 8)).ravel())
    lake = (size >= 500) & (blue > .35 * size)
    lake[0] = False
    L = ~lake[label]
    dist = np.where(L, nd.distance_transform_edt(L) - .5, .5 - nd.distance_transform_edt(~L))
    dist = nd.gaussian_filter(dist.astype(np.float32), 1.2).clip(-150, 150) / UP

    # ground: the strongest colour wins, with edges softened afterwards
    parts[5] &= nd.gaussian_filter(parts[5].astype(np.float32), 8) > .12     # not town signs
    parts[5] = components(nd.binary_dilation(parts[5], iterations=3), 500) & parts[5]
    parts[4] = components(nd.binary_opening(parts[4], np.ones((2, 2))), 60)
    share, total = fill_in(parts, 2)
    for sigma in (5, 12, 35):
        more, t = fill_in(parts, sigma)
        share = [np.where(total < .05, m, s) for m, s in zip(more, share)]
        total = np.where(total < .05, t, total)
    first = np.stack([nd.gaussian_filter(enlarge(s), 2) for s in share]).argmax(0)
    ground = np.zeros((*first.shape, 4), np.float32)
    for i, name in enumerate(FILL):
        c, a = PAINT[name]
        ground += nd.gaussian_filter((first == i).astype(np.float32), 1.8)[..., None] * a \
            * np.array([*c, 255], np.float32)

    # hill and mountain symbols become soft patches of colour
    red   = nd.binary_dilation(r - g > 80, iterations=3)
    brown = (r - b > 45) & (r - g > 18) & (r - g < 72) & (r < 195) & ~red
    # mountains are shaded grey and stand on tan or snow; lettering elsewhere is left out
    rough = nd.gaussian_filter(share[2] + share[5], 5) > .42
    dark  = (r + g + b < 400) & (abs(r - b) < 45) & (abs(r - g) < 30) & rough & ~red
    for x0, y0, x1, y1 in NAMES:
        dark[y0:y1, x0:x1] = False
    for mask, (c, a), low, high in ((brown, HILLS, .06, .2), (dark, MOUNTAINS, .10, .27)):
        k = nd.gaussian_filter(mask.astype(np.float32), 6)
        k = nd.gaussian_filter(enlarge(((k - low) / (high - low)).clip(0, 1)), 5)[..., None] * a
        ground = ground * (1 - k) + k * np.array([*c, 255], np.float32)
    return dist, ground


class Bent:
    """A map bent to the shape of AGA. Subclasses say which one and where it fades out."""
    STEP = 10
    POINTS = WINDOW = SCALE = extract = None

    def __init__(self):
        self.dist, self.ground = self.extract()
        # places matched on both maps: AGA x, y, map x, y
        points = np.array(json.loads((Path(__file__).parent / self.POINTS).read_text()))
        bend = RBFInterpolator(points[:, :2], points[:, 2:], smoothing=200)
        x0, y0, x1, y1 = self.WINDOW
        gx, gy = np.arange(x0, x1 + 1, self.STEP), np.arange(y0, y1 + 1, self.STEP)
        self.grid = bend(np.stack(np.meshgrid(gx, gy), -1).reshape(-1, 2)).reshape(len(gy), len(gx), 2)

    def touches(self, ay, ax):
        x0, y0, x1, y1 = self.WINDOW
        return ay[-1] > y0 and ay[0] < y1 and ax[-1] > x0 and ax[0] < x1

    def at(self, ay, ax):
        """(weight, distance to coast in AGA px, weighted ground, its weight) for AGA rows ay and columns ax."""
        at = np.meshgrid((ay - self.WINDOW[1]) / self.STEP, (ax - self.WINDOW[0]) / self.STEP, indexing='ij')
        mx, my = (nd.map_coordinates(self.grid[..., i], at, order=1, mode='constant', cval=-1e4)
                  for i in (0, 1))
        weight, weight2 = ((k * k * (3 - 2 * k))[..., None]
                           for k in (f.clip(0, 1) for f in self.fades(mx, my)))
        if not weight.any():
            return None
        to = (my * UP - .5, mx * UP - .5)
        dist   = nd.map_coordinates(self.dist, to, order=1, mode='nearest') / self.SCALE
        ground = np.dstack([nd.map_coordinates(self.ground[..., i], to, order=1, mode='nearest')
                            for i in range(4)])
        return weight, dist[..., None], ground * weight2, weight2


class NewWorld(Bent):
    POINTS = 'newworld_points.json'
    WINDOW = (380, 1150, 2420, 4480)     # part of AGA that the picture covers: x0, y0, x1, y1
    SCALE  = 1.65                        # NewWorld.png px per AGA px, for distances
    extract = staticmethod(extract)

    def __init__(self, aga):
        """aga: land mask of the whole AGA map."""
        super().__init__()
        self.keep = None
        # islets that only AGA has
        x0, y0, x1, y1 = self.WINDOW
        weight, dist, *_ = self.at(np.arange(y0, y1), np.arange(x0, x1))
        new = nd.binary_dilation((dist[..., 0] > 0) | (weight[..., 0] < .5), iterations=5)
        label, _ = nd.label(aga[y0:y1, x0:x1])
        hit = np.bincount(label.ravel(), new.ravel()) > 0
        hit[0] = True
        self.kept = int((~hit).sum())
        self.keep = signed(~hit[label])

    def fades(self, mx, my):
        h, w  = (s / UP for s in self.dist.shape)
        sides = np.minimum.reduce([mx, w - mx, h - my]) / 50
        return np.minimum(sides, (my - 4) / 50), np.minimum(sides, (my - 4) / 60)

    def at(self, ay, ax):
        found = super().at(ay, ax)
        if found is None or self.keep is None:
            return found
        at = np.meshgrid(ay - self.WINDOW[1], ax - self.WINDOW[0], indexing='ij')
        kept = nd.map_coordinates(self.keep, at, order=1, mode='constant', cval=-60)
        return found[0], np.maximum(found[1], kept[..., None]), *found[2:]


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    dist, ground = extract()
    land = np.array([255, 236, 199]) * (1 - ground[..., 3:] / 255) + ground[..., :3]
    out  = np.where(dist[..., None] > 0, land, (82, 147, 178))
    out[abs(dist) < .7] = (91, 69, 22)
    Image.fromarray(out.clip(0, 255).astype(np.uint8)).save(sys.argv[1])
