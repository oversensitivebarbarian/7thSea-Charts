#!/usr/bin/env python3
"""
Coastline and ground colours of Théah from "RESOURCES/7th Sea - Map of Théah.jpg",
bent to the shape that Théah has on the world map. Used by make_aga_canvas.py.

Usage: python3 scripts/theah.py preview.png     # the extracted map, not bent yet
"""
import sys
import unicodedata

import numpy as np
from PIL import Image
from scipy import ndimage as nd
from scipy.interpolate import RBFInterpolator

from common import ROOT

# Towns found on both maps: position on the Théah map, position on AGA (px)
K, AX, AY = 2.55, 2850 / 1995, 3050      # the pairs were read from scaled-down pictures
TOWNS = np.array([
    [581, 563, 234, 594], [774, 642, 352, 608], [823, 716, 390, 640], [776, 717, 363, 645],
    [461, 715, 200, 686], [557, 765, 258, 694], [681, 760, 321, 677], [658, 837, 321, 716],
    [519, 871, 257, 750], [347, 801, 161, 743], [491, 965, 259, 799], [865, 558, 391, 559],
    [985, 590, 462, 565], [1072, 652, 519, 591], [1077, 706, 527, 619], [940, 623, 441, 585],
    [975, 828, 485, 684], [1161, 847, 587, 686], [1275, 856, 649, 690], [1219, 737, 608, 630],
    [1440, 785, 735, 656], [1372, 674, 691, 599], [1301, 341, 626, 434], [1389, 390, 684, 459],
    [1473, 421, 742, 478], [1526, 567, 775, 551], [1536, 616, 783, 576], [1634, 627, 841, 588],
    [1728, 698, 894, 632], [1787, 708, 966, 630], [1058, 212, 455, 378], [862, 1080, 456, 816],
    [1020, 1143, 540, 838], [1062, 1092, 557, 812], [1653, 908, 854, 727], [1286, 1080, 669, 803],
    [1093, 1000, 563, 765], [1891, 818, 990, 660], [481, 598, 186, 628], [369, 404, 84, 555],
    [358, 572, 118, 633], [1660, 1015, 858, 780], [1047, 389, 468, 465], [653, 662, 290, 632]], float)

# Colours of the map (fill only, without outlines, symbols and lettering)
SEA = [(226, 238, 243), (196, 231, 243), (186, 226, 238), (172, 220, 243), (129, 211, 243),
       (115, 198, 236), (94, 172, 219), (243, 247, 250), (248, 249, 251)]   # the last two: ice
FILL = {'light': (177, 212, 152), 'dense': (116, 180, 80), 'tan': (209, 186, 156),
        'desert': (249, 243, 214), 'snow': (245, 242, 235)}
# What they become on the world map: colour, opacity over bare parchment
PAINT = {'light': ((132, 168, 98), .75), 'dense': ((22, 111, 61), .9), 'tan': ((226, 198, 152), .75),
         'desert': ((206, 172, 98), .5), 'snow': ((247, 246, 242), .95)}
HILLS     = ((159, 124, 86), .75)
MOUNTAINS = ((125, 108, 91), .75)

BOXES = [(0, 0, 1480, 370), (130, 1200, 565, 3180)]      # title and legend, both at sea
EAST  = (4415, 4475)     # AGA x where the Théah coast gives way to AGA
EAST_GROUND = (4230, 4475)   # the same for ground colours, a softer change
EDGE  = 60               # px of the Théah map faded along its borders


def source():
    for f in (ROOT / 'RESOURCES').glob('*.jpg'):
        if unicodedata.normalize('NFC', f.stem) == '7th Sea - Map of Théah':
            return np.asarray(Image.open(f).convert('RGB'))
    raise SystemExit('RESOURCES/7th Sea - Map of Théah.jpg is missing')


def fill_in(masks, sigma):
    """Share of each mask around every px, counting only px that belong to some mask."""
    blur  = [nd.gaussian_filter(m.astype(np.float32), sigma) for m in masks]
    total = sum(blur)
    return [b / np.maximum(total, 1e-6) for b in blur], total


def extract():
    """Returns (signed distance to the coast in px, + on land; premultiplied RGBA ground)."""
    rgb = source()
    px  = nd.median_filter(rgb, size=(3, 3, 1)).astype(np.int16)
    names  = list(FILL)
    colours = np.array(SEA + list(FILL.values()), np.int16)
    best, kind = np.full(px.shape[:2], 999, np.int16), np.zeros(px.shape[:2], np.int8)
    for i, c in enumerate(colours):
        d = np.abs(px - c).max(-1)
        kind[d < best] = i
        best = np.minimum(best, d)
    known = best <= 9
    for x0, y0, x1, y1 in BOXES:
        kind[y0:y1, x0:x1], known[y0:y1, x0:x1] = 0, True

    # land or sea: outlines, roads and lettering take what is around them
    sea, land = known & (kind < len(SEA)), known & (kind >= len(SEA))
    r, g, b = (rgb[..., i].astype(int) for i in range(3))
    # small islands are mostly outline, so the outline counts as land, if less so
    # (it is more violet than the blue lettering at sea)
    line = (b - r > 35) & (b - r > 2.2 * (g - r)) & (r > 70) & ~known
    (p, _), total = fill_in((land + .45 * line, sea), 1.2)
    for sigma in (4, 12, 30):
        (q, _), t = fill_in((land, sea), sigma)
        p = np.where(total < .02, q, p)
        total = np.where(total < .02, t, total)
    L = p > .5

    # drop specks, fill holes left by white town signs, and river lines
    label, _ = nd.label(L)
    size = np.bincount(label.ravel()); size[0] = 0
    sure = np.bincount(label.ravel(), land.ravel())      # lettering has no land colour inside
    L = (size[label] >= 24) & (sure[label] >= 3)
    W = ~L
    wide = nd.binary_dilation(nd.binary_opening(W, nd.iterate_structure(nd.generate_binary_structure(2, 1), 5)),
                              iterations=4) & W
    thin, _ = nd.label(W & ~wide, np.ones((3, 3)))
    size = np.bincount(thin.ravel()); size[0] = 0
    L |= size[thin] > 350                # long and thin: a river, not a strait
    label, _ = nd.label(~L)
    size = np.bincount(label.ravel()); size[0] = 10**9
    L |= size[label] < 150
    label, _ = nd.label(~L)              # ice colour inside land is snow, not a lake
    ice  = known & ((kind == len(SEA) - 1) | (kind == len(SEA) - 2))
    seen = np.bincount(label.ravel(), (known & ~land).ravel())
    L |= (np.bincount(label.ravel(), ice.ravel()) > .5 * np.maximum(seen, 1))[label] & (size[label] < 4000)
    dist = np.where(L, nd.distance_transform_edt(L) - .5, .5 - nd.distance_transform_edt(~L))
    dist = nd.gaussian_filter(dist.astype(np.float32), 1.)

    # ground colours
    parts = [land & (kind == len(SEA) + i) for i in range(len(names))]
    label, _ = nd.label(parts[-1], np.ones((3, 3)))          # white town signs are not snow
    size = np.bincount(label.ravel()); size[0] = 0
    parts[-1] = size[label] >= 500
    share, total = fill_in(parts, 3.5)
    for sigma in (10, 30, 90):
        more, t = fill_in(parts, sigma)
        share = [np.where(total < .05, m, s) for m, s in zip(more, share)]
        total = np.where(total < .05, t, total)
    out = np.zeros((*L.shape, 4), np.float32)
    for name, s in zip(names, share):
        c, a = PAINT[name]
        out += s[..., None] * a * np.array([*c, 255], np.float32)

    # hill and mountain symbols become soft patches of colour
    red   = nd.binary_dilation(r - g > 80, iterations=6)      # names of countries
    brown = (r - b > 50) & (r - g > 22) & (r - g < 75) & (r < 195) & L & ~red
    dark  = (r + g + b < 260) & (abs(r - b) < 45) & L & ~red
    label, _ = nd.label(dark, np.ones((3, 3)))
    ok = np.zeros(label.max() + 1, bool)
    for i, (sy, sx) in enumerate(nd.find_objects(label), 1):
        h, w = sy.stop - sy.start, sx.stop - sx.start
        ok[i] = 30 <= w <= 190 and 12 <= h <= 110       # neither letters nor roads
    for mask, (c, a), low, high in ((brown, HILLS, .07, .22), (ok[label], MOUNTAINS, .035, .13)):
        k = nd.gaussian_filter(mask.astype(np.float32), 17)
        k = nd.gaussian_filter(((k - low) / (high - low)).clip(0, 1), 6)[..., None] * a
        out = out * (1 - k) + k * np.array([*c, 255], np.float32)
    return dist, out


class Theah:
    STEP = 16

    def __init__(self):
        self.dist, self.ground = extract()
        aga  = TOWNS[:, 2:] * AX + [AY, 0]
        bend = RBFInterpolator(aga, TOWNS[:, :2] * K, smoothing=1e3)
        # AGA window that holds the whole map
        self.x0, self.y0, x1, y1 = 2900, 200, EAST[1] + 40, 1500
        gx, gy = np.arange(self.x0, x1 + 1, self.STEP), np.arange(self.y0, y1 + 1, self.STEP)
        xx, yy = np.meshgrid(gx, gy)
        self.grid = bend(np.c_[xx.ravel(), yy.ravel()]).reshape(*xx.shape, 2)
        self.x1, self.y1 = gx[-1], gy[-1]
        self.scale = 3.4                 # Théah map px per AGA px, for distances

    def touches(self, ay, ax):
        return ay[-1] > self.y0 and ay[0] < self.y1 and ax[-1] > self.x0 and ax[0] < self.x1

    def at(self, ay, ax):
        """(weight, distance to coast in AGA px, weighted ground, its weight) for AGA rows ay and columns ax."""
        at = np.meshgrid((ay - self.y0) / self.STEP, (ax - self.x0) / self.STEP, indexing='ij')
        mx, my = (nd.map_coordinates(self.grid[..., i], at, order=3, mode='constant', cval=-1e4)
                  for i in (0, 1))
        h, w = self.dist.shape
        edge = np.minimum.reduce([mx, my, w - mx, h - my]) / EDGE

        # along the north coast, where the two maps differ more, the change is slower
        north = np.interp(ay, (520, 640), (1, 0))[:, None]

        def fade(limits):
            start = limits[0] + north * np.minimum(EAST_GROUND[0] - limits[0], 0)
            w = np.minimum(edge, (limits[1] - ax[None]) / (limits[1] - start)).clip(0, 1)
            return (w * w * (3 - 2 * w))[..., None]
        weight = fade(EAST)
        if not weight.any():
            return None
        dist = nd.map_coordinates(self.dist, (my, mx), order=1, mode='nearest') / self.scale
        ground = np.dstack([nd.map_coordinates(self.ground[..., i], (my, mx), order=1, mode='nearest')
                            for i in range(4)])
        return weight, dist[..., None], ground * fade(EAST_GROUND), fade(EAST_GROUND)


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    dist, ground = extract()
    land = np.array([255, 236, 199]) * (1 - ground[..., 3:] / 255) + ground[..., :3]
    out  = np.where(dist[..., None] > 0, land, (82, 147, 178))
    out[abs(dist) < 1.5] = (91, 69, 22)
    Image.fromarray(out.clip(0, 255).astype(np.uint8)).save(sys.argv[1])
