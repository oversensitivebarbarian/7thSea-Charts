#!/usr/bin/env python3
"""
Coastline and ground colours of northern Aztlan from RESOURCES/1knations.png
("The Woven Land"), bent to the shape that it has on the world map. Used by
make_aga_canvas.py.

The plain brown west of the picture is unknown territory, so it stays empty;
only a narrow shore is left along the lakes that border on it, as on AGA.

Usage: python3 scripts/woven.py preview.png     # the extracted map, not bent yet
"""
import sys

import numpy as np
from PIL import Image
from scipy import ndimage as nd

from common import ROOT
from ifri import HILLS, MOUNTAINS, PAINT, components
from newworld import Bent
from theah import fill_in

UP    = 2                                # the picture is worked on enlarged this much
FRAME = (52, 52, 3404, 2252)             # the map itself: x0, y0, x1, y1
SHORE = 16                               # px of land between a lake and the unknown
SHORE_SOUTH = 1250                       # below this row the unknown borders on the ocean

SEA = [(235, 247, 250), (208, 238, 250), (199, 238, 247), (190, 232, 250), (157, 223, 247),
       (145, 205, 241), (127, 175, 226), (243, 250, 253), (250, 253, 253)]     # the last two: ice
FILL = {'light': (175, 223, 134), 'dense': (89, 184, 52), 'tan': (211, 190, 144),
        'desert': (250, 250, 211), 'deep': (235, 223, 202), 'snow': (250, 249, 241)}
UNKNOWN = (211, 190, 144)

BOXES  = [(3150, 60, 3404, 290)]                                   # compass rose, at sea
LEGEND = [(52, 60, 985, 200), (68, 215, 262, 1150)]                # title and legend, in the unknown
# names that would pass for mountains
NAMES = [(1355, 92, 1530, 132), (1742, 160, 1858, 192), (2002, 195, 2160, 236), (2475, 200, 2636, 240),
         (2186, 268, 2300, 298), (1880, 332, 2060, 366), (1645, 382, 1780, 418), (1975, 720, 2126, 798),
         (1228, 716, 1384, 752), (1088, 764, 1245, 802), (1112, 1152, 1228, 1190), (1228, 1264, 1346, 1300),
         (2092, 960, 2162, 996), (1690, 1905, 1820, 1938), (1948, 1620, 2065, 1718)]
RIMS  = [(1086, 780, 1192, 800)]         # a name with a bluish rim, which would pass for a lake


def extract():
    """(signed distance to the coast, + on land; premultiplied RGBA ground), both enlarged UP times."""
    rgb = np.asarray(Image.open(ROOT / 'RESOURCES/1knations.png').convert('RGB')).astype(np.int16)
    fx0, fy0, fx1, fy1 = FRAME           # the frame repeats the outermost px of the map
    h, w = rgb.shape[:2]
    rgb = np.pad(rgb[fy0:fy1, fx0:fx1], ((fy0, h - fy1), (fx0, w - fx1), (0, 0)), mode='edge')
    best, kind = np.full((h, w), 999, np.int16), np.zeros((h, w), np.int8)
    for i, c in enumerate(SEA + list(FILL.values())):
        d = np.abs(rgb - np.array(c, np.int16)).max(-1)
        kind[d < best] = i
        best = np.minimum(best, d)
    known = best <= 10
    r, g, b = (rgb[..., i].astype(int) for i in range(3))
    known &= ~((kind == len(SEA) + 5) & (r - b < 4))      # ice is bluish, snow yellowish
    known &= ~((kind >= len(SEA) - 2) & (kind < len(SEA)) & (r - b > 1))
    # pure white next to black, with land around, is a town sign
    known &= (rgb.min(-1) < 250) | ~nd.binary_dilation(rgb.max(-1) < 70, iterations=6)

    red = r - g > 80                     # names of nations have a white rim
    known &= (rgb.min(-1) < 238) | (kind == len(SEA) + 5) | ~nd.binary_dilation(red, iterations=6)
    for x0, y0, x1, y1 in RIMS:
        known[y0:y1, x0:x1] &= kind[y0:y1, x0:x1] >= len(SEA)

    # the unknown: one plain area without any symbols
    plain = nd.binary_opening(np.abs(rgb - np.array(UNKNOWN)).max(-1) <= 5, np.ones((11, 11)))
    for x0, y0, x1, y1 in LEGEND:
        plain[y0:y1, x0:x1] = True
    label, _ = nd.label(plain)
    void  = label == label[700, 600]
    void  = nd.binary_closing(np.pad(void, 20, mode='edge'), iterations=8)[20:-20, 20:-20]
    label, _ = nd.label(~void)
    void |= np.bincount(label.ravel())[label] < 12000     # names of lakes
    for x0, y0, x1, y1 in BOXES:
        kind[y0:y1, x0:x1], known[y0:y1, x0:x1] = 0, True
    known &= ~void

    water = known & (kind < len(SEA))
    parts = [known & (kind == len(SEA) + i) for i in range(len(FILL))]
    solid = np.any(parts, 0)
    enlarge = lambda a: nd.zoom(a.astype(np.float32), UP, order=1, grid_mode=True, mode='nearest')
    big = lambda m: m.repeat(UP, 0).repeat(UP, 1)

    # land or sea: small islands are mostly outline, so it counts as land, if less so
    line = (b - r > 30) & (b - r > 2.2 * (g - r)) & (r > 40) & ~known & ~void
    (p, _), total = fill_in((solid + .45 * line, water), .8)
    for sigma in (2.5, 7, 18):
        (q, _), t = fill_in((solid, water), sigma)
        p = np.where(total < .03, q, p)
        total = np.where(total < .03, t, total)
    lakes = components(nd.binary_opening(water, np.ones((5, 5))), 2500)
    lakes[SHORE_SOUTH:] = False
    shore = void & (nd.gaussian_filter((nd.distance_transform_edt(~lakes) < SHORE).astype(np.float32), 3) > .5)
    p = np.where(void, shore, p)
    L = nd.gaussian_filter(enlarge(p), .9) > .5

    label, _ = nd.label(L)               # lettering has no land colour inside
    size   = np.bincount(label.ravel())
    count  = lambda m: np.bincount(label.ravel(), big(m).ravel())
    good   = (size >= 40) & (count(solid) >= np.maximum(6, .06 * size)) & (count(r - g > 80) < .1 * size)
    good  |= size > 20000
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
    parts[5] &= nd.gaussian_filter(parts[5].astype(np.float32), 5) > .12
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
    red   = nd.binary_dilation(red, iterations=3)
    rough = nd.gaussian_filter(share[2] + share[5], 5) > .42
    brown = (r - b > 45) & (r - g > 18) & (r - g < 72) & (r < 195) & ~red & ~void
    dark  = (r + g + b < 330) & (abs(r - b) < 45) & rough & ~red & ~void
    for x0, y0, x1, y1 in NAMES:
        dark[y0:y1, x0:x1] = False
    for mask, (c, a), low, high in ((brown, HILLS, .05, .17), (dark, MOUNTAINS, .09, .25)):
        k = nd.gaussian_filter(mask.astype(np.float32), 6)
        k = nd.gaussian_filter(enlarge(((k - low) / (high - low)).clip(0, 1)), 5)[..., None] * a
        ground = ground * (1 - k) + k * np.array([*c, 255], np.float32)
    return dist, ground


class Woven(Bent):
    POINTS = 'woven_points.json'
    WINDOW = (330, 60, 2690, 1480)
    SCALE  = 1.6
    extract = staticmethod(extract)

    def fades(self, mx, my):
        x0, y0, x1, y1 = FRAME
        sides = np.minimum.reduce([mx - x0, x1 - mx, my - y0]) / 8
        return np.minimum(sides, (y1 - my) / 16), np.minimum(sides, (y1 - my) / 30)

    def inland(self, shape):
        """0…1 on an AGA-sized map: land with its lakes and narrow waters, away from the open sea."""
        x0, y0, x1, y1 = self.WINDOW
        found = self.at(np.arange(y0, y1), np.arange(x0, x1))
        land  = nd.binary_fill_holes((found[1][..., 0] > 0) & (found[0][..., 0] > .5))
        wide  = nd.distance_transform_edt(~land) < 12
        wide  = nd.distance_transform_edt(nd.binary_fill_holes(wide)) > 18
        wide[:400 - y0] = wide[820 - y0:] = False         # only around the long strait
        land  = nd.distance_transform_edt(land) > 5
        land |= wide
        out   = np.zeros(shape, np.float32)
        out[y0:y1, x0:x1] = nd.gaussian_filter(land.astype(np.float32), 3)
        return out


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    dist, ground = extract()
    land = np.array([255, 236, 199]) * (1 - ground[..., 3:] / 255) + ground[..., :3]
    out  = np.where(dist[..., None] > 0, land, (82, 147, 178))
    out[abs(dist) < .7] = (91, 69, 22)
    Image.fromarray(out.clip(0, 255).astype(np.uint8)).save(sys.argv[1])
