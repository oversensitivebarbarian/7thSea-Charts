#!/usr/bin/env python3
"""
Ground colours of Khitai, Kammerra and the lands east of Théah. Used by
make_aga_canvas.py.

RESOURCES/Khitai.png says what grows where, but it is small (1718 px). So it only
gives the kind of ground; AGA, almost 4 times finer, gives the exact borders,
hills, mountains and wide rivers. The coast stays as it is on AGA.

Usage: python3 scripts/khitai.py preview.png
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as nd
from scipy.interpolate import RBFInterpolator

from common import ROOT
from ifri import HILLS, MOUNTAINS, components
from theah import fill_in

Image.MAX_IMAGE_PIXELS = None

WINDOW = (4230, 0, 9630, 4300)           # part of AGA: x0, y0, x1, y1
WEST   = (4240, 4335)                    # AGA x where the colours fade in, under those of Théah
IFRI   = (4600, 3000)                    # a place on Ifri, which keeps its own colours
D      = 2                               # kinds of ground are worked out at 1/D of the AGA size
BOXES  = [(1395, 20, 1718, 310), (1560, 360, 1718, 1075)]      # compass, title, legend: at sea
# decorations of AGA that look like mountains: a fan and lines of old paper
DECOR  = [(6580, 170, 7150, 560), (7330, 0, 8030, 235), (4640, 135, 5020, 335)]
BLACK  = (5230, 1020, 5410, 1165)        # the Black Desert
# names on AGA that would pass for hills
NAMES  = [(5310, 400, 5612, 447), (4850, 712, 5050, 745), (5420, 597, 5780, 642), (5470, 720, 5720, 765),
          (5728, 278, 6000, 322), (5905, 392, 6240, 452), (5915, 498, 6235, 547), (6480, 325, 6720, 372),
          (7003, 398, 7255, 447), (5013, 867, 5172, 915), (5326, 847, 5480, 893), (5604, 1004, 5738, 1045),
          (4516, 1008, 4800, 1055), (5345, 967, 5455, 1018), (5000, 1017, 5110, 1070), (5555, 1295, 5670, 1348),
          (5185, 1196, 5640, 1246), (4480, 1252, 4645, 1298), (6620, 655, 6942, 700), (6810, 1055, 7075, 1105),
          (7355, 3733, 7710, 3793), (5865, 1076, 6025, 1120), (7305, 980, 7590, 1030),
          (5488, 658, 5622, 692), (5438, 1158, 5525, 1196), (4638, 1183, 4732, 1214), (4543, 1148, 4642, 1182),
          (4628, 983, 4772, 1017), (5433, 903, 5552, 932), (5010, 820, 5112, 851), (5168, 813, 5330, 852),
          (5372, 783, 5452, 814), (7760, 722, 7912, 790)]
HAN    = (915, 180, 985, 222)            # a name on Khitai.png with a bright rim
SNOWY  = [(4590, 130, 5100, 440), (4680, 440, 5114, 580)]      # an island that is all snow on Khitai.png, drawn elsewhere there

FILL = {'plains': (192, 196, 137), 'light': (141, 174, 105), 'heavy': (70, 99, 51), 'jungle': (98, 135, 83),
        'desert': (218, 182, 87), 'salt': (176, 136, 82), 'tundra': (173, 163, 115),
        'bare': (215, 204, 181), 'snow': (216, 212, 211)}
PAINT = {'plains': ((180, 188, 126), .8), 'light': ((132, 168, 98), .8), 'heavy': ((20, 92, 52), .92),
         'jungle': ((32, 118, 65), .9), 'desert': ((212, 174, 96), .9), 'salt': ((190, 142, 92), .85),
         'tundra': ((178, 168, 122), .8), 'bare': ((232, 208, 158), .65), 'snow': ((247, 246, 242), .95),
         'marsh': ((150, 178, 146), .8), 'rough': ((214, 182, 136), .8)}


def kinds():
    """Share of each kind of ground on Khitai.png, reaching over symbols, names and the sea."""
    rgb = np.asarray(Image.open(ROOT / 'RESOURCES/Khitai.png').convert('RGB')).astype(np.int16)
    best, kind = np.full(rgb.shape[:2], 999, np.int16), np.zeros(rgb.shape[:2], np.int8)
    colours = list(FILL.values()) + [(201, 167, 83), (160, 150, 112)]       # mountains, hills
    for i, c in enumerate(colours):
        d = np.abs(rgb - np.array(c, np.int16)).max(-1)
        kind[d < best] = i
        best = np.minimum(best, d)
    known = best <= 13
    r, g, b = (rgb[..., i].astype(int) for i in range(3))
    sea = nd.median_filter(((b - r > 8) & (g > r)).astype(np.uint8), 5) > 0
    for x0, y0, x1, y1 in BOXES:
        sea[y0:y1, x0:x1] = True
    known &= ~nd.binary_dilation(sea, iterations=2)
    # hills and mountains are hatched with dark brown on ochre or brown
    stroke = nd.gaussian_filter(((r + g + b < 330) & (r >= b) & (r - g < 45)).astype(np.float32), 3)
    (brown, _), t = fill_in((known & np.isin(kind, (4, 6, 9, 10)), known & ~np.isin(kind, (4, 6, 9, 10))), 3)
    rough  = (stroke > .16) & (brown > .55) & (t > .02) & ~sea
    rough[HAN[1]:HAN[3], HAN[0]:HAN[2]] = False
    rough  = components(nd.binary_opening(rough, iterations=2), 60)
    rough  = nd.binary_dilation(rough, iterations=2) & ~sea
    known[HAN[1]:HAN[3], HAN[0]:HAN[2]] = False
    parts  = [known & (kind == i) & ~rough for i in range(len(FILL))]
    for i, least in ((3, 60), (5, 400), (7, 130), (8, 700)):       # smaller spots are names and shallows
        parts[i] = components(nd.binary_closing(parts[i], iterations=2), least) & parts[i]
    parts[4] |= known & (kind == 9) & ~rough
    parts[6] |= known & (kind == 10) & ~rough
    dashes = nd.gaussian_filter(((b > r + 5) & ~sea).astype(np.float32), 5)
    marsh  = parts[7] & (dashes > .045)
    marsh  = components(nd.binary_closing(marsh, iterations=3), 250) & parts[7]
    parts[7] &= ~marsh
    parts += [marsh, rough]
    share, total = fill_in(parts, .9)
    for sigma in (3, 8, 25, 70):
        more, t = fill_in(parts, sigma)
        share = [np.where(total < .06, m, s) for m, s in zip(more, share)]
        total = np.where(total < .06, t, total)
    return np.stack(share).astype(np.float32)


def rivers(rgb, land):
    """Land mask with the wide rivers of AGA cut out that were taken for white lettering."""
    x0, y0, x1, y1 = WINDOW
    box = np.s_[y0:y1, x0:x1]
    a   = rgb[box].astype(np.int16)
    new = (a > 245).all(-1) & land[box]
    label, n = nd.label(new, np.ones((3, 3)))
    size = np.bincount(label.ravel())
    ring = nd.grey_dilation(label, size=(7, 7))
    ring[new] = 0
    blue = (a[..., 2] - a[..., 0] > 15) & (a[..., 0] < 170)
    edge = np.bincount(ring.ravel(), blue.ravel(), n + 1) / np.maximum(np.bincount(ring.ravel(), minlength=n + 1), 1)
    good = (size >= 60) & (edge > .25)
    good[0] = False
    new  = good[label]
    new  = nd.binary_dilation(new)
    near = nd.binary_dilation(new, iterations=10)
    water = nd.binary_closing(new | ~land[box], iterations=8) & near     # small gaps at towns
    water &= land[box]
    water[:, :5700 - x0] = False         # only in Khitai
    out = land.copy()
    out[box] &= ~water
    return out, water


class Khitai:
    def __init__(self, rgb, land):
        """rgb, land: the whole AGA map and its land mask."""
        x0, y0, x1, y1 = WINDOW
        a, land_ = rgb[y0:y1, x0:x1], land[y0:y1, x0:x1]
        h, w = (y1 - y0) // D, (x1 - x0) // D
        small = lambda m: m.astype(np.float32).reshape(h, D, w, D).mean((1, 3))

        # Khitai.png bent to the shape of AGA
        points = np.array(json.loads((Path(__file__).parent / 'khitai_points.json').read_text()))
        bend = RBFInterpolator(points[:, :2], points[:, 2:], smoothing=300)
        step = 20
        gx, gy = np.arange(x0, x1 + step, step), np.arange(y0, y1 + step, step)
        grid = bend(np.stack(np.meshgrid(gx, gy), -1).reshape(-1, 2)).reshape(len(gy), len(gx), 2)
        at   = (np.mgrid[0:h, 0:w].astype(np.float32) + .5) * D / step
        mx, my = (nd.map_coordinates(grid[..., i], at, order=1, mode='nearest') for i in (0, 1))
        share = np.stack([nd.map_coordinates(s, (my, mx), order=1, mode='nearest') for s in kinds()])
        names = [*FILL, 'marsh', 'rough']

        # what AGA shows there, without symbols and names
        lit   = a.astype(np.int16).sum(-1)
        clean = land_ & nd.binary_erosion(land_, iterations=3) & (lit > 260) & (lit < 730)
        near  = nd.distance_transform_edt(~clean, return_distances=False, return_indices=True)
        look  = np.stack([small(nd.median_filter(a[..., i][tuple(near)], 5)) for i in range(3)])
        look  = np.stack([nd.gaussian_filter(nd.median_filter(v, 7), 1.5) for v in look])

        # dark strokes of hills and mountains on AGA
        base   = nd.uniform_filter(lit.astype(np.float32), 25)
        r, g, b = (a[..., i].astype(int) for i in range(3))
        inner  = nd.binary_erosion(land_, iterations=5)
        stroke = (lit < base - 70) & (lit < 330) & (r - g < 24) & (g - r < 45) & (b - r < 10) & inner
        for bx0, by0, bx1, by1 in DECOR + NAMES + [BLACK]:
            stroke[by0:by1, max(bx0 - x0, 0):bx1 - x0] = False
        stroke = small(stroke)
        dense  = nd.gaussian_filter(stroke, 7)
        hilly  = nd.gaussian_filter(share[-1], 12)       # where Khitai.png has hills, more or less
        west   = np.clip((5750 - (x0 + np.arange(w) * D)) / 200, 0, 1)[None]    # there the maps differ
        rough  = (dense * (.35 + 1.3 * np.maximum(hilly, .38 * west).clip(0, 1)) > .085)
        for bx0, by0, bx1, by1 in DECOR:
            box = np.s_[by0 // D:by1 // D, (bx0 - x0) // D:(bx1 - x0) // D]
            rough[box] |= share[-1][box] > .5
        rough  = components(nd.binary_closing(rough, iterations=3), 250)

        # borders of the other kinds follow the colours of AGA
        share = share[:-1]
        for bx0, by0, bx1, by1 in SNOWY:
            box = np.s_[:, by0 // D:by1 // D, (bx0 - x0) // D:(bx1 - x0) // D]
            share[box] = np.eye(len(share), dtype=np.float32)[names.index('snow')][:, None, None]
        # the forests north of Ussura lie elsewhere on AGA
        share[names.index('light'), :500, :485] += share[names.index('heavy'), :500, :485]
        share[names.index('heavy'), :500, :485] = 0
        share /= np.maximum(share.sum(0), 1e-6)
        prior = np.stack([nd.gaussian_filter(s, 2) for s in share])
        score = np.zeros_like(prior)
        for i, s in enumerate(share):
            s = s * ~rough
            n = nd.gaussian_filter(s, 45) + 1e-4
            d = sum((v - nd.gaussian_filter(v * s, 45) / n) ** 2 for v in look)
            score[i] = (prior[i] + .01 * (prior[i] > .004)) * np.exp(-d / (2 * 22 ** 2))
        score /= np.maximum(score.sum(0), 1e-12)
        score = np.stack([nd.gaussian_filter(s, 1.3) for s in score])

        # clearings in jungles and thickets on plains, where AGA is lighter or darker
        tone = nd.gaussian_filter(look.sum(0), 1.5)
        kind = score.argmax(0)
        text = nd.gaussian_filter(small(lit < 100), 9) > .012            # names are darker, their rims lighter
        for name, sign in (('jungle', 1), ('heavy', 1), ('plains', -1)):
            mask = (kind == names.index(name)) & ~rough
            some = nd.gaussian_filter(mask.astype(np.float32), 30) + 1e-3
            mean = nd.gaussian_filter(tone * mask, 30) / some
            diff = (tone - mean) * sign * mask
            wide = np.sqrt(nd.gaussian_filter(diff ** 2, 60) / (nd.gaussian_filter(mask.astype(np.float32), 60) + 1e-3)) + 2
            spot = components((diff > (1.0 if sign > 0 else 1.5) * wide) & (nd.distance_transform_edt(mask) > 2) & ~text, 14)
            spot = nd.gaussian_filter(spot.astype(np.float32), 1)
            score *= 1 - spot
            score[names.index('light')] += spot

        up = lambda m: nd.zoom(m.astype(np.float32), D, order=1, grid_mode=True, mode='nearest')
        best, first = np.full((h * D, w * D), -1, np.float32), np.zeros((h * D, w * D), np.int8)
        for i, s in enumerate(score):
            s = up(s)
            first[s > best] = i
            best = np.maximum(best, s)
        tan = nd.gaussian_filter(up(rough), 2) > .5
        for bx0, by0, bx1, by1 in SNOWY:
            tan[by0 - y0:by1 - y0, bx0 - x0:bx1 - x0] = False      # mountains of the snowy island
        first[tan] = len(names) - 1
        ground = np.zeros((*first.shape, 4), np.float32)
        for i, name in enumerate(names):
            c, o = PAINT[name]
            ground += nd.gaussian_filter((first == i).astype(np.float32), 1.)[..., None] * o \
                * np.array([*c, 255], np.float32)

        # patches of colour for hills (brown on AGA) and mountains (ochre, or high in the west)
        ochre = nd.gaussian_filter(look[0] - look[2], 5)
        peaks = ((ochre - 68) / 14).clip(0, 1)
        fine  = nd.gaussian_filter(stroke, 2.2)
        mean  = nd.gaussian_filter(stroke, 14) + .02
        k     = ((fine / mean - .75) / .5).clip(0, 1) * nd.gaussian_filter(rough.astype(np.float32), 2)
        for (c, o), part in ((HILLS, k * (1 - peaks)), (MOUNTAINS, k * peaks)):
            part = nd.gaussian_filter(up(part), 1.5)[..., None] * o
            ground = ground * (1 - part) + part * np.array([*c, 255], np.float32)

        bx0, by0, bx1, by1 = BLACK
        box  = np.s_[by0 - y0 - 20:by1 - y0 + 20, bx0 - x0 - 20:bx1 - x0 + 20]
        c, o = MOUNTAINS
        part = nd.gaussian_filter((nd.gaussian_filter(lit[box].astype(np.float32), 4) < 330).astype(np.float32), 2)
        ground[box] = ground[box] * (1 - part[..., None]) + part[..., None] * np.array([*c, 255], np.float32)

        # Ifri keeps its colours; so does Théah, which is laid over this one
        label, _ = nd.label(land[::4, ::4], np.ones((3, 3)))
        ifri = label == label[IFRI[1] // 4, IFRI[0] // 4]
        away = nd.distance_transform_edt(~ifri) < nd.distance_transform_edt(ifri | (label == 0))
        away = away[y0 // 4:y1 // 4 + 2, x0 // 4:x1 // 4 + 2].repeat(4, 0).repeat(4, 1)[y0 % 4:, x0 % 4:]
        away[1400 - y0:, :5450 - x0] = True              # islets around Ifri
        fade = ((np.arange(x0, x1) - WEST[0]) / (WEST[1] - WEST[0])).clip(0, 1)
        self.weight = (~away[:y1 - y0, :x1 - x0] * fade * fade * (3 - 2 * fade)).astype(np.float32)
        self.ground = ground * self.weight[..., None]

    def touches(self, ay, ax):
        x0, y0, x1, y1 = WINDOW
        return ay[-1] > y0 and ay[0] < y1 and ax[-1] > x0 and ax[0] < x1

    def paint(self, ay, ax, tint):
        """Ground colours laid over tint, both premultiplied RGBA."""
        at = np.meshgrid(ay - WINDOW[1], ax - WINDOW[0], indexing='ij')
        take = lambda m: nd.map_coordinates(m, at, order=1, mode='constant')
        return tint * (1 - take(self.weight)[..., None]) + np.dstack([take(self.ground[..., i]) for i in range(4)])


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    from make_aga_canvas import land_mask
    rgb = np.asarray(Image.open(ROOT / 'RESOURCES/AGA60001MAP.png').convert('RGB'))
    land, _ = rivers(rgb, land_mask(rgb))
    k = Khitai(rgb, land)
    x0, y0, x1, y1 = WINDOW
    out = np.array([255, 236, 199]) * (1 - k.ground[..., 3:] / 255) + k.ground[..., :3]
    out[~land[y0:y1, x0:x1]] = (82, 147, 178)
    Image.fromarray(out.clip(0, 255).astype(np.uint8)).save(sys.argv[1])
