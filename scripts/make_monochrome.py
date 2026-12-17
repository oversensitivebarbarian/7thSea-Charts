#!/usr/bin/env python3
"""
Redraw a NEAR canvas as an old map on parchment, in one range of browns, after
"Making a map of Scotland - Lord of the Rings Style" by Callum Ogden:

  python3 scripts/make_monochrome.py                                  # canvas/near_khitai.xcf → canvas/monochrome.xcf
  python3 scripts/make_monochrome.py --preview 22 9 3 x.png --work DIR  # columns 22-24, rows 9-11

The coast is that of the layer "land" of the canvas, and its colours say where
mountains, forests, deserts and snow are. Rivers and roads: see mono_lines.py.
Symbols are the Widman sprites of Wonderdraft/7thSea. On this Mercator canvas they
grow towards the poles, so on the globe they have one size everywhere.

Layers, bottom to top: "background" (sea), "shallows", "unmapped" (white paper
where there is no map), "land", "rivers", "roads", "trees", "mountains", and empty "graphics" and "labels". cut_canvas.py cuts it.
--work keeps what was read from the canvas, for further runs.
"""
import argparse
import re
import subprocess
import tempfile
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import cairo
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd

from common import COLS, ROOT, N
from khitai import BLACK
from make_brushes import CHAINS
from make_canvas import HEIGHT, R, TOP, canvas_y, clean_tile, tile_y
from mono_lines import lines, pieces, to_canvas

Image.MAX_IMAGE_PIXELS = None
SPRITES = ROOT / 'Wonderdraft/7thSea/sprites/symbols'
Q     = 8            # kinds of ground are worked out at 1/Q of the canvas
PAD   = 320          # px around a block that can reach into it
SIZE  = 1.25         # size of symbols at the equator, against the sprites

# measured on the pictures of the article
SEA, SHALLOW     = (117, 93, 51), (134, 107, 60)
LAND, LAND_DARK  = (180, 149, 90), (146, 104, 42)
INK              = (48, 35, 17)
DESERT, SNOW     = (212, 183, 124), (228, 216, 188)
ROAD, RIVER      = (242, 225, 184), (70, 52, 26)
RIVER_DEEP       = (88, 67, 35)
WHITE            = (231, 229, 223)
F     = 1            # scale of the canvas against NEAR; mono_world.py draws FAR with the same code
WOVEN = (5, 15.9, 6, 12)          # columns and rows where the white reaches the Woven Land
LAKES = [(10.4, 14.6, 8, 10.05), (12.6, 13.4, 7.5, 8.1)]    # and where lakes and a river lie at that border
GAP   = [(5948, 5250), (5848, 5312), (5748, 5387), (5648, 5445), (5548, 5487)]     # canvas px: that river where the tiles miss it
NORTH = (25.5, 34.2, 6, 10.3)     # columns and rows of the white north of Theah: mountains everywhere

# colours of the canvas → kind of ground
KINDS = {
    'mountain': [(177, 145, 105), (181, 154, 125), (169, 135, 97)],
    'peak':     [(155, 142, 128), (152, 133, 109), (138, 121, 102)],
    'bare':     [(255, 236, 199), (233, 207, 164), (222, 193, 149), (240, 218, 172)],
    'desert':   [(230, 204, 146), (232, 201, 140), (211, 178, 108), (216, 180, 106)],
    'salt':     [(200, 156, 108)],
    'plain':    [(195, 198, 140), (193, 182, 137), (171, 190, 157)],
    'light':    [(163, 185, 123), (157, 182, 118)],
    'dense':    [(45, 123, 75), (54, 130, 78), (39, 104, 64)],
    'snow':     [(247, 245, 240)],
}
NAMES = list(KINDS)


def stretch(y):
    """How much the canvas is enlarged at row y, against the equator."""
    return np.cosh((TOP - np.asarray(y, float)) / R)


# ---------------------------------------------------------------- what the canvas shows

def read_canvas(xcf, work):
    """Layer "land" → land mask (full size) and the kinds of ground (at 1/Q)."""
    if (work / 'kinds.npy').exists():
        return
    rc, png = work / 'gimprc', work / 'land.png'
    if not png.exists():
        rc.write_text('(tile-cache-size 6G)\n')
        code = f'''(let* ((image (car (gimp-file-load RUN-NONINTERACTIVE "{xcf}" "{xcf}"))))
          (file-png-save RUN-NONINTERACTIVE image (car (gimp-image-get-layer-by-name image "land"))
                         "{png}" "{png}" 0 1 0 0 0 0 0))'''
        subprocess.run(['gimp', '-n', '-i', '-d', '-f', '--gimprc', str(rc), '-b', code, '-b', '(gimp-quit 0)'],
                       stdin=subprocess.DEVNULL, capture_output=True)
        if not png.exists():
            raise SystemExit(f'GIMP could not read the layer "land" of {xcf}')
    a = np.asarray(Image.open(png))
    h, w = a.shape[:2]
    mask = np.lib.format.open_memmap(work / 'mask.npy', 'w+', bool, (h, w))
    hh, ww = -(-h // Q), w // Q
    small = np.zeros((hh, ww, 4), np.float32)
    for y in range(0, h, Q * 64):
        part = a[y:y + Q * 64]
        mask[y:y + Q * 64] = part[..., 3] > 238
        # ground only, without the brown outline
        good = (part[..., 3] == 255) & (part.max(-1, initial=0, where=np.array([1, 1, 1, 0], bool)) > 110)
        part = np.dstack([part[..., :3] * good[..., None], good]).astype(np.float32)
        part = np.pad(part, ((0, -len(part) % Q), (0, 0), (0, 0)))
        small[y // Q:y // Q + len(part) // Q] = part.reshape(-1, Q, ww, Q, 4).mean((1, 3))
    del a
    n = small[..., 3]
    near = nd.distance_transform_edt(n < .2, return_distances=False, return_indices=True)
    rgb  = (small[..., :3] / np.maximum(n, 1e-3)[..., None])[tuple(near)]
    rgb  = np.dstack([nd.gaussian_filter(rgb[..., i], .8) for i in range(3)])

    def feature(c):                      # the paper's grain changes brightness, not the hue
        c = np.asarray(c, np.float32)
        t = c.sum(-1, keepdims=True)
        return np.concatenate([c / t * 3 * 200, t / 3 * .55], -1)
    f = feature(rgb)
    best = np.stack([np.min([((f - feature(c)) ** 2).sum(-1) for c in KINDS[k]], 0) for k in NAMES])
    kind = best.argmin(0)
    np.save(work / 'kinds.npy', np.stack([nd.gaussian_filter((kind == i).astype(np.float32), 1.6)
                                          for i in range(len(NAMES))]).astype(np.float16))


def north(shape):
    """Where the white north of Theah lies, on the grid of the kinds of ground."""
    c0, c1, r0, r1 = NORTH
    y, x = (np.arange(n) * Q / F for n in shape)
    return ((y > canvas_y(r0) - 1) & (y < canvas_y(r1)))[:, None] & ((x > (c0 - FIRST) * N) & (x < (c1 - FIRST) * N))


def unmapped(work):
    """Where there is no map, 0...1 for the whole world at 1/Q of the NEAR canvas: the area
    left white on the first tiles, with an uneven edge and clear of land. Only in the
    west of the Woven Land it reaches the land, up to the river that closes the map there."""
    file = work / 'unmapped.npy'
    if file.exists():
        return np.load(file)
    k, rows = 32, range(6, 30)
    tile = lambda r, c, n: np.asarray(Image.open(clean_tile(r, c)).convert('RGB').resize((n, n), Image.BOX), np.float32)
    height = round(2 * np.arcsinh(np.tan(np.pi / 3)) * COLS * N / 2 / np.pi)
    # rows of a grid with n px per tile → rows of the canvas at 1/step
    bend = lambda m, n, step: m[((tile_y((np.arange(-(-height // step)) + .5) * step) - 6) * n).astype(int).clip(0, len(m) - 1)]

    world = bend(np.vstack([np.hstack([tile(r, c, k) for c in range(COLS)]) for r in rows]), k, k)
    grey  = np.ptp(world, axis=-1) < 45
    # in the west the land of the first tiles counts as what lies next to it
    blue  = world[..., 2] - world[..., 0] > 40
    c0, c1, r0, r1 = WOVEN
    y, x  = canvas_y(np.array([r0, r1])) / k, np.array([c0, c1]) * k
    west  = np.s_[max(int(y[0]), 0):int(y[1]), int(x[0]):int(x[1])]
    label, _ = nd.label(grey)
    main  = label == np.bincount(label[grey]).argmax()
    for box in LAKES:
        y, x = canvas_y(np.array(box[2:])) / k, np.array(box[:2]) * k
        blue[int(y[0]):int(y[1]), int(x[0]):int(x[1])] = False
    iy, ix = nd.distance_transform_edt(~(main | blue), return_distances=False, return_indices=True)
    grey[west] = main[iy, ix][west]

    grey  = nd.gaussian_filter(grey.astype(np.float32), 14, mode=('nearest', 'wrap')) > .5
    far   = nd.distance_transform_edt(grey) - nd.distance_transform_edt(~grey)
    mask  = np.load(work / 'mask.npy', mmap_mode='r')
    land  = np.zeros(grey.shape, bool)
    land[:, 6 * k:6 * k + mask.shape[1] // k] = np.stack([mask[v:v + k].any(0).reshape(-1, k).any(1)
                                                         for v in range(0, height, k)])
    free  = nd.distance_transform_edt(~land) - 1.3 * k
    gy, gx = tile_y((np.arange(len(grey)) + .5) * k), (np.arange(COLS * k) + .5) / k
    free  = free + 60 * np.interp(gx, (c1 - 1.4, c1), (1, 0)) * np.interp(gy, (r1, r1 + .8), (1, 0))[:, None]
    far   = np.minimum(far, free)
    rng   = np.random.default_rng(11)
    noise = sum(a * (lambda m: m / m.std())(nd.gaussian_filter(rng.standard_normal(grey.shape), s, mode=('nearest', 'wrap')))
                for s, a in ((3, .25), (9, .5), (25, .6)))
    t = ((far + noise * 9) / (.8 * k) + .5).clip(0, 1)
    t = (t * t * (3 - 2 * t)).astype(np.float32)
    fine = np.asarray(Image.fromarray(t).resize((COLS * N // Q, len(t) * k // Q), Image.BILINEAR))[:-(-height // Q)].copy()

    # lakes and the river at the border stay water
    n = N // Q
    c0, c1, r0, r1 = 6, 16, 6, 13
    part  = np.vstack([np.hstack([tile(r, c, n) for c in range(c0, c1)]) for r in range(r0, r1)])
    part  = bend(part, n, Q)[:int(canvas_y(r1) / Q)]
    blue  = part[..., 2] - part[..., 0] > 30
    pale  = (np.ptp(part, axis=-1) < 22) & (part.min(-1) > 185)
    dull  = nd.binary_opening(pale, iterations=4)
    label, _ = nd.label(dull)
    main  = label == np.bincount(label[dull]).argmax()
    blue |= nd.binary_opening(pale & ~nd.binary_dilation(main, iterations=7))      # parts of the river are white there
    iy, ix = nd.distance_transform_edt(~(main | blue), return_distances=False, return_indices=True)
    out   = main[iy, ix] | (nd.distance_transform_edt(~blue) > 14)
    hold  = np.zeros(out.shape, bool)
    for box in LAKES:
        y, x = (canvas_y(np.array(box[2:])) / Q).astype(int), ((np.array(box[:2]) - c0) * n).astype(int)
        hold[y[0]:y[1], x[0]:x[1]] = ~out[y[0]:y[1], x[0]:x[1]]
    line  = Image.new('L', hold.shape[::-1])
    ImageDraw.Draw(line).line([(x / Q + (6 - c0) * n, y / Q) for x, y in GAP], fill=1, width=8, joint='curve')
    hold |= np.asarray(line) > 0
    water = ~np.asarray(mask[Q // 2:len(out) * Q:Q, (c0 - 6) * N + Q // 2:(c1 - 6) * N:Q])
    label, _ = nd.label(water)                                    # and so do lakes inland
    size  = np.bincount(label.ravel())
    hold |= nd.binary_dilation(water & (size[label] < 12000) & (size[label] > 80), iterations=2)
    label, _ = nd.label(water & ~hold)                            # and scraps of water far from the open sea
    size  = np.bincount(label.ravel())
    open_ = nd.distance_transform_edt(~(water & ~hold & (size[label] >= 12000)))
    hold |= nd.binary_dilation(water & ~hold & (size[label] < 12000) & (open_ > 25), iterations=2)
    at    = np.s_[:len(out), c0 * n:c1 * n]
    fine[at] *= 1 - nd.gaussian_filter(hold.astype(np.float32), 1.2)
    np.save(file, fine)
    return fine


# ---------------------------------------------------------------- symbols

def solid(im):
    """Sprite → ink, body (what the outline encloses), shade; all 0…1."""
    ink = np.asarray(im.getchannel('A'), np.float32) / 255
    ink = np.pad(ink, 10)
    h, w = ink.shape
    label, n = nd.label(nd.binary_dilation(ink > .3, iterations=3))
    main = label == 1 + np.argmax(np.bincount(label.ravel())[1:])
    rows = np.arange(h)[:, None]
    mark = main & (ink > .3)
    has  = mark.any(0)
    top  = np.where(has, mark.argmax(0), h)
    low  = np.where(has, h - 1 - mark[::-1].argmax(0), -1)
    xs   = np.nonzero(has)[0]
    cols = np.arange(w)
    top  = np.interp(cols, xs, top[xs], left=h, right=h)
    low  = nd.gaussian_filter1d(np.interp(cols, xs, low[xs], left=0, right=0), 3)
    body = ((rows >= top) & (rows <= np.maximum(low, top))).astype(np.float32)
    return ink, nd.gaussian_filter(body, .8)


@lru_cache(None)
def sprites(which):
    out = []
    for p in sorted((SPRITES / f'7thSea_Widman_{which}').glob('*.png')):
        n = int(re.search(r'_(\d+)$', p.stem)[1])
        im = Image.open(p).convert('RGBA')
        im = im.crop(im.getchannel('A').getbbox())
        if which == 'trees' and n <= 303 or which == 'mountains' and n not in CHAINS and im.width > 60:
            out.append(im)
    return out


@lru_cache(4000)
def stamp(which, k, step, snow):
    """Coloured symbol, premultiplied RGBA 0…1, and its anchor (the middle of its foot)."""
    scale = 2 ** (step / 6)
    ink, body = solid(sprites(which)[k])
    h, w = ink.shape
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    margin = int(10 * scale)
    grow = lambda a: np.asarray(Image.fromarray(a).resize(size, Image.BICUBIC)).clip(0, 1)
    ink, body = np.pad(grow(ink), margin), np.pad(grow(body), margin)
    h, w = ink.shape
    out = np.zeros((h, w, 4), np.float32)

    def lay(colour, alpha):
        nonlocal out
        alpha = alpha[..., None]
        out = out * (1 - alpha) + alpha * np.array([*(v / 255 for v in colour), 1], np.float32)
    if which == 'mountains':
        # light comes from the right: the hatched side is dark and throws a shadow to the left
        down  = (np.arange(h)[:, None] - margin) / (h - 2 * margin)
        shadow = nd.gaussian_filter(nd.shift(body * (down > .35), (4 * scale, -9 * scale), order=1), 5 * scale)
        lay((52, 37, 15), .5 * shadow)
        dark  = nd.gaussian_filter(ink, 3.2 * scale)
        dark  = (dark / max(np.percentile(dark[body > .5], 92), .05)).clip(0, 1) ** 1.3 * body
        foot  = np.interp(down, (.62, 1.02), (1, 0))           # the foot melts into the ground
        light = nd.gaussian_filter(body, 1.2 * scale) * body
        if snow:
            lay((250, 248, 242), .97 * light * np.sqrt(foot))
            lay((120, 104, 82), .50 * dark * foot)
        else:
            lay((217, 193, 141), .82 * light * foot)
            lay((92, 66, 31), .62 * dark * foot)
    else:
        down  = (np.arange(h)[:, None] - margin) / (h - 2 * margin)
        lay((58, 43, 18), (nd.gaussian_filter(ink * (down > .62), 3 * scale) * .9).clip(0, .5))
        crown = nd.binary_fill_holes(nd.binary_closing(ink * (down < .68) > .25, iterations=max(2, round(3 * scale))))
        crown = nd.gaussian_filter(crown.astype(np.float32), .6 * scale)
        lay((112, 91, 44), .92 * crown)
        xs   = np.nonzero(crown.max(0) > .5)[0]
        glow = np.interp(np.arange(w), (xs[0] + .35 * np.ptp(xs), xs[-1]), (0, 1)) * crown
        lay((183, 157, 96), .6 * glow)
    lay(INK, ink * .92)
    return out, (h - margin - 10 * scale, w / 2)


def rows_of(first, last, dy, dx, rng):
    """Slightly irregular rows of points; steps grow with the stretch of the canvas."""
    y = first
    while y < last:
        s = float(stretch(y))
        x = np.arange(rng.uniform(0, dx * s), WIDTH, dx * s)
        yield (np.c_[x + rng.uniform(-.3, .3, len(x)) * dx * s,
                     y + rng.uniform(-.32, .32, len(x)) * dy * s], s)
        y += dy * s


def plant(work, curves):
    """Positions of all symbols: arrays of (x, y, sprite, step, snow), sorted from north to south."""
    rng   = np.random.default_rng(1668)
    kinds = np.load(work / 'kinds.npy').astype(np.float32)
    mask  = np.load(work / 'mask.npy', mmap_mode='r')
    h, w  = kinds.shape[1:]
    land  = np.stack([np.add.reduceat(mask[y:y + Q].sum(0, dtype=np.int32), np.arange(0, WIDTH, Q)) for y in range(0, HEIGHT, Q)]) \
        > .5 * Q * Q
    shore = nd.distance_transform_edt(land) * Q
    free  = {}
    for name in ('rivers', 'roads'):
        line = np.ones((h, w), bool)
        for c in curves[name]:
            p = (c / Q).astype(int)
            p = p[(p >= 0).all(1) & (p[:, 0] < w) & (p[:, 1] < h)]
            line[p[:, 1], p[:, 0]] = False
        free[name] = nd.distance_transform_edt(line) * Q
    of = lambda *names: sum(kinds[NAMES.index(n)] for n in names)
    at = lambda m, x, y: m[(y / Q).astype(int).clip(0, h - 1), (x / Q).astype(int).clip(0, w - 1)]
    high, peak = of('mountain', 'peak'), of('peak')
    (bx0, by0), (bx1, by1) = to_canvas(np.array([BLACK[:2], BLACK[2:]], float), FIRST) * F
    high[int(by0 / Q) - 4:int(by1 / Q) + 4, int(bx0 / Q) - 4:int(bx1 / Q) + 4] = 0      # the Black Desert is flat
    snow = of('snow')
    size = lambda s: np.round(np.log2(s) * 6).astype(int)

    # a mountain range on the canvas is a patchwork of brown blots: close the gaps between them
    range_ = nd.gaussian_filter(high, 3.5)
    snowy  = nd.gaussian_filter(snow, 10) > .08
    white  = north((h, w)) & (nd.gaussian_filter(snow, 3) > .25)
    range_ = np.where(white, 1, range_)
    taken  = np.zeros((h, w), bool)
    blank  = field(WHITES[1], F, np.arange(h), np.arange(w) + FIRST * N * F / Q)
    rim    = nd.distance_transform_edt(~((blank > .3) & ~land)) * Q      # distance to white paper at the end of land
    hills  = []
    widths = np.array([im.width for im in sprites('mountains')])
    for p, s in rows_of(60, HEIGHT - 20, 47 * SIZE / 1.25 * 1.12, 92 * SIZE / 1.25 * 1.12, rng):
        x, y  = p.T
        big   = np.where(at(peak, x, y) > .35, 1.15, .95) * rng.uniform(.88, 1.14, len(x))
        k     = rng.integers(0, len(widths), len(x))
        half  = widths[k] * SIZE * s * big / 2
        ok    = (at(range_, x, y) > rng.uniform(.15, .34, len(x))) & (x > 0) & (x < WIDTH) & (y < HEIGHT)
        ok   &= (at(shore, x, y) > .55 * half) & (at(shore, x - half * .8, y) > 8) & (at(shore, x + half * .8, y) > 8)
        ok   &= (at(free['rivers'], x, y) > .22 * half) & (at(free['roads'], x, y) > .42 * half)
        ok   &= at(land, x, y - 40 * s) & (at(rim, x, y) > 45 * s) & (at(rim, x, y - 40 * s) > 20 * s)
        hills += list(zip(x[ok], y[ok], k[ok], size(SIZE * s * big[ok]), at(snowy, x, y)[ok]))
        for x_, y_, r in zip(x[ok], y[ok], half[ok]):
            taken[max(int((y_ - r * .75) / Q), 0):int((y_ + 10 * s) / Q) + 1,
                  max(int((x_ - r) / Q), 0):int((x_ + r) / Q) + 1] = True

    dense, light, plain = of('dense'), of('light'), of('plain', 'bare')
    clump = nd.gaussian_filter(rng.standard_normal((h, w)).astype(np.float32), 9)
    clump /= clump.std()
    trees = []
    number = len(sprites('trees'))
    for p, s in rows_of(40, HEIGHT - 10, 26 * SIZE / 1.25, 37 * SIZE / 1.25, rng):
        x, y = p.T
        c    = at(clump, x, y)
        want = np.maximum.reduce([np.interp(at(dense, x, y), (.3, .6), (0, .97)),
                                  (at(light, x, y) > .5) * np.interp(c, (.55, 1.1), (.015, .85)),
                                  (at(plain, x, y) > .6) * np.interp(c, (2., 2.6), (.002, .5))])
        ok   = (rng.random(len(x)) < want) & (x > 0) & (x < WIDTH) & (y < HEIGHT) & ~at(taken, x, y)
        ok  &= (at(shore, x, y) > 22 * s) & (at(shore, x, y - 25 * s) > 8)
        ok  &= (at(free['rivers'], x, y) > 19 * s) & (at(free['roads'], x, y) > 22 * s)
        ok  &= (at(rim, x, y) > 50 * s) & (at(rim, x, y - 30 * s) > 35 * s)
        ok  &= ~at(snowy, x, y) | (at(dense, x, y) > .4)
        n    = ok.sum()
        trees += list(zip(x[ok], y[ok], rng.integers(0, number, n),
                          size(SIZE * s * rng.uniform(.88, 1.12, n)), np.zeros(n)))
    print(f'{len(hills)} mountains, {len(trees)} trees', flush=True)
    return {'mountains': np.array(sorted(hills, key=lambda t: t[1]), float).reshape(-1, 5),
            'trees': np.array(sorted(trees, key=lambda t: t[1]), float).reshape(-1, 5)}


# ---------------------------------------------------------------- painting

def periodic(n, sigma, rng, power=2):
    k = np.fft.fftfreq(n)[:, None] ** 2 + np.fft.fftfreq(n)[None] ** 2
    a = np.fft.ifft2(np.fft.fft2(rng.standard_normal((n, n))) * np.exp(-k * (sigma * np.pi) ** 2 * power)).real
    return (a / a.std()).astype(np.float32)


def prepare(work, lined, first=6, shortest=0):
    global MASK, KIND, WIDTH, FIRST, CURVES, SYMBOLS, GRAINS, CLOUD, WHITES
    MASK = np.load(work / 'mask.npy', mmap_mode='r')
    WIDTH, FIRST = MASK.shape[1], first
    KIND = np.load(work / 'kinds.npy').astype(np.float32)
    # ground between mountains in the snow is white as well
    i, high = NAMES.index('snow'), KIND[NAMES.index('mountain')] + KIND[NAMES.index('peak')]
    KIND[i] += high * np.interp(nd.gaussian_filter(KIND[i], 10), (.06, .22), (0, 1)).astype(np.float32)
    # and in the north it thins out to the east instead of ending at a line
    wide = nd.gaussian_filter(KIND[i], (6, 34))
    KIND[i] = np.maximum(KIND[i], north(KIND[i].shape) * np.interp(wide, (.12, .6), (0, 1)) ** 1.2)
    for k in ('desert', 'salt', 'snow', 'dense'):
        i = NAMES.index(k)
        KIND[i] = nd.gaussian_filter(KIND[i], 4 if k != 'snow' else 2.5)

    # rivers and roads; what runs along the coast is the coast of another map
    small = MASK[::Q, ::Q]
    edge  = np.minimum(nd.distance_transform_edt(small), 40) * Q
    CURVES = {}
    for name, curves in lined.items():
        out = []
        for c in curves:
            c = to_canvas(c, FIRST) * F
            c = c[(c[:, 1] > 0) & (c[:, 1] < HEIGHT) & (c[:, 0] > 0) & (c[:, 0] < WIDTH)]
            if len(c) < 5:
                continue
            iy, ix = (c[:, 1] / Q).astype(int).clip(0, small.shape[0] - 1), (c[:, 0] / Q).astype(int).clip(0, small.shape[1] - 1)
            by = edge[iy, ix] < 26 * stretch(c[:, 1])
            label, n = nd.label(by)
            run = np.r_[0, np.hypot(*np.diff(c, axis=0).T)]
            along = np.r_[False, nd.sum(run, label, range(1, n + 1)) > 170][label] if n else by
            out += pieces(c, ~along)
        CURVES[name] = [c for c in out if np.hypot(*np.diff(c, axis=0).T).sum() >= shortest]
    rng = np.random.default_rng(7)
    # tiles of noise whose sizes have no common measure, so that the paper never repeats
    GRAINS = [(periodic(1381, .9, rng), 3.4), (periodic(1777, 3, rng), 3.2), (periodic(1543, 11, rng), 2.4),
              (periodic(1999, 45, rng), 1.9)]
    fold = np.abs(periodic(1867, 22, rng))
    GRAINS.append((-np.clip(1 - fold / .035, 0, 1) * (periodic(1867, 60, rng) > .5), 5.))     # creases
    h, w  = -(-HEIGHT // 64), -(-WIDTH // 64)
    noise = sum(a * (lambda m: m / m.std())(nd.gaussian_filter(rng.standard_normal((h, w)), s))
                for s, a in ((4, .5), (12, .8), (45, .9)))
    CLOUD = (noise / noise.std()).astype(np.float32)
    noise = sum(a * (lambda m: m / m.std())(nd.gaussian_filter(rng.standard_normal((h, round(COLS * N * F / 64))), s,
                                                               mode=('nearest', 'wrap')))
                for s, a in ((4, .5), (12, .8), (45, .9)))
    WHITES = (noise / noise.std()).astype(np.float32), unmapped(work)
    SYMBOLS = plant(work, CURVES)


def field(m, scale, y, x):
    return nd.map_coordinates(m, np.meshgrid((y + .5) / scale - .5, (x + .5) / scale - .5, indexing='ij'),
                              order=1, mode='nearest')


def paper(y, x):
    """White paper at canvas rows y and columns x, which may lie outside the canvas."""
    around, fade = round(COLS * N * F), 700
    end   = around - FIRST * N * F                                    # the world closes here
    x     = np.where(x >= end, x - around, x)
    turn  = np.interp(x, (end - fade, end), (0, np.pi / 2))[None, :, None]
    here, there = (sum(g[np.ix_(y % len(g), v % len(g))] * a for g, a in GRAINS)[..., None]
                   for v in (x, x - around))
    grain = here * np.cos(turn) + there * np.sin(turn) if turn.any() else here
    cloud = nd.map_coordinates(WHITES[0], np.meshgrid((y + .5) / 64 - .5, (x + FIRST * N * F + .5) / 64 - .5, indexing='ij'),
                               order=1, mode='grid-wrap')[..., None]
    return np.array(WHITE, np.float32) * (1 + (grain * .62 + cloud * 1.7) / 100)


def draw(curves, y0, x0, h, w, wide, colour, alpha):
    """Curves as premultiplied RGBA 0…1; the width grows with the stretch."""
    surface = cairo.ImageSurface(cairo.FORMAT_A8, w, h)
    ctx = cairo.Context(surface)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    ctx.set_line_width(wide * float(stretch(y0 + h / 2)))
    for c in curves:
        ctx.move_to(*(c[0] - (x0, y0)))
        for p in c[1:]:
            ctx.line_to(*(p - (x0, y0)))
        ctx.stroke()
    surface.flush()
    a = np.ndarray((h, surface.get_stride()), np.uint8, surface.get_data())[:, :w] / np.float32(255)
    a = nd.gaussian_filter(a, .9)[..., None] * alpha
    return a * np.array([*(v / 255 for v in colour), 1], np.float32)


def over(below, above):
    return below * (1 - above[..., 3:]) + above


def finish(a):
    """Premultiplied float RGBA → straight uint8, or None if empty."""
    if a[..., 3].max() < 1 / 255:
        return None
    rgb = a[..., :3] / np.maximum(a[..., 3:], 1e-6)
    out = (np.dstack([rgb, a[..., 3]]) * 255).round().clip(0, 255).astype(np.uint8)
    out[out[..., 3] == 0] = 0
    return out


def block(job):
    y0, x0, h, w = job
    ya, yb, xa, xb = max(y0 - PAD, 0), min(y0 + h + PAD, HEIGHT), max(x0 - PAD, 0), min(x0 + w + PAD, WIDTH)
    cut = np.s_[y0 - ya:y0 - ya + h, x0 - xa:x0 - xa + w]
    y, x = np.arange(y0, y0 + h), np.arange(x0, x0 + w)
    s = stretch(y + .5)[:, None, None]

    grain = sum(g[np.ix_(y % len(g), x % len(g))] * a for g, a in GRAINS)[..., None]
    cloud = field(CLOUD, 64, y, x)[..., None]
    out = {'background': (np.array(SEA, np.float32) * (1 + (grain + cloud * 2) / 100)).clip(0, 255).astype(np.uint8)}

    blank = field(WHITES[1], Q * F, y, x + FIRST * N * F)[..., None]
    if blank.max() > 1 / 255:
        out['unmapped'] = finish(np.dstack([(paper(y, x) / 255).clip(0, 1) * blank, blank]).astype(np.float32))

    L = np.asarray(MASK[ya:yb, xa:xb])
    if not L.any():
        return job, out
    if L.all():
        inside, outside = np.full((h, w, 1), 999.), np.zeros((h, w, 1))
    else:
        inside, outside = (nd.distance_transform_edt(m)[cut][..., None] for m in (L, ~L))
    m = nd.gaussian_filter(L[max(y0 - ya - 8, 0):, max(x0 - xa - 8, 0):][:h + 16, :w + 16].astype(np.float32), .8)
    m = m[min(y0 - ya, 8):, min(x0 - xa, 8):][:h, :w, None]

    # where land ends in white paper there is no coast: it fades away
    fade = 1
    around = WHITES[1][int(ya / Q / F):int(yb / Q / F) + 2, int((xa / F + FIRST * N) / Q):int((xb / F + FIRST * N) / Q) + 2]
    if around.max() > .3:
        there = field(WHITES[1], Q * F, np.arange(ya, yb), np.arange(xa, xb) + FIRST * N * F) > .3
        there &= ~L
        if there.any():
            gap  = nd.distance_transform_edt(~there)[cut][..., None]
            fade = (gap / (75 * s * (1 + .3 * cloud.clip(-2, 2)))).clip(0, 1)
            fade = (fade * fade * (3 - 2 * fade)).astype(np.float32)

    # lighter water along the coast, uneven like a wash of paint
    reach = 95 * s * (1 + .25 * cloud.clip(-2, 2))
    wash  = np.clip(1 - outside / reach, 0, 1) ** 1.4 * .85
    wash = np.where(inside > 4, 0, wash) * np.array([*(v / 255 for v in SHALLOW), 1], np.float32)
    # but wide rivers, with land all around, are dark
    sigma = 52 * float(stretch(y0 + h / 2))
    among = nd.gaussian_filter(L[::4, ::4].astype(np.float32), sigma / 4, truncate=min(3, (PAD - 8) / sigma))
    among = field(among, 4, np.arange(y0 - ya, y0 - ya + h), np.arange(x0 - xa, x0 - xa + w))[..., None]
    river = np.where(inside > 4, 0, np.interp(among, (.52, .74), (0, .8))).astype(np.float32)
    wash  = over(wash * (1 - river), river * np.array([*(v / 255 for v in RIVER_DEEP), 1], np.float32))
    out['shallows'] = finish(wash)

    # parchment
    kind = {k: field(KIND[NAMES.index(k)], Q, y, x)[..., None] for k in ('desert', 'salt', 'snow', 'dense')}
    t    = (.32 + .27 * cloud).clip(0, 1)
    rgb  = np.array(LAND) * (1 - t) + np.array(LAND_DARK) * t
    sand = (kind['desert'] * .85 + kind['salt'] * .7).clip(0, .85)
    rgb  = rgb * (1 - sand) + np.array(DESERT) * sand
    ice  = kind['snow'].clip(0, 1) * .8
    rgb  = rgb * (1 - ice) + np.array(SNOW) * ice
    rgb  = rgb * (1 - .10 * kind['dense'])
    (bx0, by0), (bx1, by1) = to_canvas(np.array([BLACK[:2], BLACK[2:]], float), FIRST) * F
    if bx0 - 200 < x0 + w and bx1 + 200 > x0 and by0 - 200 < y0 + h and by1 + 200 > y0:
        box  = ((x[None] > bx0 - 60) & (x[None] < bx1 + 60) & (y[:, None] > by0 - 60) & (y[:, None] < by1 + 60))
        dark = field(KIND[NAMES.index('peak')] + KIND[NAMES.index('mountain')], Q, y, x) * box
        rgb  = rgb * (1 - dark[..., None] * .5)
    rgb  = rgb * (1 + grain / 100)
    rgb *= 1 - .16 * np.exp(-inside / (16 * s))                # ink soaked into the edge
    line = np.exp(-((inside - outside - 1) / (2.5 * s)) ** 2) * .88
    soft = np.exp(-np.abs(inside - outside) / (6 * s)) * .28     # with a little blur, as in the article
    ink  = 1 - (1 - line) * (1 - soft)
    earth = np.dstack([rgb / 255 * m, m])
    earth = over(earth.astype(np.float32), (ink * np.array([*(v / 255 for v in INK), 1])).astype(np.float32))
    out['land'] = finish(earth * fade)
    m = m * fade

    # rivers and roads, only on land
    reach = lambda c: c[:, 0].max() > x0 - 30 and c[:, 0].min() < x0 + w + 30 and c[:, 1].max() > y0 - 30 and c[:, 1].min() < y0 + h + 30
    found = {k: [c for c in v if reach(c)] for k, v in CURVES.items()}
    if found['rivers']:
        out['rivers'] = finish(draw(found['rivers'], y0, x0, h, w, 4.8, RIVER, .85) * m)
    if found['roads']:
        a = draw(found['roads'], y0, x0, h, w, 9.5, (88, 63, 30), .6)
        out['roads'] = finish(over(a, draw(found['roads'], y0, x0, h, w, 5.6, ROAD, .95)) * m)

    for name in ('trees', 'mountains'):
        a = SYMBOLS[name]
        a = a[(a[:, 1] > y0 - 40) & (a[:, 1] < y0 + h + PAD) & (a[:, 0] > x0 - PAD) & (a[:, 0] < x0 + w + PAD)]
        page = np.zeros((h, w, 4), np.float32)
        for px, py, k, step, snow in a:
            im, (ay, ax) = stamp(name, int(k), int(step), bool(snow))
            top, left = round(py - ay) - y0, round(px - ax) - x0
            t0, l0 = max(top, 0), max(left, 0)
            t1, l1 = min(top + im.shape[0], h), min(left + im.shape[1], w)
            if t0 < t1 and l0 < l1:
                page[t0:t1, l0:l1] = over(page[t0:t1, l0:l1], im[t0 - top:t1 - top, l0 - left:l1 - left])
        out[name] = finish(page)
    return job, out


LAYERS = ['background', 'shallows', 'unmapped', 'land', 'rivers', 'roads', 'trees', 'mountains']


def paint(first, last, y0, y1, folder):
    """Render columns first…last, canvas rows y0…y1, into arrays on disk."""
    w = (last - first + 1) * N
    pages = {k: np.lib.format.open_memmap(f'{folder}/{i}.npy', 'w+', np.uint8, (y1 - y0, w, 4 if i else 3))
             for i, k in enumerate(LAYERS)}
    jobs = [(y, (c - FIRST) * N, min(N, y1 - y), N) for y in range(y0, y1, N) for c in range(first, last + 1)]
    with Pool(12) as p:
        for k, ((y, x, h, w_), out) in enumerate(p.imap_unordered(block, jobs), 1):
            at = np.s_[y - y0:y - y0 + h, x - (first - FIRST) * N:x - (first - FIRST) * N + w_]
            for name, part in out.items():
                if part is not None:
                    pages[name][at] = part
            if k % 200 == 0 or k == len(jobs):
                print(f'  {k}/{len(jobs)}', flush=True)
    return pages


SCRIPT = '''
(let* ((image (car (gimp-file-load RUN-NONINTERACTIVE "{tmp}/0.png" "0")))
       (w (car (gimp-image-width image))) (h (car (gimp-image-height image)))
       (bg (car (gimp-image-get-active-layer image)))
       (add (lambda (name)
              (let ((l (car (gimp-layer-new image w h RGBA-IMAGE name 100 LAYER-MODE-NORMAL))))
                (gimp-image-insert-layer image l 0 0)
                (gimp-drawable-fill l FILL-TRANSPARENT)))))
  (gimp-image-undo-disable image)
  (gimp-item-set-name bg "background")
  (for-each (lambda (s)
      (let ((l (car (gimp-file-load-layer RUN-NONINTERACTIVE image (string-append "{tmp}/" (car s) ".png")))))
        (gimp-image-insert-layer image l 0 0)
        (gimp-item-set-name l (cadr s))))
    '({layers}))
  (add "graphics") (add "labels")
  (for-each (lambda (n)
      (let ((l (car (gimp-image-get-layer-by-name image n))))
        (gimp-item-set-lock-content l TRUE)
        (gimp-item-set-lock-position l TRUE)))
    '("background" "shallows" "unmapped" "land"))
  (gimp-image-set-active-layer image (car (gimp-image-get-layer-by-name image "graphics")))
  (gimp-image-attach-parasite image (list "near-first-col" 1 "{first}"))
  (gimp-xcf-save 0 image bg "{xcf}" "{xcf}"))
'''


def assemble(tmp, out, first):
    """Pictures <tmp>/<i>.png, one for each of LAYERS → canvas."""
    out.parent.mkdir(parents=True, exist_ok=True)
    part, rc = out.with_name(out.stem + '.part.xcf'), Path(tmp) / 'gimprc'
    rc.write_text('(tile-cache-size 10G)\n')
    names = ' '.join(f'("{i}" "{n}")' for i, n in enumerate(LAYERS) if i)
    try:
        run = subprocess.run(['gimp', '-n', '-i', '-d', '-f', '--gimprc', str(rc),
                              '-b', SCRIPT.format(tmp=tmp, xcf=part, first=first, layers=names),
                              '-b', '(gimp-quit 0)'],
                             stdin=subprocess.DEVNULL, capture_output=True, text=True)
        if not part.exists():
            raise SystemExit('GIMP failed:\n' + (run.stdout + run.stderr)[-1500:])
        part.replace(out)
    finally:
        part.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('source', type=Path, nargs='?', default=ROOT / 'canvas' / 'near_khitai.xcf')
    ap.add_argument('--out', type=Path, default=ROOT / 'canvas' / 'monochrome.xcf')
    ap.add_argument('--force', action='store_true', help='overwrite an existing canvas')
    ap.add_argument('--work', type=Path, help='folder for what was read from the canvas')
    ap.add_argument('--preview', nargs=4, metavar=('COL', 'ROW', 'COUNT', 'PNG'),
                    help='only save a picture of COUNT x COUNT tiles')
    a = ap.parse_args()
    out = a.out.resolve()
    if not a.preview and out.exists() and not a.force:
        ap.error(f'{out} exists and may hold your drawings; use --force to overwrite it')

    with tempfile.TemporaryDirectory() as tmp:
        work = a.work or Path(tmp) / 'work'
        work.mkdir(parents=True, exist_ok=True)
        read_canvas(a.source.resolve(), work)
        if not (work / 'lines.npy').exists():
            np.save(work / 'lines.npy', np.array([lines()[0]], object), allow_pickle=True)
        prepare(work, np.load(work / 'lines.npy', allow_pickle=True)[0])
        if a.preview:
            c, r, n = map(int, a.preview[:3])
            y0, y1 = (int(v) for v in np.clip(canvas_y(np.array([r, r + n])), 0, HEIGHT))
            pages = paint(c, c + n - 1, y0, y1, tmp)
            im = Image.fromarray(np.asarray(pages['background'])).convert('RGBA')
            for name in LAYERS[1:]:
                im.alpha_composite(Image.fromarray(np.asarray(pages[name])))
            im.convert('RGB').save(a.preview[3])
            return
        pages = paint(FIRST, FIRST + WIDTH // N - 1, 0, HEIGHT, tmp)
        for i, name in enumerate(LAYERS):
            print('saving layer', name, flush=True)
            Image.fromarray(np.asarray(pages[name])).save(f'{tmp}/{i}.png', compress_level=1)
            del pages[name]
            Path(f'{tmp}/{i}.npy').unlink()

        assemble(tmp, out, FIRST)
    print(f'{out}  {out.stat().st_size / 2**30:.2f} GB')


if __name__ == '__main__':
    main()
