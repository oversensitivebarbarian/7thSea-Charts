#!/usr/bin/env python3
"""
Rivers and roads for make_monochrome.py, read from RESOURCES/AGA60001MAP.png and,
in Théah, from the finer "7th Sea - Map of Théah.jpg".

Thin lines are picked by colour, names and symbols are thrown out, short gaps are
bridged, and what is left becomes smooth curves in px of the NEAR canvas.

Usage: python3 scripts/mono_lines.py preview.png     # AGA with the lines found
"""
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree

from common import COLS, ROOT, ROWS, N
from make_aga_canvas import SCALE, SHIFT, TERRA
from make_canvas import canvas_y
from theah import BOXES, EAST, Theah, source

Image.MAX_IMAGE_PIXELS = None
AROUND = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
EIGHT  = np.ones((3, 3), bool)
# marshes are drawn with blue dashes, and two big names look like rivers: x0, y0, x1, y1
NOT_RIVERS = [(7560, 1470, 7790, 1720), (6770, 1500, 7030, 1730), (5185, 1196, 5640, 1246), (3890, 1680, 4125, 1740),
              (4930, 2235, 5060, 2285), (4730, 2490, 4810, 2530), (7870, 1150, 8100, 1330),
              (5090, 938, 5275, 988), (4485, 1195, 4645, 1245), (6855, 1175, 6935, 1245), (4530, 2370, 4650, 2465),
              (4740, 2430, 4865, 2515), (4680, 2245, 4740, 2280), (6930, 1080, 7000, 1130)]
SCRIBBLE = (1500, 0, 2500, 420)          # red marks and the lines by them in the far north


def components(mask, keep):
    """Components for which keep(size, height, width) holds."""
    label, n = nd.label(mask, EIGHT)
    if not n:
        return mask
    size = np.bincount(label.ravel())[1:]
    box  = nd.find_objects(label)
    h = np.array([b[0].stop - b[0].start for b in box])
    w = np.array([b[1].stop - b[1].start for b in box])
    return np.r_[False, keep(size, h, w)][label]


def thin(mask):
    """Skeleton one px wide (Zhang and Suen)."""
    a = np.pad(mask, 1).astype(np.uint8)
    while True:
        gone = 0
        for step in (0, 1):
            ys, xs = np.nonzero(a)
            p = [a[ys + dy, xs + dx] for dy, dx in
                 ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))]
            count = sum(q.astype(int) for q in p)
            turns = sum(((p[i] == 0) & (p[(i + 1) % 8] == 1)).astype(int) for i in range(8))
            if step == 0:
                side = (p[0] & p[2] & p[4] | p[2] & p[4] & p[6]) == 0
            else:
                side = (p[0] & p[2] & p[6] | p[0] & p[4] & p[6]) == 0
            out = (count >= 2) & (count <= 6) & (turns == 1) & side
            a[ys[out], xs[out]] = 0
            gone += out.sum()
        if not gone:
            return a[1:-1, 1:-1].astype(bool)


def trace(mask, spur):
    """Curves (x, y) along the skeleton of the mask; side twigs shorter than spur px are left out."""
    px = set(zip(*np.nonzero(thin(mask))))

    def near(p):                         # a diagonal step counts only where there is no way around the corner
        y, x = p
        return [(y + dy, x + dx) for dy, dx in AROUND if (y + dy, x + dx) in px
                and not (dy and dx and ((y, x + dx) in px or (y + dy, x) in px))]
    degree = {p: len(near(p)) for p in px}
    nodes  = {p for p, d in degree.items() if d != 2}
    used, curves = set(), []

    def walk(a, b):
        path = [a, b]
        while path[-1] not in nodes:
            nxt = [q for q in near(path[-1]) if q != path[-2] and q not in path[-4:]]
            if not nxt:
                break
            path.append(nxt[0])
            if path[-1] == path[0]:
                break
        return path
    for a in nodes:
        for b in near(a):
            if (a, b) in used:
                continue
            path = walk(a, b)
            used |= {(path[0], path[1]), (path[-1], path[-2])}
            ends = (degree[path[0]] == 1) + (degree[path[-1]] == 1)
            if len(path) >= 3 and not (ends == 1 and len(path) < spur):
                curves.append(np.array(path, float)[:, ::-1])
    return curves


def join(curves, gap, shore=None):
    """Join curves whose ends face each other within gap px; lead ends near water (shore: distance) to it."""
    curves = [c for c in curves if len(c) >= 6]
    while len(curves) > 1:
        ends = np.array([e for c in curves for e in (c[0], c[-1])])
        away = np.array([d for c in curves for d in (c[0] - c[min(7, len(c) - 1)],
                                                     c[-1] - c[-min(8, len(c))])])
        away /= np.maximum(np.hypot(*away.T), 1e-6)[:, None]
        found = []
        for i, j in cKDTree(ends).query_pairs(gap):
            if i // 2 == j // 2:
                continue
            v = ends[j] - ends[i]
            d = np.hypot(*v)
            v = v / max(d, 1e-6)
            least = .45 if d < 16 else .72
            if d < 2.5 or (away[i] @ v > least and away[j] @ -v > least):
                found.append((d, i, j))
        taken, gone = set(), set()
        for d, i, j in sorted(found):
            a, b = i // 2, j // 2
            if {a, b} & taken:
                continue
            taken |= {a, b}
            first  = curves[a] if i % 2 else curves[a][::-1]
            second = curves[b] if j % 2 == 0 else curves[b][::-1]
            steps  = np.linspace(0, 1, max(int(d), 2) + 1)[1:-1, None]
            curves[a] = np.vstack([first, first[-1] * (1 - steps) + second[0] * steps, second])
            gone.add(b)
        if not gone:
            break
        curves = [c for k, c in enumerate(curves) if k not in gone]
    if shore is not None:
        dist, (iy, ix) = shore
        for k, c in enumerate(curves):
            for end in (0, -1):
                x, y = c[end].astype(int)
                if 0 < dist[y, x] <= 11:
                    to = np.array([ix[y, x], iy[y, x]], float)
                    c  = np.vstack([to, c]) if end == 0 else np.vstack([c, to])
            curves[k] = c
    return curves


def smooth(c, sigma):
    """Evenly spaced and rounded curve; the ends stay in place."""
    s = np.r_[0, np.hypot(*np.diff(c, axis=0).T).cumsum()]
    t = np.linspace(0, s[-1], max(int(s[-1]), 4) + 1)
    c = np.c_[np.interp(t, s, c[:, 0]), np.interp(t, s, c[:, 1])]
    out = nd.gaussian_filter1d(np.r_[2 * c[:1] - c[40:0:-1], c, 2 * c[-1:] - c[-2:-42:-1]], sigma, axis=0)
    k = min(40, len(c) - 1)
    return out[k:k + len(c)][::3]


def unloop(c, most):
    """Cut out small loops, left by signs of towns, up to most points long."""
    while True:
        pairs = cKDTree(c).query_pairs(1.6, output_type='ndarray')
        gap   = abs(pairs[:, 1] - pairs[:, 0])
        pairs = pairs[(gap >= 7) & (gap <= most)]
        if not len(pairs):
            return c
        i, j = np.sort(pairs[np.argmax(abs(pairs[:, 1] - pairs[:, 0]))])
        c = np.vstack([c[:i + 1], c[j:]])
        if len(c) < 6:
            return c


def length(c):
    return np.hypot(*np.diff(c, axis=0).T).sum()


def from_aga():
    rgb = np.asarray(Image.open(ROOT / 'RESOURCES/AGA60001MAP.png').convert('RGB'))
    h, w = rgb.shape[:2]
    white = (rgb > 245).all(-1)
    water = components(white, lambda size, *_: size > 60)
    away  = nd.distance_transform_edt(~water, return_indices=True)
    d = []
    for i in range(3):
        base = nd.median_filter(rgb[::2, ::2, i], 15).repeat(2, 0).repeat(2, 1)[:h, :w]
        d.append(rgb[..., i].astype(np.float32) - base)
    r, g, b = d
    # names have a glow, lighter than the ground, while roads are darker; capitals and temples are strong red
    red  = np.minimum(r - g, r - b)
    glow = (red > 14) & (r > 16)
    name = nd.uniform_filter(glow.astype(np.float32), (13, 27)) > .11
    name = components(name & ~water, lambda size, hh, ww: size > 250)
    strong = components(red > 52, lambda size, *_: size > 38)
    name |= nd.binary_dilation(nd.binary_closing(strong, np.ones((3, 13))), np.ones((7, 7))) | glow
    x0, y0, x1, y1 = SCRIBBLE
    out = {}
    for kind, tone, low, high in (('rivers', np.minimum(b - r, g - r), 8, 15), ('roads', np.minimum(r - g, r - b), 9, 16)):
        tone = nd.gaussian_filter(tone, .6)
        tone[away[0] < (6 if kind == 'rivers' else 4)] = 0
        tone[name] = 0
        for bx0, by0, bx1, by1 in NOT_RIVERS * (kind == 'rivers'):
            tone[by0:by1, bx0:bx1] = 0
        tone[y0:y1, x0:x1] *= ~nd.binary_dilation((rgb[y0:y1, x0:x1, 0] > 200) & (rgb[y0:y1, x0:x1, 1] < 60), iterations=25)
        # temples and gates are blobs, not lines
        blob = nd.binary_dilation(nd.binary_opening(tone > high, np.ones((4, 4))), iterations=5)
        if kind == 'roads':
            tone[components(tone > high, lambda size, hh, ww: (size > 60) & (hh < 32) & (ww < 32) & (size > .2 * hh * ww))] = 0
        else:
            tone[blob & (nd.uniform_filter((tone > high).astype(np.float32), 9) > .6)] = 0
        mask  = tone > low
        if kind == 'roads':              # dotted roads
            dots = components(mask, lambda size, *_: size >= 5)
            dots[:, :5750] = False
            mask |= nd.binary_closing(dots, nd.iterate_structure(nd.generate_binary_structure(2, 1), 4))
        label, _ = nd.label(mask, EIGHT)
        sure = np.bincount(label.ravel(), (tone > high).ravel()) >= 4
        sure[0] = False
        mask = sure[label]
        curves = join(trace(mask, 7), 16, away)
        curves = [unloop(c, 60) for c in join(curves, 40)]
        out[kind] = [c for c in curves if length(c) > (45 if kind == 'rivers' else 60)]
    return out, rgb


def from_theah():
    """The same from the map of Théah, in its own px."""
    rgb = source()
    r, g, b = (rgb[..., i].astype(np.int16) for i in range(3))
    lum = (r + g + b) / 3
    ink = (lum < 178) & (rgb.max(-1).astype(int) - rgb.min(-1) < 28)
    for x0, y0, x1, y1 in BOXES:
        ink[y0:y1, x0:x1] = False
    sea  = (r > 205) & (b > 215) & (b - r > 4) | (b > 215) & (b - r > 45)
    sea  = components(nd.binary_opening(sea, np.ones((4, 4))), lambda size, *_: size > 90)
    # thin blue lines turn grey on brown ground, and so does the outline of the coast
    ink &= ~nd.binary_dilation(b - r > 14, iterations=2) & ~nd.binary_dilation(sea, iterations=5)
    # symbols of mountains and bold lettering are thicker than roads
    thick = nd.binary_dilation(nd.binary_opening(ink, np.ones((7, 7))), iterations=4)
    # marshes are fields of short level dashes
    dashes  = components(nd.binary_opening((rgb.max(-1) < 200) & (b - r > -30), np.ones((1, 4))),
                         lambda size, hh, ww: (hh <= 6) & (ww <= 30))
    marsh = nd.uniform_filter(dashes.astype(np.float32), 61) > .07
    road  = components(ink & ~thick, lambda size, hh, ww: np.hypot(hh, ww) > 75) & ~(marsh & dashes)
    blue  = (b - r > 6) & (r > 60) & (r < 200)
    blue &= ~nd.binary_dilation(sea, iterations=4)
    river = components(blue, lambda size, hh, ww: np.hypot(hh, ww) > 50) & ~(marsh & dashes)
    away  = nd.distance_transform_edt(~sea, return_indices=True)
    out = {}
    for kind, mask in (('rivers', river), ('roads', road)):
        curves = join(trace(nd.binary_closing(mask, EIGHT), 14), 34, away if kind == 'rivers' else None)
        out[kind] = [c for c in (unloop(c, 110) for c in curves) if length(c) > 130]
    return out


def to_canvas(c, first):
    """AGA px → px of a canvas whose leftmost column is first."""
    x = ((c[:, 0] + .5) * SCALE[0] + SHIFT[0]) / TERRA[0] * COLS * N - first * N
    y = canvas_y(((c[:, 1] + .5) * SCALE[1] + SHIFT[1]) / TERRA[1] * ROWS)
    return np.c_[x, y].astype(np.float32)


def pieces(c, keep):
    """Parts of the curve where keep holds."""
    label, n = nd.label(keep)
    return [c[label == i] for i in range(1, n + 1) if (label == i).sum() > 4]


def tangled(c):
    """Scraps of lettering and symbols: short and coiled."""
    size = np.hypot(*(c.max(0) - c.min(0)))
    if size < 110 and length(c) < 1.015 * size:      # ruler-straight: the shadow of a name
        return True
    return size < 55 and length(c) > 1.45 * size


def lettering(c, blue):
    """Is this "river" grey rather than blue, like the names on orange ground?"""
    x, y = c.mean(0)
    if 4350 < x < 5560 and y < 820 or y > 3500 or length(c) > 900:
        return False                     # Ussura is tinted brown, and the far south of Ifri dark
    tone = blue[c[:, 1].astype(int).clip(0, len(blue) - 1), c[:, 0].astype(int).clip(0, blue.shape[1] - 1)]
    return np.median(tone) < 6 and (x > 5500 or length(c) < 90 or (tone > 0).mean() < .25)


def lines():
    """{'rivers': curves, 'roads': curves} in AGA px, Théah from its own map."""
    world, rgb = from_aga()
    blue = nd.maximum_filter(rgb[..., 2].astype(np.int16) - rgb[..., 0], 3)
    world['rivers'] = [c for c in world['rivers'] if not lettering(c, blue)]
    own  = from_theah()
    t    = Theah()
    gy, gx = np.mgrid[t.y0:t.y1 + 1:t.STEP * 3, t.x0:t.x1 + 1:t.STEP * 3]
    back = RBFInterpolator(t.grid[::3, ::3].reshape(-1, 2)[:gx.size], np.c_[gx.ravel(), gy.ravel()], neighbors=40)
    h, w = t.dist.shape

    def inside(c):                       # does the map of Théah rule here?
        at = ((c[:, 1] - t.y0) / t.STEP, (c[:, 0] - t.x0) / t.STEP)
        m  = [nd.map_coordinates(t.grid[..., i], at, order=1, cval=-1e4) for i in (0, 1)]
        return (m[0] > 30) & (m[1] > 30) & (m[0] < w - 30) & (m[1] < h - 30) & (c[:, 0] < sum(EAST) / 2)
    out = {}
    for kind in world:
        out[kind] = [p for c in world[kind] for c in [smooth(c, 2.2)] if not tangled(c) for p in pieces(c, ~inside(c))]
        for c in own[kind]:
            c = back(smooth(c, 5))
            out[kind] += pieces(c, inside(c))
    return out, rgb


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    found, rgb = lines()
    im = Image.fromarray((rgb // 2 + 127).astype(np.uint8))
    d  = ImageDraw.Draw(im)
    for kind, colour in (('rivers', (0, 60, 255)), ('roads', (230, 30, 0))):
        for c in found[kind]:
            d.line([tuple(p) for p in c], fill=colour, width=3)
        print(kind, len(found[kind]), round(sum(length(c) for c in found[kind])), 'px')
    im.save(sys.argv[1])
