#!/usr/bin/env python3
"""
Put cities and their names on a monochrome NEAR canvas, as layers "cities" and "cities_labels":

  python3 scripts/add_cities.py canvas/monochrome.xcf

scripts/cities.json has rows [name, map, x, y, capital], x and y in px of that map of
RESOURCES: theah, ifri, newworld, woven (1knations.png) or aga (AGA60001MAP). They are
carried over with the same bending as the coasts. Layers of these two names that
exist already are replaced; all others stay as they are.
Icons and names grow towards the poles, so on the globe they have one size everywhere.
"""
import json
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as nd
from scipy.interpolate import RBFInterpolator

from common import ROOT, N
from make_canvas import HEIGHT, R, TOP
from mono_lines import to_canvas
from theah import AX, AY, K, TOWNS

HERE  = Path(__file__).parent
FIRST = 6
WIDTH = 55 * N
ICONS = ROOT / 'Wonderdraft/7thSea/sprites/symbols/7thSea_Widman_settlements'
FONTS = ROOT / 'Wonderdraft/7thSea/fonts'
INK, PAPER = (48, 35, 17), (222, 199, 148)
# for other cities and for capitals: icon, its circle and its body from left to right (px of the icon), its size,
# font, size of letters
STYLE = [('widman_settlement_1.png', (25, 28), (0, 47), 1.35, 'KaufferHand-Italic.otf', 50),
         ('widman_settlement_20.png', (55, 60), (8, 98), 1.15, 'KaufferHand.otf', 62)]
SPARE = '/usr/share/fonts/truetype/freefont/FreeSerifItalic.ttf'       # for "?"
GAP, GLOW = 7, 5     # px between icon and name, radius of the light rim; at the equator


def to_aga(name, c):
    """px c of a map of RESOURCES → AGA px."""
    if name == 'aga':
        return c
    if name == 'theah':
        aga, own, smooth = TOWNS[:, 2:] * AX + [AY, 0], TOWNS[:, :2] * K, 1e3
    else:
        p = np.array(json.loads((HERE / f'{name}_points.json').read_text()), float)
        aga, own, smooth = p[:, :2], p[:, 2:], 200
    bend = RBFInterpolator(aga, own, smoothing=smooth)
    # the maps were bent from AGA px to their own: solve for the way back
    p = RBFInterpolator(own, aga, smoothing=smooth)(c)
    for _ in range(12):
        f  = bend(p)
        dx, dy = (bend(p + d) - f for d in ((.5, 0), (0, .5)))
        p += np.linalg.solve(np.stack([dx, dy], -1) / .5, (c - f)[..., None])[..., 0].clip(-40, 40)
    off = np.hypot(*(bend(p) - c).T)
    if off.max() > 1:
        raise SystemExit(f'{name}: no way back for rows {np.nonzero(off > 1)[0]}')
    return p


def cities():
    """[(name, capital)], canvas px."""
    rows = json.loads((HERE / 'cities.json').read_text())
    out  = np.zeros((len(rows), 2))
    for name in {r[1] for r in rows}:
        i = [n for n, r in enumerate(rows) if r[1] == name]
        out[i] = to_canvas(to_aga(name, np.array([rows[n][2:4] for n in i], float)), FIRST)
    return rows, out


def stretch(y):
    return float(np.cosh((TOP - y) / R))


def accent(d, mark, x0, y0, x1, y1, e):
    """A sign, which the font lacks, on a letter that fills x0, y0, x1, y1; e = size of letters."""
    x, w, t = (x0 + x1) / 2, e * .085, max(2, round(e * .055))
    y = y0 - e * .05
    line = lambda *p: d.line([(x + a * w, b) for a, b in p], fill=255, width=t, joint='curve')
    if mark == '\u0301':                                  # acute
        line((-.3, y), (.9, y - 1.6 * w))
    elif mark == '\u0300':                                # grave
        line((.3, y), (-.9, y - 1.6 * w))
    elif mark == '\u030c':                                # caron
        line((-1, y - 1.3 * w), (0, y), (1, y - 1.3 * w))
    elif mark == '\u0302':                                # circumflex
        line((-1, y), (0, y - 1.3 * w), (1, y))
    elif mark == '\u0303':                                # tilde
        line((-1.3, y - .3 * w), (-.5, y - .9 * w), (.5, y - .3 * w), (1.3, y - .9 * w))
    elif mark == '\u0308':                                # diaeresis
        q = t * .7
        for a in (x - .9 * w, x + .9 * w):
            d.ellipse((a - q, y - 3 * q, a + q, y - q), fill=255)
    elif mark == '\u0327':                                # cedilla
        d.line([(x, y1 - t / 2), (x + .2 * w, y1 + .7 * w), (x + .8 * w, y1 + 1.2 * w), (x - .3 * w, y1 + 1.8 * w)],
               fill=255, width=t, joint='curve')
    elif mark == '\u0323':                                # dot below
        q = t * .8
        d.ellipse((x - q, y1 + w - q, x + q, y1 + w + q), fill=255)
    elif mark == '\u0304':                                # macron
        line((-1.3, y - .5 * w), (1.3, y - .5 * w))
    elif mark == '\u0307':                                # dot
        r = t * .8
        d.ellipse((x - r, y - 1.5 * r - r, x + r, y - 1.5 * r + r), fill=255)
    elif mark == '\u0328':                                # ogonek
        a = x1 - w
        d.line([(a, y1 - t / 2), (a - .8 * w, y1 + w), (a - .2 * w, y1 + 1.7 * w), (a + .8 * w, y1 + 1.4 * w)],
               fill=255, width=t, joint='curve')
    elif mark == 'l':                                     # stroke of l
        m = (y0 * 1.1 + y1 * .9) / 2
        d.line([(x - 1.2 * w, m + .8 * w), (x + 1.2 * w, m - .8 * w)], fill=255, width=t)
    else:
        raise SystemExit(f'no way to draw {mark!r}')


def lettering(text, font, size):
    """Coverage of the text, cut to its ink."""
    f = ImageFont.truetype(str(FONTS / font), size)
    base, marks = '', []
    for ch in text:
        if ch in '-:':                                    # poor in the font: drawn below
            marks.append((len(base), ch))
            base += ' ' if ch == '-' else '.'
        elif ch == 'í':                                   # the dot of i is a slanted stroke already
            base += 'i'
        elif ch in 'łŁ':
            marks.append((len(base), 'l'))
            base += 'l' if ch == 'ł' else 'L'
        else:
            letter, *more = unicodedata.normalize('NFD', ch)
            marks += [(len(base), m) for m in more]
            base += letter
    tail = base.endswith('?')
    base = base.rstrip('?')
    m = size
    im = Image.new('L', (int(f.getlength(base)) + 3 * m, 3 * m))
    d  = ImageDraw.Draw(im)
    d.text((m, 2 * m), base, font=f, fill=255, anchor='ls')
    for i, mark in marks:
        if mark == '-':
            x, y = m + f.getlength(base[:i]) + f.getlength(' ') / 2, 2 * m - .17 * size
            d.line([(x - .12 * size, y), (x + .12 * size, y - .015 * size)], fill=255, width=max(2, round(size * .06)))
            continue
        box = d.textbbox((m + f.getlength(base[:i + 1]) - f.getlength(base[i]), 2 * m), base[i], font=f, anchor='ls')
        if mark == ':':
            d.text((m + f.getlength(base[:i]), 2 * m - .24 * size), '.', font=f, fill=255, anchor='ls')
            continue
        if base[i] == 'i':                                # its dot gives way to the sign
            low = box[1] + .42 * (box[3] - box[1])
            d.rectangle((box[0], box[1], box[2], low), fill=0)
            box = (box[0], low, *box[2:])
        accent(d, mark, *box, size)
    if tail:
        d.text((m + f.getlength(base), 2 * m), '?', font=ImageFont.truetype(SPARE, round(size * .75)), fill=255, anchor='ls')
    return np.asarray(im.crop(im.getbbox()), np.float32) / 255


def rimmed(ink, r, strength):
    """RGBA of ink with a light rim of radius r; the picture grows by 3 r on each side."""
    p    = int(np.ceil(3 * r))
    ink  = np.pad(ink, p)
    glow = (nd.gaussian_filter(nd.maximum_filter(ink, int(r) | 1), r * .55) * 1.3).clip(0, 1) * strength
    a    = ink + glow * (1 - ink)
    rgb  = (np.array(INK) * ink[..., None] + np.array(PAPER) * (glow * (1 - ink))[..., None]) / np.maximum(a, 1e-4)[..., None]
    return np.dstack([rgb, a * 255]).round().astype(np.uint8), p


def icon(which, s):
    """Coverage of the ink, and where the circle is."""
    name, (cx, cy), _, size, *_ = STYLE[which]
    im = Image.open(ICONS / name).convert('RGBA')
    z  = size * s
    a  = np.asarray(im.getchannel('A').resize((round(im.width * z), round(im.height * z)), Image.LANCZOS), np.float32) / 255
    return a, cx * z, cy * z


def overlap(a, b):
    """Common area of the box a and each of the boxes b."""
    return ((np.minimum(a[2], b[:, 2]) - np.maximum(a[0], b[:, 0])).clip(0)
            * (np.minimum(a[3], b[:, 3]) - np.maximum(a[1], b[:, 1])).clip(0))


def layout(rows, at):
    """Icons and names with their top left corners: [(ink, x, y, stretch)] twice."""
    icons, names, choice = [], [], []
    for r, (x, y) in zip(rows, at):
        s = stretch(y)
        a, cx, cy = icon(r[4], s)
        icons.append((a, round(x - cx), round(y - cy), s))
        *_, font, size = STYLE[r[4]]
        names.append(lettering(r[0].upper() if r[4] else r[0], font, round(size * s)))
    body  = [np.array(STYLE[r[4]][2]) * STYLE[r[4]][3] * i[3] for r, i in zip(rows, icons)]
    boxes = np.array([(x + b[0], y, x + b[1], y + a.shape[0]) for (a, x, y, _), b in zip(icons, body)], float)
    for n, (b, ink) in enumerate(zip(boxes, names)):
        (h, w), s = ink.shape, icons[n][3]
        g, mx, my = GAP * s, (b[0] + b[2] - w) / 2, (b[1] + b[3] - h) / 2
        dy, dx = (b[3] - b[1]) / 2, (b[2] - b[0]) / 2
        can = []
        for k, cost in ((0, 0), (.5, .02), (-.5, .03), (1, .06), (-1, .07)):      # beside the icon
            can += [(b[2] + g, my + k * dy, cost), (b[0] - g - w, my + k * dy, cost + .04)]
        for k, cost in ((0, .1), (.5, .12), (-.5, .12), (1, .16), (-1, .16)):     # below and above
            can += [(mx + k * (dx + w / 2), b[3] + g, cost), (mx + k * (dx + w / 2), b[1] - g - h, cost + .02)]
        for far in (2.5, 5, 8):
            can += [(b[2] + far * g, my + k * dy, .2 + far / 20) for k in (-1.5, 0, 1.5)]
            can += [(b[0] - far * g - w, my + k * dy, .2 + far / 20) for k in (-1.5, 0, 1.5)]
            can += [(mx, b[3] + far * g, .2 + far / 20), (mx, b[1] - far * g - h, .2 + far / 20)]
        choice.append([(np.array([x, y, x + w, y + h]), c + (9 if x < 0 or x + w > WIDTH else 0)
                        + 3 * (overlap((x, y, x + w, y + h), boxes) / (w * h)).sum() * 3) for x, y, c in can])
    put = np.array([c[0][0] for c in choice])
    pick = [-1] * len(rows)
    for _ in range(40):                                    # each name in turn takes its best place
        moved = False
        for n, can in enumerate(choice):
            near = np.nonzero(np.hypot(*(at - at[n]).T) < 3000)[0]
            near = near[near != n]
            m    = 4 * icons[n][3]
            cost = [c + 9 * (overlap(b + [-m, -m, m, m], put[near]) / ((b[2] - b[0]) * (b[3] - b[1]))).sum() for b, c in can]
            best = int(np.argmin(cost))
            if best != pick[n] and (pick[n] < 0 or cost[best] < cost[pick[n]] - 1e-6):
                pick[n], put[n], moved = best, can[best][0], True
        if not moved:
            break
    for n, r in enumerate(rows):
        bad = overlap(put[n], np.delete(put, n, 0)).sum() + overlap(put[n], boxes).sum()
        if bad > .02 * (put[n][2] - put[n][0]) * (put[n][3] - put[n][1]):
            print('crowded:', r[0])
    return icons, [(ink, round(b[0]), round(b[1]), i[3]) for ink, b, i in zip(names, put, icons)]


def paint(things, strength, page):
    """Put things on page, RGBA."""
    for ink, x, y, s in things:
        pic, p = rimmed(ink, GLOW * s, strength)
        x, y = x - p, y - p
        y0, x0 = max(y, 0), max(x, 0)
        pic  = pic[y0 - y:page.shape[0] - y, x0 - x:page.shape[1] - x].astype(np.float32)
        part = page[y0:y0 + pic.shape[0], x0:x0 + pic.shape[1]]
        a, b = pic[..., 3:] / 255, part[..., 3:] / 255
        out  = a + b * (1 - a)
        rgb  = (pic[..., :3] * a + part[..., :3] * b * (1 - a)) / np.maximum(out, 1e-4)
        part[:] = np.concatenate([rgb, out * 255], -1).round()


SCRIPT = '''
(let* ((image (car (gimp-file-load RUN-NONINTERACTIVE "{xcf}" "{xcf}")))
       (top (car (gimp-image-get-layer-by-name image "mountains"))))
  (gimp-image-undo-disable image)
  (for-each (lambda (name)
      (let ((old (car (gimp-image-get-layer-by-name image name)))
            (l (car (gimp-file-load-layer RUN-NONINTERACTIVE image (string-append "{tmp}/" name ".png")))))
        (if (<> old -1) (gimp-image-remove-layer image old))
        (gimp-image-insert-layer image l 0 (car (gimp-image-get-item-position image top)))
        (gimp-item-set-name l name)
        (set! top l)))
    '("cities" "cities_labels"))
  (gimp-xcf-save 0 image top "{part}" "{part}"))
'''


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    xcf  = Path(sys.argv[1]).resolve()
    part = xcf.with_name(xcf.stem + '.part.xcf')
    icons, names = layout(*cities())
    with tempfile.TemporaryDirectory(dir=xcf.parent) as tmp:
        for layer, things, strength in (('cities', icons, .9), ('cities_labels', names, .8)):
            page = np.zeros((HEIGHT, WIDTH, 4), np.uint8)
            paint(things, strength, page)
            Image.fromarray(page).save(f'{tmp}/{layer}.png', compress_level=1)
            del page
        rc = Path(tmp) / 'gimprc'
        rc.write_text('(tile-cache-size 10G)\n')
        try:
            run = subprocess.run(['gimp', '-n', '-i', '-d', '-f', '--gimprc', str(rc),
                                  '-b', SCRIPT.format(tmp=tmp, xcf=xcf, part=part), '-b', '(gimp-quit 0)'],
                                 stdin=subprocess.DEVNULL, capture_output=True, text=True)
            log = run.stdout + run.stderr
            if not part.exists() or 'batch command experienced an execution error' in log:
                raise SystemExit('GIMP failed:\n' + log[-1500:])
            part.replace(xcf)
        finally:
            part.unlink(missing_ok=True)
    print(f'{xcf}  {len(icons)} cities')


if __name__ == '__main__':
    main()
