# Editing the map

The map is drawn in GIMP on two canvases. Scripts cut them into the tiles that the page shows.

| View | Zoom | Canvas | Cutting |
|---|---|---|---|
| **near** | 1.3 and 2 | `canvas/monochrome.xcf` | `python3 scripts/cut_canvas.py canvas/monochrome.xcf` |
| **far** | 1 and 1.2 | `canvas/monochrome_far.xcf` | `python3 scripts/cut_far.py` |

The canvases are not connected: draw what should be seen at every zoom on both. Roads and
names of cities are only on near.

## What you need

- GIMP 2.10. The scripts run it, so the command `gimp` must work in the terminal.
- Python 3 with three libraries: `pip install numpy scipy pillow`
- The canvases: download and unpack them into the directory `canvas`, see
  [GIMP files](../README.md#gimp-files) in the README. They take 9.6 GB.
- The brushes and the font from the same page, if you want to draw in the style of the map.

The scripts were written and tested on Linux.

## Step by step

1. Open a canvas in GIMP, draw on its layers and save it.
2. Cut it with the command from the table. The script only reads the canvas. Cutting the near
   canvas takes long: 11 minutes on the author's computer.
3. Start `python3 -m http.server 8000` in the project directory, open http://localhost:8000 and
   look at the result. Reload with Ctrl+Shift+R, or the browser may show old tiles.
4. Commit the changed files in `tiles` and `canvas/near_base`.

`cut_canvas.py` writes the full tiles to `tiles/near` and the small ones to `tiles/low-res`.
To look at the result first, without changing the map, cut to another directory:

```
python3 scripts/cut_canvas.py canvas/monochrome.xcf --out /tmp/cut/near
python3 scripts/cut_far.py --out /tmp/cut/far
```

## Rules

- **Do not crop or scale the canvases**, the scripts refuse other sizes.
- **Keep the layer `background` of the near canvas** and its name. The other layers may be
  changed, and new ones added. Only visible layers are cut.
- **Keep the directory `canvas/near_base`.** It holds the tiles without drawings. Without it,
  every cut would draw on top of the one before.
- The canvases reach from 60° N to 60° S. The polar caps are separate pictures,
  `tiles/polar_n.webp` and `tiles/polar_s.webp`.
- The near canvas does not go all the way around the world: it covers longitudes from 150° W to
  125° E. The rest is open sea.

## Sizes

The canvases are maps in the Mercator projection: they are stretched towards the poles, and the
globe shrinks them back. For one size everywhere on the globe, draw larger away from the equator:

| Latitude (N and S) | 0° | 20° | 30° | 40° | 50° | 60° |
|---|---|---|---|---|---|---|
| Multiply by | 1 | 1.06 | 1.15 | 1.31 | 1.56 | 2 |
| y on near: north / south | 15453 | 11272 / 19635 | 9008 / 21899 | 6501 / 24406 | 3594 / 27313 | 0 / 30907 |
| y on far: north / south | 3434 | 2505 / 4363 | 2002 / 4866 | 1445 / 5423 | 799 / 6070 | 0 / 6868 |

GIMP shows the position of the cursor in the status bar.

## Rivers and roads

Use the **Paintbrush** (`P`), not the Pencil, with the mode Normal, spacing 10, force 50 and no
dynamics. Set the opacity of the brush, and leave that of the layers at 100.

| What | Colour | Opacity | Size on near | Size on far | Layer |
|---|---|---|---|---|---|
| River | `#46341A` | 85 | 7.5 | 3 | `rivers` |
| Road, edge | `#583F1E` | 60 | 14 | none | `roads` |
| Road, middle | `#F2E1B8` | 95 | 8.5 | none | `roads` |

The sizes are for the equator, multiply them as shown above. On near take the brush
**2. Hardness 050**, on far **2. Hardness 075**.

**Rivers** get wider on their way. On near: 4 at the source, 6 for a tributary, 10 for a big
river, 13 to 15 at the mouth of the biggest ones. On far: from 2 to 4, and only the main rivers.

- Draw a river in one stroke, a second one over it makes it darker.
- Rivers join, but never cross or form a loop, and they always end in a sea, a lake or another river.

**Roads** are two strokes along the same line: first the wide dark edge, then the light middle.
It is easiest with a path (`B`) and **Edit > Stroke Path**, once for each stroke. At a crossing draw
the edges of all roads first, then the middles.

## Mountains, trees and cities

Take the brushes of the set "7thSea". Those of the folder "Random" stamp another tree or mountain
each time. Mountains and trees have their own layers, `mountains` and `trees`.

Names are in the font Kauffer Hand, on near: KaufferHand-Italic of 50 px for cities and KaufferHand
of 62 px for capitals, at the equator. The icons are on the layer `cities`, the names on
`cities_labels`.

## Cities

The search box knows only the cities in `cities.json`. After adding, moving or renaming a city on
the canvas, change it there too:

```json
{"id": "zlotogora", "name": "Złotogóra", "lat": 39.7523, "lon": -37.4226, "capital": false}
```

| Field | Value |
|---|---|
| `id` | the name in plain small letters a to z, digits and hyphens. It must be unique, and the search uses it: for a second city of the same name add the country, as in `fontaine-eisen` |
| `name` | the name as on the map |
| `lat`, `lon` | degrees, north and east positive, south and west negative |
| `capital` | `true` or `false` |
| `country` or `near` | optional, only for names that occur more than once: the country, or the nearest other city |

Get `lat` and `lon` from the position x, y of the icon on the near canvas, in px:

```
python3 -c "from math import *; x, y = 23056, 6567; print('lat', round(degrees(atan(sinh((15453.4 - y) / 11734.2))), 4), ' lon', round(x / 1024 * 5 - 150, 4))"
```

Then search for the city on the page: the marker must be on its icon.
