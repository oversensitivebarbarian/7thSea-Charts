# 7th Sea Map Project

The goal of the project is to create framework for creating maps and to chart 7th Sea world.

## Assumptions

We are charting imaginary world. While effort is done to prevent as much as possible from original maps, don't get upset if something is gone. Feel free to create it.


## The World

As game is inspired by 17th century Europe. We can easily assume the world size is the same.

But this is lazy way. Lets do some investigation!

All maps have a 'scale' information - length and how many miles it is. This alone does not give us a chance to calculate world size.
The only map that has scale AND Longtitude and Latitude information is 'The Land od 1000 Nations'. Distance between 30 and 45 N degree mark is 272 mm. We have no idea what projection was used (if any) then let's make dirty calculation: 272mm/15 degrees => 1 degree = 18mm. 100 miles equals 25mm. This gives us 4 miles per mm. So we have 72 miles per 1 degree. Multiplying it by 360 we get 25920 Miles. Our earth have 21600 nautical miles of circumreference. This would mean that Terra is 20% bigger. But we also do not know what kind of miles are on map. If we assume that on map we have LAND MILES then our earth have 24901 land miles on equator. Quite close! Only 4% difference which can be measure error done at the very beginning. So what does it mean? It means that Terra is same size as Earth and maps have Land Mile yardstick on them.

## Documentation

- [Hosting the map](docs/HOSTING.md): put the map on your own server
- [Editing the map](docs/EDITING.md): draw on the map in GIMP and cut it into tiles

To see the map on your computer, run this in the project directory and open
http://localhost:8000:

```
python3 -m http.server 8000
```

## GIMP files

The GIMP canvases of the map are too big for the repository. Download them from the
[release page](https://github.com/oversensitivebarbarian/7thSea-Charts/releases/tag/gimp-files-v1):

| File | Size | Contents |
|---|---|---|
| [7th-sea-terra-gimp-canvases.7z.001](https://github.com/oversensitivebarbarian/7thSea-Charts/releases/download/gimp-files-v1/7th-sea-terra-gimp-canvases.7z.001) | 1.99 GB | canvases, part 1 |
| [7th-sea-terra-gimp-canvases.7z.002](https://github.com/oversensitivebarbarian/7thSea-Charts/releases/download/gimp-files-v1/7th-sea-terra-gimp-canvases.7z.002) | 1.99 GB | canvases, part 2 |
| [7th-sea-terra-gimp-canvases.7z.003](https://github.com/oversensitivebarbarian/7thSea-Charts/releases/download/gimp-files-v1/7th-sea-terra-gimp-canvases.7z.003) | 0.86 GB | canvases, part 3 |
| [7th-sea-gimp-brushes.zip](https://github.com/oversensitivebarbarian/7thSea-Charts/releases/download/gimp-files-v1/7th-sea-gimp-brushes.zip) | 25 MB | brushes and font |
| [7th-sea-terra-gimp-canvases.sha256](https://github.com/oversensitivebarbarian/7thSea-Charts/releases/download/gimp-files-v1/7th-sea-terra-gimp-canvases.sha256) | | checksums |

**Canvases:** `monochrome.xcf` (zoomed view) and `monochrome_far.xcf` (global view), 9.6 GB
unpacked. Download all three parts into one folder and open the `.001` file with
[7-Zip](https://www.7-zip.org/). To use the canvases with the scripts, put them in the `canvas`
directory of the project. On Linux, from that directory:

```
sha256sum -c --ignore-missing 7th-sea-terra-gimp-canvases.sha256
7z x 7th-sea-terra-gimp-canvases.7z.001
```

**Brushes and font:** the brushes used to draw the map, for GIMP 2.10, and the font of the city
names (Kauffer Hand). See the README inside for installation. They are not needed to open the
canvases. Both are released under CC0.

## Project structure

| Path | Contents |
|---|---|
| `index.html` | the page with the globe |
| `grid.json` | the grid of tiles, read by the page and the scripts |
| `cities.json` | cities for the search box |
| `info.html` | text of the information window |
| `city_marker.png`, `info_frame.png`, `info_frame_fill.webp` | graphics of the page |
| `tiles/far` | 32 tiles of the global view |
| `tiles/near` | 1728 tiles of the zoomed view |
| `tiles/low-res` | the same 1728 tiles, small: shown while the full ones are loading |
| `tiles/polar_n.webp`, `tiles/polar_s.webp` | the polar caps |
| `tiles/stars_babylon.webp` | the sky |
| `scripts` | cutting the GIMP canvases into tiles |
| `canvas/near_base` | original tiles without drawings, needed by `scripts/cut_canvas.py` |
| `docs` | documentation |

## Credits and licence

- The world is based on the map of Studio Agate, used with their permission.
- Brushes, frames and the font are by [K. M. Alexander](https://kmalexander.com/free-stuff/fantasy-map-brushes/),
  released under CC0.
- The zodiac in the sky comes from the [Stellarium project](https://stellarium.com/sky/).
- The code is under the MIT licence, see [LICENSE](LICENSE).
