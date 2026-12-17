#!/usr/bin/env python3
"""
Write cities.json for the search box of the web page, from scripts/cities.json:

  python3 scripts/export_cities.py

One object per city, sorted by name:
  id       unique, plain ASCII, e.g. "fontaine-eisen"
  name     as on the map
  lat, lon degrees on the globe, north and east positive: the spot of the icon on the NEAR tiles
  capital  true or false
A name that occurs more than once also has one of these, to tell the cities apart:
  country  if they lie in different countries
  near     the nearest other city, if they lie in the same country

To bring a city to the middle of the globe in index.html:
  globeGroup.rotation.x = lat * Math.PI / 180;
  globeGroup.rotation.y = -lon * Math.PI / 180 - Math.PI / 2;
"""
import json
import re
import unicodedata
from collections import defaultdict

import numpy as np

from add_cities import FIRST, cities
from common import COLS, N, ROOT
from make_canvas import R, TOP

# country of every city whose name occurs more than once: (name, x in scripts/cities.json), read off the maps
COUNTRY = {
    ('Fontaine', 2868.5): 'Eisen',
    ('Fontaine', 3633.1): 'Vodacce',
    ('Tamdint Getulia', 448.5): 'Maghreb',
    ('Tamdint Getulia', 626.5): 'Maghreb',
    ('Sabakh', 304.7): 'Mbey',
    ('Sabakh', 247.4): 'Mbey',
}


def plain(name):
    """ASCII letters, digits and hyphens."""
    name = name.lower().translate(str.maketrans({'ł': 'l', 'ø': 'o', 'ı': 'i', 'đ': 'd', 'æ': 'ae', 'œ': 'oe', 'ß': 'ss'}))
    name = unicodedata.normalize('NFD', name).encode('ascii', 'ignore').decode().replace("'", '')
    return re.sub(r'[^a-z0-9]+', '-', name).strip('-')


def main():
    rows, at = cities()
    lat = np.arctan(np.sinh((TOP - at[:, 1]) / R))
    lon = (at[:, 0] / N + FIRST) / COLS * 2 * np.pi - np.pi
    lon = (lon + np.pi) % (2 * np.pi) - np.pi
    ball = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)

    out, same = [], defaultdict(list)
    for i, (name, _, _, _, capital) in enumerate(rows):
        same[plain(name)].append(i)
        out.append({'id': plain(name), 'name': name, 'lat': round(float(np.degrees(lat[i])), 4),
                    'lon': round(float(np.degrees(lon[i])), 4), 'capital': bool(capital)})
    for group in same.values():
        if len(group) == 1:
            continue
        missing = [rows[i][:4] for i in group if (rows[i][0], rows[i][2]) not in COUNTRY]
        if missing:
            raise SystemExit(f'Name occurs more than once, add to COUNTRY: {missing}')
        land = [COUNTRY[rows[i][0], rows[i][2]] for i in group]
        for i, country in zip(group, land):
            if land.count(country) == 1:
                key, value = 'country', country
            else:
                others = [j for j in range(len(rows)) if j not in group]
                key, value = 'near', rows[max(others, key=lambda j: ball[i] @ ball[j])][0]
            out[i][key] = value
            out[i]['id'] += ('-near-' if key == 'near' else '-') + plain(value)
    ids = [c['id'] for c in out]
    if len(set(ids)) < len(ids) or not all(ids):
        raise SystemExit('ids are not unique')

    out.sort(key=lambda c: c['id'])
    path = ROOT / 'cities.json'
    path.write_text('[\n' + ',\n'.join('  ' + json.dumps(c, ensure_ascii=False) for c in out) + '\n]\n', encoding='utf-8')
    print(f'{path}  {len(out)} cities')


if __name__ == '__main__':
    main()
