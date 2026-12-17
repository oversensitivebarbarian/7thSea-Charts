# Hosting the map

The map is a static page: any web server will do, there is nothing to build or install.

## Files

Copy these to the server and keep the directories as they are, about 245 MB in all:

```
index.html
grid.json
cities.json
city_marker.png
info.html
info_frame.png
info_frame_fill.webp
tiles/
```

The page must come from a web server. Opened straight from the disk (`file://`) it does not
work, because the browser will not let it read the other files.

To try it on your computer, run this in the project directory and open http://localhost:8000:

```
python3 -m http.server 8000
```

All paths are relative, so the map may also be in a subdirectory, such as
`https://example.com/maps/terra/`.

## GitHub Pages

A fork of the repository can publish itself. Every push to `main` runs
`.github/workflows/deploy.yml`, which puts the files above on the branch `gh-pages`.

1. Fork the repository and allow workflows in the tab **Actions**.
2. Push a commit to `main`, or wait for the next one: this creates the branch `gh-pages`.
3. In **Settings > Pages** choose **Deploy from a branch** and the branch `gh-pages`.

If you add a file that the page needs, add it to `deploy.yml` too.

## Files from other servers

The page loads two things from the internet:

- Three.js r128 from cdnjs.cloudflare.com: without it there is no globe
- the fonts Cinzel and Cinzel Decorative from Google Fonts: without them the page uses another font

To run the map without the internet, or to keep your visitors' addresses from these servers,
download both and change the two addresses in `index.html`: the `<script src="https://cdnjs…">`
and the `<link href="https://fonts.googleapis.com…">`.

## Settings

| What | Where |
|---|---|
| Text of the information window | `info.html` |
| Place in the middle when the page opens | `START_PLACE` in `index.html` |
| Zoom when the page opens | `START_ZOOM` in `index.html` |
| Zoom levels and speed | `ZOOM_LEVELS`, `ZOOM_MS` in `index.html` |
| Cities of the search box | `cities.json`, see [Editing the map](EDITING.md#cities) |

Please keep the credits in `info.html`.
