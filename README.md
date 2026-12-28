# HDT-PVD: key-driven tiling for pixel value differencing steganography

HDT-PVD hides an encrypted message in a PNG image. A secret key sets the size of
every tile, the reference (pivot) pixel inside it and the borders of the
difference ranges. The message goes to the most textured pixels. Grey and
RGB images are supported.

> The method is harder to detect than LSB replacement, LSB matching and the
> original PVD method in our tests, but it **is detectable**, above all at high
> payloads. It is research code, not a tool for protecting people at risk.

## How it works

1. The password (and an optional nonce per image) is stretched with scrypt and
   split into independent subkeys.
2. A logistic map with a 52-bit keyed start draws the height and width (3 to 8
   pixels), the pivot and the range shift of every tile. Tiles cover each pixel
   exactly once.
3. Every pixel gets the range that holds its difference from the pivot.
   Embedding never moves a pixel out of its range and never changes a pivot.
4. The image rebuilt from range midpoints is therefore the same for sender and
   receiver. Both compute the same texture cost from it, so no location map is
   needed.
5. The encrypted message goes to the lowest-cost pixels in a secret order. A
   header holds the length, the cost limit and an authentication tag. A wrong
   key gives an error and no output.

| Difference | 0–3 | 4–7 | 8–15 | 16–31 | 32–63 | 64–127 | 128–255 |
|---|---|---|---|---|---|---|---|
| Bits | 1 | 1 | 1 | 2 | 2 | 3 | 3 |

(before the keyed shift of the borders)

## Results in short

Detection error on 2,000 photographs that were not used for design decisions;
0.5 means guessing, higher is better. One detector was trained per method and
payload (subset of the spatial rich model, ensemble classifier).

| Method | 0.1 bpp | 0.2 bpp | 0.4 bpp |
|---|---|---|---|
| LSB matching | 0.106 | 0.064 | 0.037 |
| Wu–Tsai PVD | 0.033 | 0.015 | 0.005 |
| HDT-PVD, first version | 0.020 | 0.005 | 0.002 |
| **HDT-PVD** | **0.371** | **0.276** | **0.152** |
| HILL (simulated) | 0.437 | 0.366 | 0.247 |

Variable tiles did not change these errors compared with fixed 5×5 tiles. They
gave a small gain against an attack that looks for a 5×5 grid (0.414 against
0.372 at 0.4 bpp). All tables are in `results-v2/`.

## Use

```bash
pip install -r requirements.txt
python app.py            # web app at http://127.0.0.1:5000
```

```python
from steganography import embed_data, extract_data

embed_data("cover.png", "secret text", key="a long password", nonce="image-001",
           output_path="stego.png")
extract_data("stego.png", key="a long password", nonce="image-001")
```

Use a new key or nonce for every image. Save the result as PNG: JPEG
compression or resizing destroys the message.

## Repeat the experiments

```bash
python -m pytest tests                                   # round trips, wrong keys, tiling
python experiments/fetch_images.py                       # 2,400 CC BY photos (see image_list.csv)
python experiments/run_detection.py main experiments/cache/images results-v2/detection
python experiments/run_classical.py experiments/cache/images results-v2/classical
python experiments/run_benchmark.py results-v2/benchmark
python experiments/make_tables.py PAPER_DIR
python experiments/make_figures.py experiments/cache/images PAPER_DIR
```

The detection run takes about 70 minutes on four cores.

## Folders

| Folder | Contents |
|---|---|
| `steganography.py`, `utils.py`, `app.py` | method, quality measures, web app |
| `tests/` | tests |
| `experiments/` | image list, compared methods, detectors, tables and figures |
| `results-v2/` | results of the current version |
| `legacy/`, `results/`, `color-results/` | first version of the method and its results |
| `datasets/` | benchmark images used with the first version |

## Authors

Rakshit Awadhiya, Hardik Chanana, Aryan Verma

For academic and research use.
