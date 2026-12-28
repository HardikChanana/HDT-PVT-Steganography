"""Build the test set: 512x512 grey images from the Open Images V4 validation set.

Usage: python experiments/fetch_images.py OUT_DIR [N]
Images are picked by a fixed seed, converted to grey, scaled so that the short
side is 512 (never enlarged) and centre-cropped. The list with licences and
authors is written to experiments/image_list.csv.
"""
import csv
import io
import os
import random
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

INDEX = ("https://storage.googleapis.com/openimages/2018_04/validation/"
         "validation-images-with-rotation.csv")
BASE = "https://open-images-dataset.s3.amazonaws.com/validation/%s.jpg"
HERE = os.path.dirname(os.path.abspath(__file__))


def one(row, out):
    path = os.path.join(out, row["ImageID"] + ".png")
    try:
        if not os.path.exists(path):
            raw = urllib.request.urlopen(BASE % row["ImageID"], timeout=60).read()
            im = Image.open(io.BytesIO(raw)).convert("L")
            w, h = im.size
            if min(w, h) < 680:            # at least a 1.33x reduction
                return None
            s = 512 / min(w, h)
            im = im.resize((max(512, round(w * s)), max(512, round(h * s))), Image.LANCZOS)
            a, b = (im.width - 512) // 2, (im.height - 512) // 2
            im = im.crop((a, b, a + 512, b + 512))
            if im.entropy() < 3:           # blank scans
                return None
            im.save(path)
        return row
    except OSError as e:
        print(row["ImageID"], e)
        return None


def main():
    out, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2400
    os.makedirs(out, exist_ok=True)
    text = urllib.request.urlopen(INDEX).read().decode("utf-8")
    rows = sorted(csv.DictReader(io.StringIO(text)), key=lambda r: r["ImageID"])
    random.Random(2026).shuffle(rows)
    kept, i = [], 0
    with ThreadPoolExecutor(24) as ex:
        while len(kept) < n:
            kept += [r for r in ex.map(lambda r: one(r, out), rows[i:i + 400]) if r]
            i += 400
    with open(os.path.join(HERE, "image_list.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ImageID", "Author", "License", "OriginalLandingURL"])
        for r in kept[:n]:
            w.writerow([r["ImageID"], r["Author"], r["License"], r["OriginalLandingURL"]])
    print(len(kept[:n]), "images; candidates tried", i)


main()
