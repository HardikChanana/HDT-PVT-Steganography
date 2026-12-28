"""Quality on the original USC-SIPI benchmark images, with other methods beside.

Usage: python experiments/run_benchmark_sipi.py IMAGE_DIR OUT_DIR
IMAGE_DIR holds baboon.tiff (4.2.03), boat.tiff (boat.512), jet.tiff (4.2.05)
and peppers.tiff (4.2.07) from https://sipi.usc.edu/database/ (not included).
"""
import csv
import hashlib
import math
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import methods  # noqa: E402

KEYS = 10
NAMES = ("pvd", "v1", "variable")
CASES = [(n, False, (500, 1000, 2000, 3500, 16384)) for n in ("baboon", "boat", "jet", "peppers")]
CASES += [(n, True, (1500, 3000, 6000, 10500)) for n in ("baboon", "jet", "peppers")]


def embed(method, img, data, key):
    """Grey image, or colour with the message split over the three channels."""
    planes = [img] if img.ndim == 2 else [img[..., c] for c in range(3)]
    step = math.ceil(len(data) / len(planes))
    out = []
    for c, plane in enumerate(planes):
        bits = np.unpackbits(np.frombuffer(data[c * step:(c + 1) * step], np.uint8))
        out.append(methods.METHODS[method](plane, bits, hashlib.sha256(key + bytes([c])).digest()))
    return out[0] if img.ndim == 2 else np.stack(out, axis=-1)


def main():
    images, out = sys.argv[1:3]
    os.makedirs(out, exist_ok=True)
    hdt = methods.hdt
    with open(os.path.join(out, "benchmark_sipi.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "colour", "payload_bytes", "payload_bpp"]
                   + ["psnr_db_" + m for m in NAMES] + ["recovered_of_%d" % KEYS])
        for name, colour, sizes in CASES:
            im = Image.open(os.path.join(images, name + ".tiff"))
            img = np.array(im.convert("RGB" if colour else "L"))
            for n in sizes:
                row = [name, int(colour), n, round(8 * n / (img.shape[0] * img.shape[1]), 4)]
                ok = 0
                for m in NAMES:
                    mse = []
                    for k in range(KEYS):
                        key = hashlib.sha256(f"{name}|{int(colour)}|{n}|{k}".encode()).digest()
                        data = np.random.default_rng(k).bytes(n)
                        try:
                            st = embed(m, img, data, key)
                        except ValueError:
                            continue
                        mse.append(((st.astype(int) - img) ** 2).mean())
                        if m == "variable":
                            s2, _ = hdt.embed_image(img, data, key)
                            ok += hdt.extract_image(s2, key) == data
                    # PSNR from the mean MSE; empty when a key had no room
                    row.append(round(10 * math.log10(255 ** 2 / np.mean(mse)), 2) if len(mse) == KEYS else "")
                w.writerow(row + [ok])


if __name__ == "__main__":
    main()
