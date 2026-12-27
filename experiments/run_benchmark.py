"""Quality on the four grey and three colour benchmark images of the repository.

Usage: python experiments/run_benchmark.py OUT_DIR
Old values are read from results/ and color-results/ (first version).
"""
import csv
import hashlib
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import steganography as hdt  # noqa: E402

KEYS = 10
GREY = {n: (500, 1000, 2000, 3500) for n in ("baboon", "boat", "jet", "peppers")}
COLOUR = {n: (1500, 3000, 6000, 10500) for n in ("baboon_color", "jet_color", "peppers_color")}


def old_values():
    old = {}
    for d, f in (("results", "performance_table.csv"), ("color-results", None)):
        folder = os.path.join(ROOT, d)
        f = f or [x for x in os.listdir(folder) if x.endswith(".csv")][0]
        with open(os.path.join(folder, f)) as fh:
            for r in csv.DictReader(fh):
                old[r["Image Name"][:-4], int(r["Payload (Bytes)"])] = float(r["PSNR (dB)"])
    return old


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    old = old_values()
    with open(os.path.join(out, "benchmark.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "size", "payload_bytes", "payload_bpp", "mse", "psnr_db",
                    "psnr_db_min", "psnr_db_max", "psnr_db_v1", "recovered_of_%d" % KEYS])
        for name, sizes in {**GREY, **COLOUR}.items():
            img = hdt._load(os.path.join(ROOT, "datasets", name + ".png"))
            for n in sizes:
                mse, ok = [], 0
                for k in range(KEYS):
                    key = hashlib.sha256(f"{name}|{n}|{k}".encode()).digest()
                    data = np.random.default_rng(k).bytes(n)
                    try:
                        st, _ = hdt.embed_image(img, data, key)
                    except ValueError:
                        continue
                    ok += hdt.extract_image(st, key) == data
                    mse.append(((st.astype(int) - img) ** 2).mean())
                row = [name, "x".join(map(str, img.shape[:2])), n, round(8 * n / img[..., 0].size if img.ndim == 3 else 8 * n / img.size, 4)]
                if mse:
                    p = [10 * math.log10(255 ** 2 / m) for m in mse]
                    row += [np.mean(mse), 10 * math.log10(255 ** 2 / np.mean(mse)), min(p), max(p)]
                else:
                    row += ["", "", "", ""]
                w.writerow(row + [old.get((name, n), ""), ok])


if __name__ == "__main__":
    main()
