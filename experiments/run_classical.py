"""Classical tests with a cover baseline, extraction check and capacity.

Usage: python experiments/run_classical.py IMAGE_DIR OUT_DIR
"""
import csv
import hashlib
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image
from scipy.stats import chi2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import methods  # noqa: E402
hdt = methods.hdt
NAMES = ("lsbr", "lsbm", "pvd", "v1", "variable", "hill")
PAYLOADS = (0.1, 0.4)


def _groups(x, mask):
    """Share of regular and singular groups of four pixels in a row."""
    g = x[:, :x.shape[1] // 4 * 4].reshape(-1, 4).astype(np.int64)
    m = np.array(mask)
    pos = g ^ 1                                   # 0<->1, 2<->3, ...
    neg = np.where(g % 2 == 0, g - 1, g + 1)      # -1<->0, 1<->2, ...
    f = np.where(m == 1, pos, np.where(m == -1, neg, g))
    a, b = np.abs(np.diff(g)).sum(1), np.abs(np.diff(f)).sum(1)
    return (b > a).mean(), (b < a).mean()


def rs_estimate(x):
    """Estimated LSB-replacement rate in bpp (Fridrich, Goljan, Du 2001)."""
    M, N = (0, 1, 1, 0), (0, -1, -1, 0)
    r, s = _groups(x, M)
    rn, sn = _groups(x, N)
    r1, s1 = _groups(x ^ 1, M)
    rn1, sn1 = _groups(x ^ 1, N)
    d0, d1, dn0, dn1 = r - s, r1 - s1, rn - sn, rn1 - sn1
    a, b, c = 2 * (d1 + d0), dn0 - dn1 - d1 - 3 * d0, d0 - dn0
    if abs(a) < 1e-12:
        z = -c / b if b else 0.0
    else:
        disc = max(0.0, b * b - 4 * a * c)
        roots = ((-b + disc ** .5) / (2 * a), (-b - disc ** .5) / (2 * a))
        z = min(roots, key=abs)
    return z / (z - 0.5) if abs(z - 0.5) > 1e-9 else 0.0


def chi_square_p(x):
    """Westfeld-Pfitzmann probability of full LSB embedding."""
    h = np.bincount(x.ravel(), minlength=256).astype(float)
    e = (h[0::2] + h[1::2]) / 2
    ok = e >= 5
    stat = ((h[0::2] - e)[ok] ** 2 / e[ok]).sum()
    return float(chi2.sf(stat, ok.sum() - 1))


def pdh(x):
    d = np.diff(x.astype(int), axis=1).ravel()
    return np.bincount(np.clip(d, -40, 40) + 40, minlength=81) / d.size


def work(path):
    x = np.array(Image.open(path))
    iid = os.path.basename(path)
    rows = [(iid, "cover", 0, rs_estimate(x), chi_square_p(x), 0.0)]
    h0 = pdh(x)
    hist = {("cover", 0): h0}
    for p in PAYLOADS:
        seed = hashlib.sha256(f"{iid}|{p}".encode()).digest()
        nbit = int(round(p * x.size / 8)) * 8
        bits = np.random.default_rng(np.frombuffer(seed, np.uint32)).integers(0, 2, nbit, dtype=np.uint8)
        for m in NAMES:
            try:
                s = methods.METHODS[m](x, bits, hashlib.sha256(seed + m.encode()).digest())
            except ValueError:
                continue
            h = pdh(s)
            hist[(m, p)] = h
            rows.append((iid, m, p, rs_estimate(s), chi_square_p(s), float(np.abs(h - h0).sum())))
    key = hashlib.sha256(iid.encode()).digest()
    t0 = time.perf_counter()
    _, info = hdt.embed_array(x, b"", key)
    data = np.random.default_rng(1).bytes(info["capacity"] // 8)
    good = hdt.extract_array(hdt.embed_array(x, data, key)[0], key) == data
    small = data[:3500]
    t0 = time.perf_counter()
    st = hdt.embed_array(x, small, key)[0]
    t1 = time.perf_counter()
    good2 = hdt.extract_array(st, key) == small
    t2 = time.perf_counter()
    wrong = 0
    for k in range(5):
        try:
            hdt.extract_array(st, hashlib.sha256(key + bytes([k])).digest())
            wrong += 1
        except hdt.ExtractionError:
            pass
    return rows, (iid, info["capacity"] / x.size, int(good), int(good2), wrong, t1 - t0, t2 - t1), hist


def main():
    images, out = sys.argv[1:3]
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(HERE, "image_list.csv"), encoding="utf-8") as f:
        ids = [r["ImageID"] for r in csv.DictReader(f)][400:]
    tot = {}
    with ProcessPoolExecutor(4) as ex, \
            open(os.path.join(out, "classical.csv"), "w", newline="") as a, \
            open(os.path.join(out, "extraction.csv"), "w", newline="") as b:
        wa, wb = csv.writer(a), csv.writer(b)
        wa.writerow(["image", "method", "payload_bpp", "rs_estimate", "chi_square_p", "pdh_l1"])
        wb.writerow(["image", "capacity_bpp", "full_capacity_ok", "ok_3500B", "wrong_keys_accepted_of_5", "embed_s", "extract_s"])
        for rows, e, hist in ex.map(work, [os.path.join(images, i + ".png") for i in ids], chunksize=8):
            wa.writerows(rows)
            wb.writerow(e)
            for k, h in hist.items():
                s = tot.setdefault(k, [np.zeros(81), 0])
                s[0] += h
                s[1] += 1
    with open(os.path.join(out, "mean_pdh.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "payload_bpp"] + list(range(-40, 41)))
        for (m, p), (h, n) in tot.items():
            w.writerow([m, p] + list(h / n))


if __name__ == "__main__":
    main()
