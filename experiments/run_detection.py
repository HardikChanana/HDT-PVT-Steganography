"""Embed, extract features and train detectors.

Usage: python experiments/run_detection.py pilot|pilot4|pilot5|confirm5|main|boss IMAGE_DIR OUT_DIR
The first 400 images of image_list.csv are the pilot set (design choices); the
other 2,000 are used only for the reported results. "boss" runs the same
comparison on the BOSSbase 1.01 images listed in boss_list.txt.
"""
import csv
import hashlib
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import classifier  # noqa: E402
import features  # noqa: E402
import methods  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PAYLOADS = (0.1, 0.2, 0.4)
CHUNK = 100
SPLITS = 10
TABLES = {"pilot": methods.PILOT, "pilot4": methods.PILOT4,
          "pilot5": methods.PILOT5,
          "confirm5": {k: methods.PILOT5[k] for k in ("variable", "boost")}}


def work(args):
    path, name, names, payloads = args
    table = TABLES.get(name, methods.METHODS)
    img = np.array(Image.open(path))
    iid = os.path.basename(path)
    out = {("cover", 0.0, s): f(img).astype(np.float32) for s, f in features.SETS.items()}
    stats = []
    for p in payloads:
        seed = hashlib.sha256(f"{iid}|{p}".encode()).digest()
        nbit = int(round(p * img.size / 8)) * 8
        bits = np.random.default_rng(np.frombuffer(seed, np.uint32)).integers(0, 2, nbit, dtype=np.uint8)
        for m in names:
            key = hashlib.sha256(seed + m.encode()).digest()
            try:
                st = table[m](img, bits, key)
            except ValueError:
                stats.append((iid, m, p, np.nan, np.nan, np.nan))
                continue
            d = st.astype(int) - img
            mse = float((d ** 2).mean())
            stats.append((iid, m, p, mse, float((d != 0).mean()), int(abs(d).max())))
            for s, f in features.SETS.items():
                out[(m, p, s)] = f(st).astype(np.float32)
    return out, stats


def score(a):
    m, p, s, seed, cover, stego = a
    return (m, p, s, seed) + classifier.detect(np.load(cover), np.load(stego), seed)


def image_ids(name):
    if name == "boss":
        with open(os.path.join(HERE, "boss_list.txt")) as f:
            return f.read().split()
    with open(os.path.join(HERE, "image_list.csv"), encoding="utf-8") as f:
        ids = [r["ImageID"] for r in csv.DictReader(f)]
    return ids[:400] if name.startswith("pilot") else ids[400:]


def main():
    name, images, outdir = sys.argv[1:4]
    os.makedirs(outdir, exist_ok=True)
    ids = image_ids(name)
    names = list(TABLES.get(name, methods.METHODS))
    payloads = (0.1, 0.4) if name.startswith("pilot") else PAYLOADS
    jobs = [(os.path.join(images, i + ".png"), name, names, payloads) for i in ids]
    t0 = time.time()
    cache = os.path.join(HERE, "cache", name)
    os.makedirs(cache, exist_ok=True)
    chunks = [jobs[i:i + CHUNK] for i in range(0, len(jobs), CHUNK)]
    with ProcessPoolExecutor(4) as ex:
        for n, c in enumerate(chunks):           # restarts where it stopped
            path = os.path.join(cache, f"chunk{n:03d}.pkl")
            if not os.path.exists(path):
                with open(path + ".part", "wb") as f:
                    pickle.dump(list(ex.map(work, c, chunksize=2)), f)
                os.replace(path + ".part", path)
            print((n + 1) * CHUNK, "images", round(time.time() - t0), "s", flush=True)
        store, stats, n = {}, [], 0
        for i in range(len(chunks)):
            with open(os.path.join(cache, f"chunk{i:03d}.pkl"), "rb") as f:
                for o, st in pickle.load(f):
                    for k, v in o.items():
                        store.setdefault(k, np.full((len(ids), len(v)), np.nan, np.float32))[n] = v
                    stats += st
                    n += 1
        with open(os.path.join(outdir, f"{name}_distortion.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image", "method", "payload_bpp", "mse", "change_rate", "max_change"])
            w.writerows(stats)
        out = os.path.join(outdir, f"{name}_detection.csv")
        done = set()
        if os.path.exists(out):
            with open(out) as f:
                done = {(r["method"], float(r["payload_bpp"]), r["features"], int(r["split"]))
                        for r in csv.DictReader(f)}
        tasks = []
        for p in payloads:                       # same images for every method
            ok = np.all([~np.isnan(store.get((m, p, "grid"), np.full((len(ids), 1), np.nan))[:, 0])
                         for m in names], axis=0)
            print("payload", p, "images used", int(ok.sum()), flush=True)
            for s in features.SETS:
                c = os.path.join(cache, f"cover_{p}_{s}.npy")
                np.save(c, store[("cover", 0.0, s)][ok])
                for m in names:
                    q = os.path.join(cache, f"{m}_{p}_{s}.npy")
                    np.save(q, store[(m, p, s)][ok])
                    tasks += [(m, p, s, k, c, q) for k in range(SPLITS) if (m, p, s, k) not in done]
        store.clear()
        tasks.sort(key=lambda a: a[3])
        with open(out, "a", newline="") as f:
            w = csv.writer(f)
            if not done:
                w.writerow(["method", "payload_bpp", "features", "split", "p_e", "p_e_majority_vote"])
            for r in ex.map(score, tasks):
                w.writerow(r)
                f.flush()
    print("done", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
