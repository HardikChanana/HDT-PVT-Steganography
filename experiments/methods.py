"""Embedding methods compared in the paper. All take (cover, bits, key)."""
import hashlib
import os
import sys

import numpy as np
from numba import njit
from scipy.ndimage import uniform_filter, convolve
from scipy.special import xlogy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import steganography as hdt  # noqa: E402

WT_LOW = np.array([0, 8, 16, 32, 64, 128])
WT_UP = np.array([7, 15, 31, 63, 127, 255])
WT_BITS = np.array([3, 3, 4, 5, 6, 7])


def rng_of(key):
    return np.random.default_rng(np.frombuffer(key, dtype=np.uint32))


def lsb_replacement(img, bits, key):
    out = img.copy().ravel()
    pos = rng_of(key).permutation(out.size)[:len(bits)]
    out[pos] = (out[pos] & 254) | bits
    return out.reshape(img.shape)


def lsb_matching(img, bits, key):
    g = rng_of(key)
    out = img.astype(np.int16).ravel()
    pos = g.permutation(out.size)[:len(bits)]
    v = out[pos]
    step = np.where(g.integers(0, 2, len(bits)) == 1, 1, -1)
    step = np.where(v == 0, 1, np.where(v == 255, -1, step))
    out[pos] = np.where((v & 1) != bits, v + step, v)
    return out.reshape(img.shape).astype(np.uint8)


@njit(cache=True)
def _wu_tsai(px, order, bits, low, up, nb):
    bp, n = 0, len(bits)
    W = px.shape[1]
    half = W // 2
    for t in order:
        if bp >= n:
            break
        r, c = t // half, 2 * (t % half)
        a, b = px[r, c], px[r, c + 1]
        d = b - a
        i = 0
        while abs(d) > up[i]:
            i += 1
        # falling-off-boundary check with the upper bound of the range
        m = (up[i] if d >= 0 else -up[i]) - d
        x, y = a - math_ceil(m, d), b + math_floor(m, d)
        if min(x, y) < 0 or max(x, y) > 255:
            continue
        v = 0
        for j in range(nb[i]):
            v = 2 * v + (bits[bp + j] if bp + j < n else 0)
        bp += nb[i]
        m = (low[i] + v if d >= 0 else -(low[i] + v)) - d
        px[r, c], px[r, c + 1] = a - math_ceil(m, d), b + math_floor(m, d)
    return bp


@njit(cache=True)
def math_ceil(m, d):
    return -((-m) // 2) if d % 2 else m // 2


@njit(cache=True)
def math_floor(m, d):
    return m - math_ceil(m, d)


def pvd(img, bits, key):
    """Wu and Tsai 2003, pairs visited in a keyed order."""
    px = img.astype(np.int64)
    order = rng_of(key).permutation(px.shape[0] * (px.shape[1] // 2))
    if _wu_tsai(px, order, bits, WT_LOW, WT_UP, WT_BITS) < len(bits):
        raise ValueError("capacity")
    return px.astype(np.uint8)


@njit(cache=True)
def _v1(px, bits, x, thr):
    H, W = px.shape
    n, bp, row, col, tall = len(bits), 0, 0, 2, 0
    px[0, 0], px[0, 1] = thr % 256, thr // 256
    lows = np.array([0, 8, 16, 32])
    ups = np.array([7, 15, 31, 63])
    while row < H and bp < n:
        x = 3.99 * x * (1 - x)
        m = int(x * 14) + 2
        x = 3.99 * x * (1 - x)
        w = int(x * 14) + 2
        m, w = min(m, H - row), min(w, W - col)
        tall = max(tall, m)
        x = 3.99 * x * (1 - x)
        p = int(x * m * w) % (m * w)
        pr, pc = row + p // w, col + p % w
        s = 0.0
        for i in range(m):
            for j in range(w):
                s += px[row + i, col + j]
        mu, var = s / (m * w), 0.0
        for i in range(m):
            for j in range(w):
                var += (px[row + i, col + j] - mu) ** 2
        tex = 1 if np.float32(var / (m * w)) >= thr else 0
        pv = (px[pr, pc] & ~1) | tex
        px[pr, pc] = pv
        nr = 4 if tex else 3
        for i in range(m):
            for j in range(w):
                if bp >= n:
                    break
                y, c = row + i, col + j
                if y == pr and c == pc:
                    continue
                d = abs(px[y, c] - pv)
                for q in range(nr):
                    if lows[q] <= d <= ups[q]:
                        k = (1, 2, 3 if tex else 2, 4)[q]
                        v = 0
                        for z in range(k):
                            v = 2 * v + (bits[bp + z] if bp + z < n else 0)
                        dn = lows[q] + v
                        if px[y, c] >= pv:
                            f = pv + dn if pv + dn <= 255 else pv - dn
                        else:
                            f = pv - dn if pv - dn >= 0 else pv + dn
                        px[y, c] = max(0, min(255, f))
                        bp += k
                        break
        col += w
        if col >= W:
            col, row, tall = 0, row + tall, 0
    return bp


def v1(img, bits, key):
    """First version of HDT-PVD (legacy/steganography_v1.py), random payload."""
    x0 = (int.from_bytes(key[:4], "big") % 999 + 1) / 1000
    b = img[:510, :510].reshape(170, 3, 170, 3).swapaxes(1, 2).reshape(-1, 9)
    thr = int(np.median(b.var(axis=1)))
    px = img.astype(np.int64)
    if _v1(px, bits, x0, thr) < len(bits):
        raise ValueError("capacity")
    return px.astype(np.uint8)


def hill(img, bits, key, fixed=None):
    """HILL costs (Li et al. 2014) with an optimal ternary embedding simulator."""
    x = img.astype(np.float64)
    kb = np.array([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]], float)
    r = uniform_filter(np.abs(convolve(x, kb, mode="reflect")), 3, mode="reflect")
    rho = uniform_filter(1.0 / (r + 1e-10), 15, mode="reflect")

    if fixed is not None:                 # pixels that must not change
        rho = np.where(fixed, 1e30, rho)

    def probs(lam):
        e = np.exp(-np.minimum(lam * rho, 700))
        a, b = np.where(img == 255, 0, e), np.where(img == 0, 0, e)
        z = 1 + a + b
        return a / z, b / z

    def entropy(lam):
        a, b = probs(lam)
        c = 1 - a - b
        return -(xlogy(a, a) + xlogy(b, b) + xlogy(c, c)).sum() / np.log(2)

    lo, hi = 0.0, 1.0
    while entropy(hi) > len(bits):
        hi *= 4
    for _ in range(40):
        mid = (lo + hi) / 2
        if entropy(mid) > len(bits):
            lo = mid
        else:
            hi = mid
    a, b = probs(hi)
    u = rng_of(key).random(img.shape)
    return (img.astype(np.int16) + (u < a) - (u > 1 - b)).astype(np.uint8)


def ours(**kw):
    cfg = hdt.Config(**kw)

    def f(img, bits, key):
        return hdt.embed_array(img, np.packbits(bits).tobytes(), key, cfg)[0]
    return f


METHODS = {
    "lsbr": lsb_replacement,
    "lsbm": lsb_matching,
    "pvd": pvd,
    "v1": v1,
    "fixed_public": ours(tiling="fixed-public"),
    "fixed_keyed": ours(tiling="fixed"),
    "variable": ours(),
    "variable_noshift": ours(shift=False),
    "variable_nogate": ours(gate=False),
    "hill": hill,
}
# Range tables compared on the pilot images
PILOT = {
    "wide_3bit": ours(),
    "narrow_1bit": ours(range_low=(0, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192), range_bits=(1,) * 12),
    "narrow_2bit": ours(range_low=(0, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192),
                        range_bits=(1,) * 4 + (2,) * 8),
    "lsbm": lsb_matching,
    "hill": hill,
}


def parity_pivot(img, bits, key):
    """Tiles and pivots from the key; the bit of a pixel is the parity of its
    difference from the pivot. Changes are +-1, placed with HILL costs of the
    cover (optimal coding simulated). Pivots are never changed."""
    master = hashlib.sha256(key + b"tiles").digest()
    x0, r = hdt.logistic_seed(master)
    keep = np.zeros(img.shape, bool)
    for r0, c0, h, w, p, _ in hdt.variable_tiles(*img.shape, x0, r, hdt.TILE_MIN, hdt.TILE_MAX):
        keep[r0 + p // w, c0 + p % w] = True
    return hill(img, bits, key, keep)


# Ways to keep tiling and PVD with smaller changes (pilot images)
PILOT4 = {
    "variable": ours(),
    "one_bit": ours(range_bits=(1,) * 7),
    "one_bit_noshift": ours(range_bits=(1,) * 7, shift=False),
    "parity_pivot": parity_pivot,
    "hill": hill,
}


def cost_bits(rule):
    """Trial: the texture cost, not only the range, sets the bits of a pixel.

    Cost, ranges and pivots are all computed from things embedding leaves
    unchanged, so the receiver derives the same bit map.
    """
    cfg = hdt.Config()

    def patched(px, tiles, lows, ups, nb, _orig=hdt.range_image):
        pivot, shift, bits, mid = _orig(px, tiles, lows, ups, nb)
        cost = hdt.texture_cost(mid)
        e = px - pivot
        kmax = np.zeros_like(bits)            # most bits the range can carry
        for s in range(8):
            m = shift == s
            i = np.searchsorted(ups[s], np.abs(e[m]))
            lo, up, pv = lows[s][i], ups[s][i], pivot[m]
            side = np.where(e[m] > 0, np.minimum(up, 255 - pv), np.minimum(up, pv))
            reach = np.maximum(np.minimum(up, pv), np.minimum(up, 255 - pv))
            size = np.where(i == 0, reach + 1, side - lo + 1)
            kmax[m] = np.floor(np.log2(np.maximum(size, 1))).astype(np.int64)
        usable = bits > 0
        q10, q30 = np.quantile(cost[usable], [0.10, 0.30], method="lower")
        if rule == "three_levels":            # 3 bits busiest 10 %, 2 next 20 %
            want = np.where(cost <= q10, 3, np.where(cost <= q30, 2, 1))
        elif rule == "two_levels":            # 2 bits busiest 30 %
            want = np.where(cost <= q30, 2, 1)
        elif rule == "cap_by_cost":           # range bits, limited by cost level
            want = np.minimum(bits, np.where(cost <= q10, 3, np.where(cost <= q30, 2, 1)))
        else:                                 # "boost": one extra bit when busy
            want = bits + (cost <= q10)
        return pivot, shift, np.where(usable, np.minimum(want, kmax), 0), mid

    def f(img, bits, key, check=False):
        orig = hdt.range_image
        hdt.range_image = patched
        try:
            data = np.packbits(bits).tobytes()
            stego = hdt.embed_array(img, data, key, cfg)[0]
            if check:
                assert hdt.extract_array(stego, key, cfg) == data
            return stego
        finally:
            hdt.range_image = orig
    return f


# HILL-style cost choosing the number of bits (pilot images)
PILOT5 = {
    "variable": ours(),
    "three_levels": cost_bits("three_levels"),
    "two_levels": cost_bits("two_levels"),
    "cap_by_cost": cost_bits("cap_by_cost"),
    "boost": cost_bits("boost"),
    "hill": hill,
}
