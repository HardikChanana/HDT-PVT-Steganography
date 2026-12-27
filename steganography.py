"""HDT-PVD v2: key-driven tiling, pivot-based pixel value differencing.

Sender and receiver run the same steps; only the last one differs:
  1. a password is stretched with scrypt and split into independent subkeys;
  2. a logistic map with a 52-bit keyed start draws the size of every tile and
     the pivot inside it, and shifts the range boundaries of that tile; tiles
     cover every pixel exactly once;
  3. each pixel gets the range that holds its difference from the pivot.
     Embedding never moves a pixel out of its range and never changes a pivot,
     so the image rebuilt from range midpoints (the "range image") is the same
     before and after embedding;
  4. a texture cost is computed on the range image, in integers, so both sides
     agree on it without any side information stored in the clear;
  5. bits go to the cheapest (most textured) pixels in a secret order, as the
     residue of the difference, using the nearest value in the range.
"""
import hashlib
import hmac
import math
from dataclasses import dataclass

import numpy as np
from numba import njit
from PIL import Image

# Range table: lower bound and bits of each range (the last one ends at 255).
RANGE_LOW = np.array([0, 4, 8, 16, 32, 64, 128], dtype=np.int64)
RANGE_BITS = np.array([1, 1, 1, 2, 2, 3, 3], dtype=np.int64)

TILE_MIN, TILE_MAX = 3, 8
LOGISTIC_R = 3.99
HEADER_BITS = 32 + 32 + 32          # payload length, cost threshold, tag
HEADER_SHARE = 8                    # header lives in the best 1/8 of pixels


class ExtractionError(ValueError):
    """Wrong key, or the image carries no intact message."""


# ------------------------------------------------------------------ keys
def master_key(password, nonce=b""):
    """Stretch a password. Use a different nonce (or key) for every image."""
    if isinstance(nonce, str):
        nonce = nonce.encode("utf-8")
    return hashlib.scrypt(password.encode("utf-8"), salt=b"HDT-PVD-v2" + nonce,
                          n=2 ** 14, r=8, p=1, dklen=32)


def _stream(master, label, nbytes):
    sub = hmac.new(master, label, hashlib.sha256).digest()
    return hashlib.shake_256(sub).digest(nbytes)


def _tag(master, data):
    sub = hmac.new(master, b"tag", hashlib.sha256).digest()
    return hmac.new(sub, data, hashlib.sha256).digest()[:4]


def logistic_seed(master):
    """Starting value of the logistic map (52 key bits) and its fixed r.

    r is not keyed: values near a periodic window of the map give orbits that
    almost repeat (about 0.6 % of keys when r was drawn from [3.99, 4)).
    """
    a = int.from_bytes(_stream(master, b"geometry", 8), "big") >> 12
    return (a + 0.5) / 2.0 ** 52, LOGISTIC_R


# -------------------------------------------------------------- geometry
@njit(cache=True)
def _uniform(x):
    # arcsine transform: makes the logistic orbit close to uniform on [0, 1)
    u = 2.0 / math.pi * math.asin(math.sqrt(x))
    return min(u, 0.999999999)


@njit(cache=True)
def _fit(size, space, lo, hi):
    """Clip to the free space without leaving a gap narrower than `lo`."""
    if size >= space:
        return space
    if space - size < lo:
        return space if space <= hi else space - lo
    return size


@njit(cache=True)
def variable_tiles(H, W, x, r, lo, hi):
    """Rows (row, col, height, width, pivot index, range shift 0-7); exact cover."""
    for _ in range(1000):
        x = r * x * (1.0 - x)
    sky = np.zeros(W, dtype=np.int64)          # first free row of each column
    out = np.empty((H * W, 6), dtype=np.int64)
    n = 0
    while True:
        c = 0
        for j in range(W):                     # lowest, then leftmost
            if sky[j] < sky[c]:
                c = j
        top = sky[c]
        if top >= H:
            break
        run = 1
        while c + run < W and sky[c + run] == top:
            run += 1
        x = r * x * (1.0 - x)
        h = lo + int(_uniform(x) * (hi - lo + 1))
        x = r * x * (1.0 - x)
        w = lo + int(_uniform(x) * (hi - lo + 1))
        h = _fit(h, H - top, lo, hi)
        w = _fit(w, run, lo, hi)
        x = r * x * (1.0 - x)
        p = int(_uniform(x) * (h * w))
        x = r * x * (1.0 - x)
        out[n, 0], out[n, 1], out[n, 2], out[n, 3], out[n, 4] = top, c, h, w, p
        out[n, 5] = int(_uniform(x) * 8)
        sky[c:c + w] = top + h
        n += 1
    return out[:n].copy()


def fixed_tiles(H, W, size, u=None):
    """Regular grid, for the ablation. With uniform numbers `u` of shape (n, 2)
    pivots and range shifts are random; without, centre pivots and no shift."""
    rows = []
    for r in range(0, H, size):
        for c in range(0, W, size):
            h, w = min(size, H - r), min(size, W - c)
            rows.append((r, c, h, w, (h // 2) * w + w // 2, 0))
    t = np.array(rows, dtype=np.int64)
    if u is not None:
        t[:, 4] = (u[:len(t), 0] * (t[:, 2] * t[:, 3])).astype(np.int64)
        t[:, 5] = (u[:len(t), 1] * 8).astype(np.int64)
    return t


# ------------------------------------------------------- pixel arithmetic
@njit(cache=True)
def _range_of(d, up):
    i = 0
    while d > up[i]:
        i += 1
    return i


@njit(cache=True)
def _interval(p, pv, low, up):
    """Signed differences that pixel p may take: its range, clipped to 0..255."""
    e = p - pv
    i = _range_of(abs(e), up)
    if i == 0:
        return i, -min(up[0], pv), min(up[0], 255 - pv)
    if e > 0:
        return i, low[i], min(up[i], 255 - pv)
    return i, -min(up[i], pv), -low[i]


@njit(cache=True)
def shifted_ranges(low):
    """Range tables for the 8 shifts: boundary i moves by shift/8 of width i."""
    n = len(low)
    lows, ups = np.zeros((8, n), dtype=np.int64), np.full((8, n), 255, dtype=np.int64)
    for s in range(8):
        for i in range(1, n):
            width = (low[i + 1] if i + 1 < n else 256) - low[i]
            lows[s, i] = low[i] + s * width // 8
            ups[s, i - 1] = lows[s, i] - 1
    return lows, ups


@njit(cache=True)
def range_image(px, tiles, lows, ups, nb):
    """Pivot value, range shift and bits of every pixel, and twice the range midpoint.

    All four stay the same when a message is embedded.
    """
    H, W = px.shape
    pivot = np.zeros((H, W), dtype=np.int64)
    shift = np.zeros((H, W), dtype=np.int64)
    bits = np.zeros((H, W), dtype=np.int64)
    mid = np.zeros((H, W), dtype=np.int64)
    for t in range(len(tiles)):
        r0, c0, h, w, p, s = tiles[t]
        pv = px[r0 + p // w, c0 + p % w]
        low, up = lows[s], ups[s]
        for q in range(h * w):
            y, x = r0 + q // w, c0 + q % w
            pivot[y, x], shift[y, x] = pv, s
            mid[y, x] = 2 * pv
            if q == p:
                continue
            i, a, z = _interval(px[y, x], pv, low, up)
            if i:
                mid[y, x] = 2 * pv + (low[i] + up[i]) * (1 if a > 0 else -1)
            # enough room for every symbol (range 0 holds both signs)
            if (i == 0 and z - a >= 2) or (i > 0 and z - a + 1 >= 1 << nb[i]):
                bits[y, x] = nb[i]
    return pivot, shift, bits, mid


def _box(a, n):
    """Sum over an n x n window, integers only, edges mirrored."""
    m = n // 2
    s = np.pad(a, m, mode="symmetric").astype(np.int64)
    s = np.pad(s, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    return s[n:, n:] - s[:-n, n:] - s[n:, :-n] + s[:-n, :-n]


def texture_cost(mid):
    """Integer cost map in the style of HILL: low where the image is busy."""
    e = np.pad(mid, 1, mode="symmetric")
    r = np.abs(2 * (e[:-2, 1:-1] + e[2:, 1:-1] + e[1:-1, :-2] + e[1:-1, 2:])
               - (e[:-2, :-2] + e[:-2, 2:] + e[2:, :-2] + e[2:, 2:])
               - 4 * e[1:-1, 1:-1])
    return _box((1 << 20) // (1 + _box(r, 3)), 15)


@njit(cache=True)
def _write(px, pivot, shift, bpp, where, data, coin, lows, ups):
    bp, n = 0, len(data)
    W = px.shape[1]
    for c, pos in enumerate(where):
        if bp >= n:
            break
        y, x = pos // W, pos % W
        k, pv = bpp[y, x], pivot[y, x]
        b = 0
        for j in range(k):                     # pad the last symbol with 0
            b = 2 * b + (data[bp + j] if bp + j < n else 0)
        bp += k
        e = px[y, x] - pv
        _, a, z = _interval(px[y, x], pv, lows[shift[y, x]], ups[shift[y, x]])
        sign = 1 if coin[c % len(coin)] else -1
        for step in range(2 << k):
            f = e + sign * step
            if a <= f <= z and abs(f) % (1 << k) == b:
                px[y, x] = pv + f
                break
            f = e - sign * step
            if a <= f <= z and abs(f) % (1 << k) == b:
                px[y, x] = pv + f
                break
    return bp


@njit(cache=True)
def _read(px, pivot, bpp, where, nbits):
    out = np.zeros(nbits + 8, dtype=np.uint8)
    bp = 0
    W = px.shape[1]
    for pos in where:
        if bp >= nbits:
            break
        y, x = pos // W, pos % W
        k = bpp[y, x]
        b = abs(px[y, x] - pivot[y, x]) % (1 << k)
        for j in range(k):
            out[bp + j] = (b >> (k - 1 - j)) & 1
        bp += k
    return out[:nbits]


# ------------------------------------------------------------- the codec
@dataclass
class Config:
    tiling: str = "variable"            # "variable", "fixed", "fixed-public"
    fixed_size: int = 5
    gate: bool = True                   # texture gating
    shift: bool = True                  # keyed shift of range boundaries
    tile_min: int = TILE_MIN
    tile_max: int = TILE_MAX
    range_low: tuple = tuple(int(b) for b in RANGE_LOW)
    range_bits: tuple = tuple(int(b) for b in RANGE_BITS)


class _Plan:
    """Everything that sender and receiver both derive from image and key."""

    def __init__(self, px, master, cfg):
        H, W = px.shape
        if cfg.tiling == "variable":
            x0, r = logistic_seed(master)
            tiles = variable_tiles(H, W, x0, r, cfg.tile_min, cfg.tile_max)
        else:
            u = None
            if cfg.tiling == "fixed":
                raw = np.frombuffer(_stream(master, b"pivots", 16 * H * W), ">u8")
                u = ((raw >> np.uint64(11)).astype(np.float64) / 2.0 ** 53).reshape(-1, 2)
            tiles = fixed_tiles(H, W, cfg.fixed_size, u)
        if not cfg.shift:
            tiles[:, 5] = 0
        self.tiles = tiles
        self.lows, self.ups = shifted_ranges(np.array(cfg.range_low, dtype=np.int64))
        nb = np.array(cfg.range_bits, dtype=np.int64)
        self.pivot, self.shift, self.bits, mid = range_image(
            px, tiles, self.lows, self.ups, nb)
        self.cost = texture_cost(mid) if cfg.gate else np.zeros_like(mid)

        words = np.frombuffer(_stream(master, b"order", 8 * H * W), ">u8")
        order = np.argsort(words, kind="stable")
        order = order[self.bits.ravel()[order] > 0]
        cost = self.cost.ravel()[order]
        size = self.bits.ravel()[order]
        good = np.zeros(len(order), dtype=bool)
        if len(order):
            limit = np.partition(cost, len(cost) // HEADER_SHARE)[len(cost) // HEADER_SHARE]
            good = cost <= limit
        good &= np.cumsum(size * good) - size < HEADER_BITS
        if size[good].sum() < HEADER_BITS:
            raise ValueError("Image too small to hold a message")
        self.head = order[good]
        self.rest, self.rest_cost, self.rest_size = order[~good], cost[~good], size[~good]
        self.capacity = int(self.rest_size.sum())


def _to_bits(data):
    return np.unpackbits(np.frombuffer(data, dtype=np.uint8))


def _xor(master, label, data):
    ks = np.frombuffer(_stream(master, label, len(data)), np.uint8)
    return (np.frombuffer(data, np.uint8) ^ ks).tobytes()


def embed_array(pixels, data, master, cfg=Config()):
    """Hide bytes in a 2-D uint8 array. Returns (stego, info)."""
    px = np.asarray(pixels).astype(np.int64).copy()
    plan = _Plan(px, master, cfg)
    need = 8 * len(data)
    if need > plan.capacity:
        raise ValueError(f"Message needs {need} bits; this image and key "
                         f"hold {plan.capacity}")
    tau = 0                              # smallest cost limit that fits
    if need:
        by_cost = np.argsort(plan.rest_cost, kind="stable")
        room = np.cumsum(plan.rest_size[by_cost])
        tau = int(plan.rest_cost[by_cost[np.searchsorted(room, need)]])

    body = _xor(master, b"cipher", data)
    plain = len(data).to_bytes(4, "big") + tau.to_bytes(4, "big")
    header = _xor(master, b"header", plain + _tag(master, plain + body))
    coin = _to_bits(_stream(master, b"coin", px.size // 8 + 1))

    _write(px, plan.pivot, plan.shift, plan.bits, plan.head, _to_bits(header),
           coin[::-1].copy(), plan.lows, plan.ups)
    used = plan.rest[plan.rest_cost <= tau]
    if need:
        _write(px, plan.pivot, plan.shift, plan.bits, used, _to_bits(body), coin,
               plan.lows, plan.ups)
    info = dict(tiles=plan.tiles, threshold=tau, capacity=plan.capacity, plan=plan)
    return px.astype(np.uint8), info


def extract_array(pixels, master, cfg=Config()):
    """Recover the hidden bytes, or raise ExtractionError."""
    px = np.asarray(pixels).astype(np.int64)
    plan = _Plan(px, master, cfg)
    raw = _read(px, plan.pivot, plan.bits, plan.head, HEADER_BITS)
    header = _xor(master, b"header", np.packbits(raw).tobytes())
    length, tau = int.from_bytes(header[:4], "big"), int.from_bytes(header[4:8], "big")
    ok = plan.rest_cost <= tau
    if 8 * length > int(plan.rest_size[ok].sum()):
        raise ExtractionError("No message found: wrong key or altered image")
    raw = _read(px, plan.pivot, plan.bits, plan.rest[ok], 8 * length)
    body = np.packbits(raw).tobytes()
    if not hmac.compare_digest(_tag(master, header[:8] + body), header[8:]):
        raise ExtractionError("No message found: wrong key or altered image")
    return _xor(master, b"cipher", body)


# ------------------------------------------------- file helpers (web app)
def _channels(master, img):
    """(channel index, key) pairs; colour channels get independent keys."""
    if img.ndim == 2:
        return [(None, master)]
    return [(c, _stream(master, b"channel%d" % c, 32)) for c in range(3)]


def _load(path):
    img = Image.open(path)
    grey = img.mode in ("1", "L", "I;16", "LA") or (
        img.mode in ("P", "RGB", "RGBA") and _is_grey(img))
    return np.array(img.convert("L" if grey else "RGB"))


def _is_grey(img):
    a = np.asarray(img.convert("RGB"))
    return bool((a[..., 0] == a[..., 1]).all() and (a[..., 1] == a[..., 2]).all())


def embed_image(img, data, master, cfg=Config()):
    """Grey (H, W) or colour (H, W, 3) array."""
    out = img.copy()
    parts = _channels(master, img)
    step = math.ceil(len(data) / len(parts))
    info = None
    for i, (c, key) in enumerate(parts):
        chunk = data[i * step:(i + 1) * step]
        plane = img if c is None else img[..., c]
        stego, one = embed_array(plane, chunk, key, cfg)
        info = info or one
        if c is None:
            out = stego
        else:
            out[..., c] = stego
    return out, info


def extract_image(img, master, cfg=Config()):
    return b"".join(extract_array(img if c is None else img[..., c], key, cfg)
                    for c, key in _channels(master, img))


def embed_data(image_path, message, key, nonce="", output_path="static/stego.png"):
    img = _load(image_path)
    stego, info = embed_image(img, message.encode("utf-8"), master_key(key, nonce))
    Image.fromarray(stego).save(output_path)
    return output_path, [tuple(int(v) for v in t[:4]) for t in info["tiles"]]


def extract_data(image_path, key, nonce=""):
    """Hidden text, or "" when the key is wrong or nothing is hidden."""
    try:
        return extract_image(_load(image_path), master_key(key, nonce)).decode("utf-8")
    except (ExtractionError, UnicodeDecodeError):
        return ""
