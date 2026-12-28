"""Steganalysis features.

spam  686-D second-order SPAM (Pevny et al. 2010)
srm   3,380-D subset of the spatial rich model (Fridrich and Kodovsky 2012):
      the 'spam'-type submodels of the 1st, 2nd, 3rd order, 3x3 and 5x5
      residuals, quantised with q = c and 2c, T = 2, co-occurrence order 4
grid  attack that knows a 5x5 tile grid: histograms of differences from tile
      centres by texture class, and of pairs inside against across tiles
"""
import numpy as np
from numba import njit
from scipy.ndimage import convolve

KB = np.array([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]])
KV = np.array([[-1, 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2],
               [2, -6, 8, -6, 2], [-1, 2, -2, 2, -1]])


@njit(cache=True)
def _cooc3(D, dy, dx):
    h = np.zeros(343)
    H, W = D.shape
    for y in range(max(0, -2 * dy), H - max(0, 2 * dy)):
        for x in range(max(0, -2 * dx), W - max(0, 2 * dx)):
            a, b, c = D[y, x], D[y + dy, x + dx], D[y + 2 * dy, x + 2 * dx]
            if abs(a) <= 3 and abs(b) <= 3 and abs(c) <= 3:
                h[(a + 3) * 49 + (b + 3) * 7 + c + 3] += 1
    return h / max(1.0, h.sum())


def spam(img):
    X = img.astype(np.int64)
    f = []
    for dirs in (((0, 1), (0, -1), (1, 0), (-1, 0)), ((1, 1), (1, -1), (-1, 1), (-1, -1))):
        acc = np.zeros(343)
        for dy, dx in dirs:
            ys, yt = max(0, -dy), X.shape[0] - max(0, dy)
            xs, xt = max(0, -dx), X.shape[1] - max(0, dx)
            D = X[ys:yt, xs:xt] - X[ys + dy:yt + dy, xs + dx:xt + dx]
            acc += _cooc3(D, dy, dx)
        f.append(acc / 4)
    return np.concatenate(f)


def _symmetry():
    """Map the 625 co-occurrence bins to 169 classes (sign and direction)."""
    ids, out = {}, np.zeros(625, dtype=np.int64)
    for i in range(625):
        v = (i // 125, i // 25 % 5, i // 5 % 5, i % 5)
        n = tuple(4 - a for a in v)
        rep = min(v, v[::-1], n, n[::-1])
        out[i] = ids.setdefault(rep, len(ids))
    return out, len(ids)


SYM, NSYM = _symmetry()


@njit(cache=True)
def _cooc4(R, dy, dx, sym, nsym):
    h = np.zeros(nsym)
    H, W = R.shape
    for y in range(H - 3 * dy):
        for x in range(W - 3 * dx):
            i = 0
            for k in range(4):
                i = 5 * i + R[y + k * dy, x + k * dx] + 2
            h[sym[i]] += 1
    return h / h.sum()


def srm(img):
    X = img.astype(np.int64)
    pairs = []                                   # (horizontal, vertical, c)
    for k, c in (((-1, 1), 1), ((1, -2, 1), 2), ((1, -3, 3, -1), 3)):
        n = len(k)
        h = sum(w * X[:, i:X.shape[1] - n + 1 + i] for i, w in enumerate(k))
        v = sum(w * X[i:X.shape[0] - n + 1 + i, :] for i, w in enumerate(k))
        pairs.append((h, v, c))
    for K, c in ((KB, 4), (KV, 12)):
        m = K.shape[0] // 2
        r = convolve(X, K)[m:-m, m:-m]
        pairs.append((r, r, c))
    f = []
    for h, v, c in pairs:
        for q in (1, 2):
            a = np.clip(np.rint(h / (c * q)), -2, 2).astype(np.int64)
            b = np.clip(np.rint(v / (c * q)), -2, 2).astype(np.int64)
            f.append((_cooc4(a, 0, 1, SYM, NSYM) + _cooc4(b, 1, 0, SYM, NSYM)) / 2)
            f.append((_cooc4(a, 1, 0, SYM, NSYM) + _cooc4(b, 0, 1, SYM, NSYM)) / 2)
    return np.concatenate(f)


@njit(cache=True)
def _grid(X, size, T):
    H, W = X.shape
    centre = np.zeros((4, T + 1))
    inside = np.zeros((2, T + 1))
    for r in range(0, H - size + 1, size):
        for c in range(0, W - size + 1, size):
            pv = X[r + size // 2, c + size // 2]
            s = 0
            for i in range(size):
                for j in range(size):
                    d = abs(X[r + i, c + j] - pv)
                    s += 0 if d < 4 else 4 if d < 8 else 8 if d < 16 else 16 if d < 32 else 32
            s /= size * size
            g = 0 if s < 1 else 1 if s < 4 else 2 if s < 10 else 3
            for i in range(size):
                for j in range(size):
                    if i != size // 2 or j != size // 2:
                        centre[g, min(T, abs(X[r + i, c + j] - pv))] += 1
    for dy, dx in ((0, 1), (1, 0), (0, 2), (2, 0), (1, 1), (0, 3), (3, 0), (2, 2)):
        for y in range(H - dy):
            for x in range(W - dx):
                same = y // size == (y + dy) // size and x // size == (x + dx) // size
                inside[int(same), min(T, abs(X[y, x] - X[y + dy, x + dx]))] += 1
    return centre, inside


def grid(img):
    c, p = _grid(img.astype(np.int64), 5, 40)
    c = c / np.maximum(1, c.sum(axis=1, keepdims=True))
    p = p / p.sum(axis=1, keepdims=True)
    return np.concatenate([c.ravel(), p.ravel(), p[1] - p[0]])


SETS = {"spam": spam, "srm": srm, "grid": grid}
