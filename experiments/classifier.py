"""Ensemble of Fisher linear discriminants (Kodovsky, Fridrich, Holub 2012)."""
import numpy as np


def _fld(a, b):
    ma, mb = a.mean(0), b.mean(0)
    A, B = a - ma, b - mb
    S = A.T @ A / len(a) + B.T @ B / len(b)
    S[np.diag_indices_from(S)] += 1e-6 * np.trace(S) / len(S) + 1e-12
    w = np.linalg.solve(S, mb - ma)
    pa, pb = a @ w, b @ w
    v = np.sort(np.concatenate([pa, pb]))          # threshold: min training error
    fa = 1 - np.searchsorted(np.sort(pa), v, side="right") / len(pa)
    md = np.searchsorted(np.sort(pb), v, side="right") / len(pb)
    return w, v[np.argmin(fa + md)]


def _train(c, s, dim, L, g):
    n, D = c.shape
    votes = np.zeros((2, n))
    seen = np.zeros(n)
    base = []
    for _ in range(L):
        f = g.choice(D, min(dim, D), replace=False)
        i = g.integers(0, n, n)
        w, t = _fld(c[i][:, f], s[i][:, f])
        base.append((f, w, t))
        o = np.setdiff1d(np.arange(n), i)
        votes[0, o] += np.where(c[o][:, f] @ w > t, 1, -1)
        votes[1, o] += np.where(s[o][:, f] @ w > t, 1, -1)
        seen[o] += 1
    ok = seen > 0
    oob = ((votes[0, ok] >= 0).mean() + (votes[1, ok] < 0).mean()) / 2
    return base, oob


def detect(cover, stego, seed, dims=(100, 300, 600), L=51):
    """Split images in half, train, return test P_E and the test votes."""
    g = np.random.default_rng(seed)
    perm = g.permutation(len(cover))
    tr, te = perm[:len(perm) // 2], perm[len(perm) // 2:]
    mu, sd = cover[tr].mean(0), cover[tr].std(0)
    keep = sd > 1e-12
    c, s = ((x[:, keep] - mu[keep]) / sd[keep] for x in (cover, stego))
    c, s = c.astype(np.float64), s.astype(np.float64)
    dims = sorted({min(d, int(keep.sum())) for d in dims})
    base = min((_train(c[tr], s[tr], d, L, g) for d in dims), key=lambda b: b[1])[0]
    vc = sum(np.where(c[te][:, f] @ w > t, 1, -1) for f, w, t in base)
    vs = sum(np.where(s[te][:, f] @ w > t, 1, -1) for f, w, t in base)
    levels = np.arange(-L - 1, L + 1)
    pe = min(((vc > t).mean() + (vs <= t).mean()) / 2 for t in levels)
    return pe, ((vc > 0).mean() + (vs <= 0).mean()) / 2
