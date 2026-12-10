"""Palette: color reduction (weighted k-means, merging close colors), palette mapping, one palette across frames."""
from __future__ import annotations

import numpy as np

from .color import delta_e, oklab_to_rgb, rgb_to_oklab


def unique_colors(rgb: np.ndarray, mask: np.ndarray | None = None):
    """(colors uint8 (n,3), counts (n,), pixel → color index (inside mask only))."""
    px = rgb[mask] if mask is not None else rgb.reshape(-1, 3)
    px = np.ascontiguousarray(px[:, :3])
    key = (px[:, 0].astype(np.uint32) << 16) | (px[:, 1].astype(np.uint32) << 8) | px[:, 2]
    uniq, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    cols = np.stack([(uniq >> 16) & 255, (uniq >> 8) & 255, uniq & 255], axis=1).astype(np.uint8)
    return cols, cnt, inv


def kmeans_oklab(lab: np.ndarray, weights: np.ndarray, k: int, iters: int = 24, seed: int = 0):
    """Weighted k-means (OKLab). Returns: centers (k,3), center index of each point."""
    n = len(lab)
    k = min(k, n)
    rng = np.random.default_rng(seed)
    w = weights.astype(np.float64)
    # k-means++ initialization (weighted)
    centers = np.empty((k, 3))
    centers[0] = lab[np.argmax(w)]
    d2 = np.sum((lab - centers[0]) ** 2, axis=1)
    for i in range(1, k):
        p = d2 * w
        s = p.sum()
        centers[i] = lab[rng.choice(n, p=p / s)] if s > 0 else lab[rng.integers(n)]
        d2 = np.minimum(d2, np.sum((lab - centers[i]) ** 2, axis=1))
    assign = np.zeros(n, np.int64)
    for _ in range(iters):
        d = ((lab[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        new = d.argmin(axis=1)
        if np.array_equal(new, assign) and _ > 0:
            break
        assign = new
        for j in range(k):
            m = assign == j
            if m.any():
                centers[j] = np.average(lab[m], axis=0, weights=w[m])
    return centers, assign


def merge_close(lab: np.ndarray, weights: np.ndarray, merge_de: float = 6.0, max_colors: int | None = None,
                protect_de: float = 0.0):
    """Merge colors closest-first (keep the more-used color instead of a weighted mean, so colors do not get muddy).

    merge_de: keep merging color pairs closer than this.
    max_colors: if there are still more colors than this, merge the closest pairs further.
    protect_de: colors at least this far from every other color are not merged in the max_colors step (protects small accents like eye glints).
    Returns: remaining colors in OKLab (m,3), weights (m,), original color → remaining color index (n,)
    """
    lab = np.asarray(lab, np.float64).copy()
    w = np.asarray(weights, np.float64).copy()
    n = len(lab)
    parent = np.arange(n)
    alive = np.ones(n, bool)
    d = delta_e(lab[:, None, :], lab[None, :, :])
    np.fill_diagonal(d, np.inf)

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    while alive.sum() > 1:
        sub = np.where(alive)[0]
        dd = d[np.ix_(sub, sub)]
        flat = np.argmin(dd)
        a, b = np.unravel_index(flat, dd.shape)
        dist = dd[a, b]
        over = max_colors is not None and alive.sum() > max_colors
        if dist > merge_de and not over:
            break
        if dist > merge_de and over and protect_de > 0:
            # protect: skip colors whose nearest neighbor is farther than protect_de and try the next candidate
            order = np.argsort(dd, axis=None)
            picked = False
            for f in order:
                a, b = np.unravel_index(f, dd.shape)
                if a >= b:
                    continue
                if dd[a, b] == np.inf:
                    break
                na = np.min(dd[a])
                nb = np.min(dd[b])
                if min(na, nb) >= protect_de:
                    continue
                picked = True
                break
            if not picked:
                break
        i, j = sub[a], sub[b]
        keep, drop = (i, j) if w[i] >= w[j] else (j, i)
        # the remaining color is pulled only slightly toward the merged one
        t = w[drop] / (w[keep] + w[drop])
        lab[keep] = lab[keep] * (1 - 0.35 * t) + lab[drop] * (0.35 * t)
        w[keep] += w[drop]
        alive[drop] = False
        parent[drop] = keep
        d[drop, :] = np.inf
        d[:, drop] = np.inf
        nd = delta_e(lab[keep][None, :], lab)
        nd[~alive] = np.inf
        nd[keep] = np.inf
        d[keep, :] = nd
        d[:, keep] = nd
    roots = np.array([find(i) for i in range(n)])
    kept = np.where(alive)[0]
    remap = {r: k for k, r in enumerate(kept)}
    return lab[kept], w[kept], np.array([remap[r] for r in roots])


def reduce_colors(rgb: np.ndarray, mask: np.ndarray | None = None, max_colors: int = 24, merge_de: float = 5.0,
                  pre_k: int = 64, protect_de: float = 18.0, seed: int = 0):
    """Reduce the colors of an image (or inside mask). Returns: palette uint8 (m,3), index image (H,W) int (-1 outside mask)."""
    h, w = rgb.shape[:2]
    if mask is None:
        mask = np.ones((h, w), bool)
    cols, cnt, inv = unique_colors(rgb, mask)
    lab = rgb_to_oklab(cols)
    if len(cols) > pre_k:
        centers, assign = kmeans_oklab(lab, cnt, pre_k, seed=seed)
        cw = np.bincount(assign, weights=cnt, minlength=len(centers))
        ok = cw > 0
        remap0 = np.cumsum(ok) - 1
        centers, cw, assign = centers[ok], cw[ok], remap0[assign]
    else:
        centers, cw, assign = lab, cnt.astype(np.float64), np.arange(len(cols))
    pal_lab, pal_w, remap = merge_close(centers, cw, merge_de=merge_de, max_colors=max_colors, protect_de=protect_de)
    order = np.argsort(pal_lab[:, 0])  # dark colors first
    rank = np.empty(len(order), np.int64)
    rank[order] = np.arange(len(order))
    idx = np.full((h, w), -1, np.int64)
    idx[mask] = rank[remap[assign[inv]]]
    return oklab_to_rgb(pal_lab[order]), idx


def map_to_palette(rgb: np.ndarray, palette: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Map each pixel to the index of the nearest palette color. -1 outside mask."""
    h, w = rgb.shape[:2]
    if mask is None:
        mask = np.ones((h, w), bool)
    cols, _, inv = unique_colors(rgb, mask)
    d = delta_e(rgb_to_oklab(cols)[:, None, :], rgb_to_oklab(np.asarray(palette, np.uint8))[None, :, :])
    idx = np.full((h, w), -1, np.int64)
    idx[mask] = d.argmin(axis=1)[inv]
    return idx


def render_indexed(idx: np.ndarray, palette: np.ndarray) -> np.ndarray:
    """Index image → RGBA uint8 (index -1 = transparent)."""
    pal = np.asarray(palette, np.uint8)
    out = np.zeros(idx.shape + (4,), np.uint8)
    m = idx >= 0
    out[m, :3] = pal[idx[m]]
    out[m, 3] = 255
    return out

