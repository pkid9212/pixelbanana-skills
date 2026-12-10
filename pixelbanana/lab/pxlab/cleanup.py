"""Pixel art cleanup: orphan dots, background-tinted edges, detached pieces, outline filling."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from .color import delta_e, rgb_to_oklab

N4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]
N8 = N4 + [(-1, -1), (-1, 1), (1, -1), (1, 1)]


def _shift(a: np.ndarray, dy: int, dx: int, fill) -> np.ndarray:
    out = np.full_like(a, fill)
    h, w = a.shape[:2]
    ys = slice(max(0, dy), min(h, h + dy))
    xs = slice(max(0, dx), min(w, w + dx))
    yd = slice(max(0, -dy), min(h, h - dy))
    xd = slice(max(0, -dx), min(w, w - dx))
    out[ys, xs] = a[yd, xd]
    return out


def orphan_mask(idx: np.ndarray, neighbors=N4) -> np.ndarray:
    """Dots with no neighbor of the same color (transparent excluded)."""
    same = np.zeros(idx.shape, bool)
    for dy, dx in neighbors:
        same |= _shift(idx, dy, dx, -2) == idx
    return (idx >= 0) & ~same


def remove_orphans(idx: np.ndarray, palette: np.ndarray, keep_de: float = 22.0, passes: int = 2) -> np.ndarray:
    """Replace orphan dots with the most common neighbor color.

    keep_de: a dot that differs from every neighbor by more than this is kept as deliberate (eye glint, button).
    """
    idx = idx.copy()
    lab = rgb_to_oklab(np.asarray(palette, np.uint8))
    for _ in range(passes):
        orph = orphan_mask(idx, N8)
        ys, xs = np.where(orph)
        changed = 0
        for y, x in zip(ys, xs):
            neigh = []
            for dy, dx in N4:
                yy, xx = y + dy, x + dx
                if 0 <= yy < idx.shape[0] and 0 <= xx < idx.shape[1] and idx[yy, xx] >= 0:
                    neigh.append(idx[yy, xx])
            if not neigh:
                idx[y, x] = -1  # floating dot
                changed += 1
                continue
            d = delta_e(lab[idx[y, x]], lab[np.array(neigh)])
            if d.min() >= keep_de:
                continue
            vals, cnt = np.unique(neigh, return_counts=True)
            # most common neighbor; on ties, the closer color
            best = max(zip(vals, cnt), key=lambda vc: (vc[1], -delta_e(lab[idx[y, x]], lab[vc[0]])))
            idx[y, x] = best[0]
            changed += 1
        if changed == 0:
            break
    return idx


def drop_small_islands(idx: np.ndarray, min_area: int = 4) -> np.ndarray:
    """Remove small pieces detached from the main body."""
    fg = idx >= 0
    lbl, n = ndi.label(fg, structure=np.ones((3, 3), bool))
    if n <= 1:
        return idx
    area = ndi.sum(fg, lbl, index=np.arange(1, n + 1))
    keep = np.concatenate([[False], area >= min_area])
    out = idx.copy()
    out[~keep[lbl]] = -1
    return out


def defringe(idx: np.ndarray, palette: np.ndarray, outline_index: int | None = None, mag_thr: int = 25) -> np.ndarray:
    """Turn edge dots tinted by a magenta/green background into the outline color (the darkest color)."""
    pal = np.asarray(palette, np.int32)
    mag = np.minimum(pal[:, 0], pal[:, 2]) - pal[:, 1]
    grn = pal[:, 1] - np.maximum(pal[:, 0], pal[:, 2])
    tinted = (mag > mag_thr) | (grn > mag_thr)
    if not tinted.any():
        return idx
    if outline_index is None:
        outline_index = int(np.argmin(rgb_to_oklab(np.asarray(palette, np.uint8))[:, 0]))
    out = idx.copy()
    edge = np.zeros(idx.shape, bool)
    for dy, dx in N4:
        edge |= _shift(idx, dy, dx, -1) < 0
    m = (idx >= 0) & edge & tinted[np.clip(idx, 0, None)]
    out[m] = outline_index
    return out


def outline_coverage(idx: np.ndarray, palette: np.ndarray, dark_l: float = 0.42):
    """Share of dark (outline) colors among silhouette edge dots, and the edge mask."""
    fg = idx >= 0
    edge = np.zeros(idx.shape, bool)
    for dy, dx in N4:
        edge |= _shift(idx, dy, dx, -1) < 0
    edge &= fg
    L = rgb_to_oklab(np.asarray(palette, np.uint8))[:, 0]
    dark = np.zeros(idx.shape, bool)
    dark[fg] = L[idx[fg]] < dark_l
    return float((dark & edge).sum() / max(1, edge.sum())), edge


def close_outline(idx: np.ndarray, palette: np.ndarray, outline_index: int | None = None, min_cov: float = 0.7,
                  dark_l: float = 0.42) -> np.ndarray:
    """In mostly outlined images, fill missing edge dots with the outline color (styles without outlines are left alone)."""
    cov, edge = outline_coverage(idx, palette, dark_l)
    if cov < min_cov:
        return idx
    L = rgb_to_oklab(np.asarray(palette, np.uint8))[:, 0]
    if outline_index is None:
        outline_index = int(np.argmin(L))
    out = idx.copy()
    m = edge & (L[np.clip(idx, 0, None)] >= dark_l)
    out[m] = outline_index
    return out


def clean(idx: np.ndarray, palette: np.ndarray, orphans: bool = True, islands: int = 4, fringe: bool = True,
          close: bool = False) -> np.ndarray:
    out = idx
    if fringe:
        out = defringe(out, palette)
    if islands:
        out = drop_small_islands(out, islands)
    if orphans:
        out = remove_orphans(out, palette)
    if close:
        out = close_outline(out, palette)
    return out
