"""Pick one color per grid cell to make true pixel art (1 px = 1 dot)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import bg as bgmod
from .color import rgb_to_oklab
from .grid import Grid, detect_grid
from .palette import kmeans_oklab, map_to_palette, reduce_colors, render_indexed, unique_colors


def _global_index(rgb: np.ndarray, k: int = 48, seed: int = 0):
    """Index image of the whole image coarsely split into k colors (for the majority vote inside cells)."""
    h, w = rgb.shape[:2]
    # group by colors truncated to 5 bits first to cut the count
    q = (rgb[..., :3] >> 3).astype(np.uint8)
    cols, cnt, inv = unique_colors(q)
    lab = rgb_to_oklab((cols.astype(np.int32) << 3) + 4)
    centers, assign = kmeans_oklab(lab, cnt, k, seed=seed)
    return assign[inv].reshape(h, w), len(centers)


def sample_cells(rgb: np.ndarray, grid: Grid, bg_mask: np.ndarray | None = None, method: str = "mode",
                 inset: float = 0.2, bg_share: float = 0.5, k_global: int = 48):
    """One color per grid cell. Returns: RGBA uint8 (cell rows, cell cols, 4), cell purity (rows, cols) 0–1.

    method:
      center  color at the cell center
      mean    mean of the cell interior (bleeding gets mixed in; for comparison)
      median  per-channel median
      mode    median of the largest color cluster in the cell interior (clusters from splitting the whole image into k colors)
    inset: discard this fraction at the cell edges and look only inside (avoids edge bleeding).
    purity = share of interior pixels held by the largest color cluster.
    """
    xs, ys = grid.xs, grid.ys
    rows, cols = len(ys) - 1, len(xs) - 1
    out = np.zeros((rows, cols, 4), np.uint8)
    purity = np.ones((rows, cols))
    gidx, nk = _global_index(rgb, k_global)
    rgb3 = rgb[..., :3]
    for r in range(rows):
        y0, y1 = int(ys[r]), int(ys[r + 1])
        iy = max(0, int(round((y1 - y0) * inset)))
        ya, yb = y0 + iy, max(y0 + iy + 1, y1 - iy)
        for c in range(cols):
            x0, x1 = int(xs[c]), int(xs[c + 1])
            ix = max(0, int(round((x1 - x0) * inset)))
            xa, xb = x0 + ix, max(x0 + ix + 1, x1 - ix)
            if bg_mask is not None:
                b = bg_mask[ya:yb, xa:xb]
                if b.mean() > bg_share:
                    # background cell. purity = share held by the background
                    purity[r, c] = b.mean()
                    continue
                keep = ~b
            else:
                keep = None
            block = rgb3[ya:yb, xa:xb]
            gi = gidx[ya:yb, xa:xb]
            if keep is not None and keep.any() and not keep.all():
                px = block[keep]
                gv = gi[keep]
            else:
                px = block.reshape(-1, 3)
                gv = gi.reshape(-1)
            cnt = np.bincount(gv, minlength=nk)
            top = int(cnt.argmax())
            purity[r, c] = cnt[top] / max(1, len(gv)) * (1.0 if keep is None else keep.mean())
            if method == "center":
                col = rgb3[(y0 + y1) // 2, (x0 + x1) // 2]
            elif method == "mean":
                col = px.mean(axis=0)
            elif method == "median":
                col = np.median(px, axis=0)
            else:
                col = np.median(px[gv == top], axis=0)
            out[r, c, :3] = np.clip(np.rint(col), 0, 255)
            out[r, c, 3] = 255
    return out, purity


@dataclass
class PixelizeResult:
    rgba: np.ndarray            # before color reduction (raw cell colors)
    indexed: np.ndarray         # index image (-1 = transparent)
    palette: np.ndarray         # (n, 3) uint8
    grid: Grid
    purity: np.ndarray
    info: dict = field(default_factory=dict)

    @property
    def image(self) -> np.ndarray:
        return render_indexed(self.indexed, self.palette)


def pixelize(rgb: np.ndarray, pitch: float | None = None, elastic: bool = True, method: str = "mode",
             max_colors: int = 24, merge_de: float = 5.0, palette: np.ndarray | None = None,
             bg_mode: str = "auto", fg_only_edges: bool = True, pmin: float = 4.0, pmax: float = 48.0,
             inset: float = 0.2, tol: float = 0.15) -> PixelizeResult:
    """One AI pixel-style image → true pixel art.

    With pitch=None the dot size is found from the image. If palette is given, only those colors are used (to match colors across frames).
    """
    rgb = np.ascontiguousarray(rgb[..., :3])
    bgm = bgmod.background_mask(rgb, bg_mode)
    weight = None
    if fg_only_edges:
        # look only at figure edges: the checker background grid may differ from the figure's grid
        from scipy import ndimage as ndi
        weight = ndi.binary_dilation(~bgm, iterations=2).astype(np.float64)
    grid = detect_grid(rgb, weight, pmin=pmin, pmax=pmax, pitch=pitch, elastic=elastic, tol=tol)
    rgba, purity = sample_cells(rgb, grid, bgm, method=method, inset=inset)
    fg = rgba[..., 3] > 0
    if palette is None:
        pal, idx = reduce_colors(rgba[..., :3], fg, max_colors=max_colors, merge_de=merge_de)
    else:
        pal = np.asarray(palette, np.uint8)
        idx = map_to_palette(rgba[..., :3], pal, fg)
    info = {
        "pitch": (grid.pitch_x, grid.pitch_y),
        "conf": (grid.conf_x, grid.conf_y),
        "cells": grid.shape[::-1],
        "purity_fg": float(purity[fg].mean()) if fg.any() else 0.0,
        "colors": int(len(pal)),
    }
    return PixelizeResult(rgba, idx, pal, grid, purity, info)


def pixelize_to_height(rgb: np.ndarray, target_h: int, **kw) -> PixelizeResult:
    """Shrink a gridless image (illustration) so the figure is target_h dots tall (evenly spaced grid)."""
    rgb = np.ascontiguousarray(rgb[..., :3])
    bgm = bgmod.background_mask(rgb, kw.get("bg_mode", "auto"))
    fg = bgmod.drop_specks(~bgm, 64)
    x0, y0, x1, y1 = bgmod.bbox(fg)
    pitch = (y1 - y0) / float(target_h)
    kw.setdefault("elastic", False)
    return pixelize(rgb, pitch=pitch, **kw)

