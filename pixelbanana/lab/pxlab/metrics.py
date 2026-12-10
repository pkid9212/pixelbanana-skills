"""Numeric QA.

Source side (how truly gridded the large AI image is):
  purity      cell purity: how much of the cell interior one color cluster fills (mean over figure cells)
  on_grid     share of color edges on grid lines (± tolerance)
  loss_de     mean color difference between the source and the pixelized result scaled back up (per pixel)
  loss_blur   color difference seen from a distance (both blurred before comparing)
Result side (is the pixel art clean):
  colors, orphan (share of orphan dots), outline (share of outlined edges), jaggy (share of uneven staircase edges)
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from .color import delta_e, rgb_to_oklab
from .grid import Grid, edge_profiles


def reconstruct(rgba_cells: np.ndarray, grid: Grid, shape: tuple[int, int]) -> np.ndarray:
    """Scale a cell-color image back up along the grid → RGBA at source size."""
    xs, ys = grid.xs, grid.ys
    col_of = np.clip(np.searchsorted(xs, np.arange(shape[1]), side="right") - 1, 0, len(xs) - 2)
    row_of = np.clip(np.searchsorted(ys, np.arange(shape[0]), side="right") - 1, 0, len(ys) - 2)
    return rgba_cells[row_of[:, None], col_of[None, :]]


def source_metrics(rgb: np.ndarray, bg_mask: np.ndarray, grid: Grid, rgba_cells: np.ndarray, purity: np.ndarray,
                   tol_frac: float = 0.12) -> dict:
    h, w = rgb.shape[:2]
    rec = reconstruct(rgba_cells, grid, (h, w))
    fg_src = ~bg_mask
    fg_rec = rec[..., 3] > 0
    both = fg_src & fg_rec
    lab_s = rgb_to_oklab(rgb[..., :3])
    lab_r = rgb_to_oklab(rec[..., :3])
    de = delta_e(lab_s, lab_r)
    # silhouette mismatches (figure on one side only) count as large loss
    mism = fg_src ^ fg_rec
    union = fg_src | fg_rec
    loss = (de[both].sum() + 40.0 * mism.sum()) / max(1, union.sum())
    sig = max(1.0, 0.5 * (grid.pitch_x + grid.pitch_y) * 0.6)
    bl_s = ndi.gaussian_filter(lab_s, (sig, sig, 0))
    bl_r = ndi.gaussian_filter(np.where(fg_rec[..., None], lab_r, lab_s), (sig, sig, 0))
    loss_blur = float(delta_e(bl_s, bl_r)[union].mean())
    # share of color edges on grid lines (around the figure only)
    weight = ndi.binary_dilation(fg_src, iterations=2).astype(np.float64)
    px, py = edge_profiles(rgb, weight)

    def on_lines(prof, lines, pitch):
        tol = max(1, int(round(pitch * tol_frac)))
        near = np.zeros(len(prof), bool)
        for d in range(-tol, tol + 1):
            pos = np.clip(lines + d, 0, len(prof) - 1)
            near[pos] = True
        return prof[near].sum() / max(1e-9, prof.sum()), near.mean()

    ox, cx = on_lines(px, grid.xs, grid.pitch_x)
    oy, cy = on_lines(py, grid.ys, grid.pitch_y)
    fgc = rgba_cells[..., 3] > 0
    aa = float((de[both] > 6.0).mean()) if both.any() else 0.0
    return {
        "purity": float(purity[fgc].mean()) if fgc.any() else 0.0,
        "on_grid": float((ox + oy) / 2),
        "on_grid_chance": float((cx + cy) / 2),
        "loss_de": float(loss),
        "loss_blur": loss_blur,
        "offcolor": aa,  # share of figure pixels clearly different from their cell color (bleeding, other colors inside a cell)
        "sil_mismatch": float(mism.sum() / max(1, union.sum())),
    }


def fmt(d: dict) -> str:
    parts = []
    for k, v in d.items():
        if isinstance(v, float):
            parts.append(f"{k}={v:.3f}")
        else:
            parts.append(f"{k}={v}")
    return "  ".join(parts)
