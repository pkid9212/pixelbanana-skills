"""Background removal. Generation requests always use a solid magenta (#FF00FF) or magenta checker background."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from .color import delta_e, rgb_to_oklab


def magenta_score(rgb: np.ndarray) -> np.ndarray:
    """Magenta-ness: min(R, B) - G. Both magenta checker colors score 190+; navy outlines, skin and cloth 30 or less."""
    r = rgb[..., 0].astype(np.int32)
    g = rgb[..., 1].astype(np.int32)
    b = rgb[..., 2].astype(np.int32)
    return np.minimum(r, b) - g


def magenta_bg_mask(rgb: np.ndarray, strength: int = 60) -> np.ndarray:
    r = rgb[..., 0].astype(np.int32)
    b = rgb[..., 2].astype(np.int32)
    return (magenta_score(rgb) > strength) & (np.abs(r - b) < 120)


def border_bg_mask(rgb: np.ndarray, tol_de: float = 8.0) -> np.ndarray:
    """Treat the border color as background, plus similar colors connected to the border (for solid non-magenta backgrounds)."""
    lab = rgb_to_oklab(rgb)
    border = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    bg = np.median(border, axis=0)
    close = delta_e(lab, bg) < tol_de
    lbl, _ = ndi.label(close)
    edge_ids = np.unique(np.concatenate([lbl[0], lbl[-1], lbl[:, 0], lbl[:, -1]]))
    edge_ids = edge_ids[edge_ids > 0]
    return np.isin(lbl, edge_ids)


def green_score(rgb: np.ndarray) -> np.ndarray:
    """Green-ness: G - max(R, B). Pure green backgrounds score 200+."""
    r = rgb[..., 0].astype(np.int32)
    g = rgb[..., 1].astype(np.int32)
    b = rgb[..., 2].astype(np.int32)
    return g - np.maximum(r, b)


def green_bg_mask(rgb: np.ndarray, strength: int = 70) -> np.ndarray:
    return green_score(rgb) > strength


def detect_key(rgb: np.ndarray) -> str:
    """Pick the background type from the border color: 'magenta' | 'green' | 'border' (any other solid color)."""
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])[None]
    if np.mean(magenta_bg_mask(border)) > 0.6:
        return "magenta"
    if np.mean(green_bg_mask(border)) > 0.6:
        return "green"
    return "border"


def background_mask(rgb: np.ndarray, mode: str = "auto") -> np.ndarray:
    """True = background. Figures with skin or red cloth tend to get pink-tinted hands on magenta, so green (#00FF00) works better for them."""
    if mode == "auto":
        mode = detect_key(rgb)
    if mode == "magenta":
        return magenta_bg_mask(rgb)
    if mode == "green":
        return green_bg_mask(rgb)
    return border_bg_mask(rgb)


def drop_specks(fg: np.ndarray, min_area: int) -> np.ndarray:
    """Remove small detached pieces."""
    lbl, n = ndi.label(fg, structure=np.ones((3, 3), bool))
    if n == 0:
        return fg
    area = ndi.sum(fg, lbl, index=np.arange(1, n + 1))
    keep = np.concatenate([[False], area >= min_area])
    return keep[lbl]


def bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    """(x0, y0, x1, y1), with x1 and y1 exclusive."""
    ys = np.where(mask.any(axis=1))[0]
    xs = np.where(mask.any(axis=0))[0]
    if len(ys) == 0:
        return 0, 0, 0, 0
    return int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1
