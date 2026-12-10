"""Animation QA metrics: how consistent frames are with each other.

The numbers are for finding mismatches quickly. Whether poses and anatomy are right cannot be measured; check by eye (zoomed image, GIF).
"""
from __future__ import annotations

import numpy as np

from . import cleanup


def _bbox(m: np.ndarray):
    ys = np.where(m.any(axis=1))[0]
    xs = np.where(m.any(axis=0))[0]
    return xs[0], ys[0], xs[-1] + 1, ys[-1] + 1


def _head_width(m: np.ndarray) -> int:
    x0, y0, x1, y1 = _bbox(m)
    top = m[y0:y0 + max(1, int((y1 - y0) * 0.25))]
    return max(int(np.where(r)[0][-1] - np.where(r)[0][0] + 1) for r in top if r.any())


def _head_x(m: np.ndarray) -> float:
    x0, y0, x1, y1 = _bbox(m)
    top = m[y0:y0 + max(1, int((y1 - y0) * 0.35))]
    return float(np.where(top)[1].mean())


def frame_stats(frames: list[np.ndarray]) -> list[dict]:
    out = []
    for f in frames:
        m = f[..., 3] > 0
        x0, y0, x1, y1 = _bbox(m)
        cols = np.unique(f[m][:, :3], axis=0)
        out.append({"w": int(x1 - x0), "h": int(y1 - y0), "top": int(y0), "ground": int(y1), "pixels": int(m.sum()),
                    "colors": int(len(cols)), "head_w": _head_width(m), "head_x": _head_x(m)})
    return out


def flips(a: np.ndarray, b: np.ndarray) -> float:
    """Share of dots that changed between two frames (over cells where either frame has the figure)."""
    ma, mb = a[..., 3] > 0, b[..., 3] > 0
    union = ma | mb
    diff = (ma != mb) | (union & np.any(a[..., :3] != b[..., :3], axis=-1))
    return float(diff.sum() / max(1, union.sum()))


def animation_qa(frames: list[np.ndarray], loop: bool = True) -> dict:
    st = frame_stats(frames)
    hw = np.array([s["head_w"] for s in st], float)
    px = np.array([s["pixels"] for s in st], float)
    gr = np.array([s["ground"] for s in st])
    hx = np.array([s["head_x"] for s in st])
    pairs = list(zip(frames[:-1], frames[1:])) + ([(frames[-1], frames[0])] if loop else [])
    fl = [flips(a, b) for a, b in pairs]
    allpx = np.concatenate([f[f[..., 3] > 0][:, :3] for f in frames])
    palette = np.unique(allpx, axis=0)
    # do frames use the same colors: the minimum, over frames, of the share of the full palette each frame uses
    share = min(s["colors"] for s in st) / max(1, len(palette))
    orph = []
    for f in frames:
        m = f[..., 3] > 0
        key = (f[..., 0].astype(np.int64) << 16) | (f[..., 1].astype(np.int64) << 8) | f[..., 2]
        idx = np.where(m, key, -1)
        orph.append(cleanup.orphan_mask(idx, cleanup.N8).sum() / max(1, m.sum()))
    return {
        "frames": len(frames),
        "palette": int(len(palette)),
        "palette_share_min": float(share),
        "head_w": [int(v) for v in hw],
        "head_w_spread": float(hw.max() - hw.min()),          # how many dots the hat/head width varies across frames (0–1 is good)
        "area_ratio": float(px.min() / px.max()),             # silhouette area min/max (0.85+ for moves with similar poses)
        "ground_spread": int(gr.max() - gr.min()),            # row spread of the lowest dot (0 for in-place moves)
        "head_x_spread": float(hx.max() - hx.min()),          # wobble of the head center x (1 or less for idle)
        "flips_mean": float(np.mean(fl)),                     # share of dots changed between neighboring frames
        "flips": [round(float(v), 3) for v in fl],
        "orphan_max": float(max(orph)),
    }


def fmt(q: dict) -> str:
    return (f"frames {q['frames']}  palette {q['palette']} colors (min per-frame use {q['palette_share_min']:.0%})  "
            f"head width {q['head_w']} (spread {q['head_w_spread']:.0f})  area ratio {q['area_ratio']:.2f}  "
            f"ground spread {q['ground_spread']}  head x wobble {q['head_x_spread']:.1f}  "
            f"changed dots {q['flips_mean']:.0%}  orphans {q['orphan_max']:.3f}")
