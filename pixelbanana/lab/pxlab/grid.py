"""Grid detection: find the dot size (pitch) and grid lines in AI-drawn pixel-style images.

Grids in AI images (1) are not integer sized (e.g. 19.6 px) and (2) drift slightly across the image.
So it works in two steps:
  1. Find the dot size from the autocorrelation of the edge profile (how many color edges each column/row has).
  2. Place grid lines along edge-heavy positions with dynamic programming (spacing may vary within dot size ±τ).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi

from .color import rgb_to_oklab


def edge_profiles(rgb: np.ndarray, weight: np.ndarray | None = None, thr_de: float = 4.0):
    """(column profile of length W+1, row profile of length H+1). Value = amount of color edge on that boundary line.

    weight (H,W): weight applied when counting edges (e.g. 1 only in the figure area).
    """
    lab = rgb_to_oklab(rgb)
    h, w = lab.shape[:2]
    dx = np.linalg.norm(lab[:, 1:] - lab[:, :-1], axis=2) * 100.0  # edge x = 1..W-1
    dy = np.linalg.norm(lab[1:] - lab[:-1], axis=2) * 100.0
    # blurred edges span two or three pixels → keep only horizontal local maxima to collapse them to one position
    ex = np.where((dx > thr_de) & (dx >= ndi.maximum_filter1d(dx, 3, axis=1)), np.minimum(dx, 30.0), 0.0)
    ey = np.where((dy > thr_de) & (dy >= ndi.maximum_filter1d(dy, 3, axis=0)), np.minimum(dy, 30.0), 0.0)
    if weight is not None:
        ex = ex * np.maximum(weight[:, 1:], weight[:, :-1])
        ey = ey * np.maximum(weight[1:], weight[:-1])
    px = np.zeros(w + 1)
    py = np.zeros(h + 1)
    px[1:w] = ex.sum(axis=0)
    py[1:h] = ey.sum(axis=1)
    return px, py


def _interp(a: np.ndarray, x: np.ndarray) -> np.ndarray:
    return np.interp(x, np.arange(len(a)), a, left=0.0, right=0.0)


def estimate_pitch(profile: np.ndarray, pmin: float = 3.0, pmax: float = 48.0, harmonics: int = 5):
    """Period of the edge profile. Returns: (dot size, confidence 0–1, candidate curve (p, score))."""
    prof = ndi.gaussian_filter1d(profile.astype(np.float64), 0.8)
    prof = prof - prof.mean()
    n = len(prof)
    ac = np.correlate(prof, prof, mode="full")[n - 1:]
    ac = ac / (ac[0] + 1e-9)
    # correct for the shrinking overlap length
    ac = ac * n / np.maximum(n - np.arange(n), 1)
    ps = np.arange(pmin, pmax, 0.02)
    score = np.zeros_like(ps)
    for i, p in enumerate(ps):
        m = np.arange(1, harmonics + 1) * p
        m = m[m < n * 0.5]
        if len(m) == 0:
            continue
        score[i] = _interp(ac, m).mean()
    best = score.max()
    if best <= 0:
        return float(pmin), 0.0, (ps, score)
    # multiples (2p, 3p) score the same → pick the peak with the smallest period among those ≥ 85% of the best
    cand = np.where(score >= best * 0.85)[0]
    first = cand[0]
    j = first
    while j + 1 < len(ps) and score[j + 1] >= score[j]:
        j += 1
    return float(ps[j]), float(np.clip(score[j], 0, 1)), (ps, score)


def fit_lines(profile: np.ndarray, pitch: float, tol: float = 0.22, stiffness: float = 0.6) -> np.ndarray:
    """Grid line positions following the peaks of the edge profile (integers, including 0 and the end)."""
    n = len(profile) - 1  # image width
    prof = ndi.gaussian_filter1d(profile.astype(np.float64), 0.6)
    scale = np.percentile(prof[prof > 0], 95) if np.any(prof > 0) else 1.0
    prof = np.minimum(prof / (scale + 1e-9), 1.5)
    dmin = max(1, int(np.floor(pitch * (1 - tol))))
    dmax = max(dmin + 1, int(np.ceil(pitch * (1 + tol))))
    steps = np.arange(dmin, dmax + 1)
    pen = stiffness * ((steps - pitch) / (pitch * tol)) ** 2
    best = np.full(n + 1, -np.inf)
    prev = np.full(n + 1, -1, np.int64)
    best[: dmax + 1] = prof[: dmax + 1]  # the first line can be anywhere
    for x in range(dmin, n + 1):
        src = x - steps
        ok = src >= 0
        if not ok.any():
            continue
        cand = best[src[ok]] - pen[ok]
        k = int(np.argmax(cand))
        val = cand[k] + prof[x]
        if val > best[x]:
            best[x] = val
            prev[x] = src[ok][k]
    end = int(np.argmax(best[max(0, n - dmax):])) + max(0, n - dmax)
    lines = [end]
    while prev[lines[-1]] >= 0:
        lines.append(int(prev[lines[-1]]))
    lines = lines[::-1]
    # extend to both image ends at the same spacing
    step = int(round(pitch))
    while lines[0] - step >= -step // 2 and lines[0] > 0:
        lines.insert(0, max(0, lines[0] - step))
    while lines[-1] < n:
        lines.append(min(n, lines[-1] + step))
    out = np.unique(np.array(lines, np.int64))
    # drop cells at either end that are too thin
    if len(out) > 2 and out[1] - out[0] < pitch * 0.5:
        out = out[1:]
    if len(out) > 2 and out[-1] - out[-2] < pitch * 0.5:
        out = out[:-1]
    return out


def uniform_lines(length: int, pitch: float, phase: float = 0.0) -> np.ndarray:
    """Evenly spaced grid lines (rounded to integer positions)."""
    k0 = int(np.floor(-phase / pitch))
    xs = phase + pitch * np.arange(k0, int(np.ceil((length - phase) / pitch)) + 1)
    xs = np.unique(np.clip(np.rint(xs), 0, length).astype(np.int64))
    return xs


def best_phase(profile: np.ndarray, pitch: float) -> float:
    """Offset of an evenly spaced grid at which the most edges fall on grid lines."""
    prof = ndi.gaussian_filter1d(profile.astype(np.float64), 0.8)
    n = len(prof)
    phases = np.arange(0, pitch, 0.1)
    best, arg = -1.0, 0.0
    for ph in phases:
        s = _interp(prof, np.arange(ph, n, pitch)).sum()
        if s > best:
            best, arg = s, ph
    return float(arg)


@dataclass
class Grid:
    xs: np.ndarray  # vertical grid line x positions (cells + 1)
    ys: np.ndarray
    pitch_x: float
    pitch_y: float
    conf_x: float
    conf_y: float
    candidates: list = None  # (pitch_x, pitch_y, share_x, share_y) candidate check log

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.ys) - 1, len(self.xs) - 1

    def describe(self) -> str:
        return (f"pitch {self.pitch_x:.2f}×{self.pitch_y:.2f} px, conf {self.conf_x:.2f}/{self.conf_y:.2f}, "
                f"cells {self.shape[1]}×{self.shape[0]}")


def pitch_candidates(profile: np.ndarray, pmin: float, pmax: float, top: int = 6) -> list[float]:
    """Peaks of the autocorrelation score (dot size candidates)."""
    _, _, (ps, score) = estimate_pitch(profile, pmin, pmax)
    peaks = [i for i in range(1, len(ps) - 1) if score[i] > score[i - 1] and score[i] >= score[i + 1] and score[i] > 0.1]
    peaks.sort(key=lambda i: -score[i])
    return [float(ps[i]) for i in peaks[:top]]


def line_share(profile: np.ndarray, lines: np.ndarray, pitch: float, reach: int = 1) -> float:
    """Share of color edges on grid lines (±reach px), minus the share expected by chance, scaled to 0–1."""
    near = np.zeros(len(profile), bool)
    for d in range(-reach, reach + 1):
        near[np.clip(lines + d, 0, len(profile) - 1)] = True
    share = profile[near].sum() / max(profile.sum(), 1e-9)
    chance = near.mean()
    return float((share - chance) / max(1e-9, 1.0 - chance))


def _refine(profile: np.ndarray, pitch: float, span: float = 0.04) -> float:
    """The value with the highest autocorrelation score around a candidate size (±span)."""
    p, _, _ = estimate_pitch(profile, pitch * (1 - span), pitch * (1 + span))
    return p


def detect_grid(rgb: np.ndarray, weight: np.ndarray | None = None, pmin: float = 4.0, pmax: float = 48.0,
                pitch: float | tuple[float, float] | None = None, elastic: bool = True, tol: float = 0.15) -> Grid:
    """Find the grid in an image. If pitch is given, only fit lines around that size.

    For each candidate (autocorrelation peaks, their 2× and 3×, and halves), place grid lines and measure the share of color edges on them.
    Half sizes (p/2) also score high, so pick the largest candidate within 88% of the best share.
    """
    px, py = edge_profiles(rgb, weight)
    info = []
    if pitch is None:
        base = pitch_candidates(px, pmin, pmax) + pitch_candidates(py, pmin, pmax)
        cands = set()
        for c in base:
            for m in (0.5, 1.0, 2.0, 3.0):
                if pmin <= c * m <= pmax:
                    cands.add(round(c * m, 1))
        # merge close candidates (within 3%)
        uniq: list[float] = []
        for c in sorted(cands):
            if not uniq or c > uniq[-1] * 1.03:
                uniq.append(c)
        for c in uniq:
            cx, cy = _refine(px, c), _refine(py, c)
            sx = line_share(px, fit_lines(px, cx, tol), cx)
            sy = line_share(py, fit_lines(py, cy, tol), cy)
            info.append((cx, cy, sx, sy))
        best = max(sx + sy for _, _, sx, sy in info)
        good = [t for t in info if t[2] + t[3] >= best * 0.88]
        p_x, p_y, c_x, c_y = max(good, key=lambda t: t[0])
    else:
        p_x, p_y = (pitch, pitch) if np.isscalar(pitch) else pitch
        p_x, p_y = _refine(px, p_x), _refine(py, p_y)
        c_x = line_share(px, fit_lines(px, p_x, tol), p_x)
        c_y = line_share(py, fit_lines(py, p_y, tol), p_y)
    if elastic:
        xs = fit_lines(px, p_x, tol)
        ys = fit_lines(py, p_y, tol)
    else:
        xs = uniform_lines(rgb.shape[1], p_x, best_phase(px, p_x))
        ys = uniform_lines(rgb.shape[0], p_y, best_phase(py, p_y))
    g = Grid(xs, ys, p_x, p_y, c_x, c_y)
    g.candidates = info
    return g

