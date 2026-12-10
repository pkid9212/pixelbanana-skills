"""Sprite sheet previews: animated GIF and a contact strip."""
from __future__ import annotations

import numpy as np
from PIL import Image


def save_gif(frames: list[np.ndarray], path, scale: int = 6, ms: int | list[int] = 100, bg=(112, 118, 136)) -> None:
    """Scale up RGBA frames into a GIF (solid background; GIF transparency leaves messy edges)."""
    ims = []
    for fr in frames:
        a = fr[..., 3:4].astype(np.float64) / 255.0
        rgb = (fr[..., :3] * a + np.array(bg) * (1 - a)).astype(np.uint8)
        rgb = np.repeat(np.repeat(rgb, scale, axis=0), scale, axis=1)
        ims.append(Image.fromarray(rgb, "RGB"))
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=ms, loop=0, disposal=2)


def contact_strip(frames: list[np.ndarray], scale: int = 6, pad: int = 1, bg=(112, 118, 136), grid=(90, 95, 112)) -> np.ndarray:
    """Check image with the frames in one row (with cell borders)."""
    h = max(f.shape[0] for f in frames)
    w = max(f.shape[1] for f in frames)
    out = np.empty((h + 2 * pad, (w + pad) * len(frames) + pad, 3), np.uint8)
    out[:] = grid
    for i, fr in enumerate(frames):
        x = pad + i * (w + pad)
        cell = np.empty((h, w, 3), np.uint8)
        cell[:] = bg
        a = fr[..., 3] > 0
        cell[:fr.shape[0], :fr.shape[1]][a] = fr[..., :3][a]
        out[pad:pad + h, x:x + w] = cell
    return np.repeat(np.repeat(out, scale, axis=0), scale, axis=1)
