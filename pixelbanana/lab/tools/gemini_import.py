"""Import the image just downloaded from Gemini web (the newest Gemini_Generated_Image_*.png in Downloads) as Test/gen/gemini/<name>.png.
The Gemini sparkle mark in the bottom-right corner is covered with the surrounding background color.
  python tools/gemini_import.py <name> [--keep-mark] [--magenta]     # --magenta: treat the background as magenta even if the drawing is wider than it
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

LAB = Path(__file__).resolve().parent.parent
WORK = Path(os.environ.get("PIXELBANANA_WORK") or LAB / "Test")   # run outputs go under lab/Test (pixelbanana-anim points this at its own folder)
DL = Path(os.environ.get("PIXELBANANA_DOWNLOADS") or Path.home() / "Downloads")   # the browser's download folder


def main() -> None:
    name = sys.argv[1]
    # skip files already imported. If there is no new file yet (still downloading), wait up to 40 s.
    log = WORK / "gen" / "gemini" / "_imported.txt"
    log.parent.mkdir(parents=True, exist_ok=True)
    done = set(log.read_text(encoding="utf-8").split()) if log.exists() else set()
    src = None
    if "--from" in sys.argv:  # re-import an earlier download: --from <file name in the Downloads folder>
        src = DL / sys.argv[sys.argv.index("--from") + 1]
        done.add(src.name)
    for _ in range(0 if src else 40):
        files = [f for f in sorted(DL.glob("Gemini_Generated_Image_*.png"), key=lambda p: p.stat().st_mtime)
                 if f.name not in done and time.time() - f.stat().st_mtime < 180]  # only files downloaded in the last 3 minutes
        if files:
            src = files[-1]
            break
        time.sleep(1)
    if src is None:
        sys.exit("no new Gemini image in Downloads")
    if src.name not in done:
        with log.open("a", encoding="utf-8") as fh:
            fh.write(src.name + chr(10))
    with (log.parent / "_imported_map.txt").open("a", encoding="utf-8") as fh:  # which download became which name
        fh.write(f"{src.name} {name}" + chr(10))
    im = np.array(Image.open(src).convert("RGB"))
    h, w = im.shape[:2]
    if "--keep-mark" not in sys.argv:
        # the mark (a translucent white star) sits within about 9% of the bottom-right corner.
        y0, x0 = int(h * 0.90), int(w * 0.90)
        q = (im[::8, ::8].reshape(-1, 3) >> 4).astype(np.int32)
        code, cnt = np.unique(q[:, 0] * 256 + q[:, 1] * 16 + q[:, 2], return_counts=True)
        c = int(code[cnt.argmax()])
        bgc = np.array([(c >> 8) * 16 + 8, ((c >> 4) & 15) * 16 + 8, (c & 15) * 16 + 8])  # the most common color = background
        if "--magenta" in sys.argv or min(bgc[0], bgc[2]) - bgc[1] > 150:
            # magenta background: in the corner, reset only magenta-tinted pixels (background + the faint pink star on it) to pure magenta.
            # the drawing is left untouched even if it reaches the corner.
            corner = im[y0:, x0:].astype(np.int32)
            m = (np.minimum(corner[..., 0], corner[..., 2]) - corner[..., 1]) > 70
            corner[m] = (255, 0, 255)
            im[y0:, x0:] = corner.astype(np.uint8)
        else:
            # other backgrounds: cover with the median color around the corner.
            ring = np.concatenate([im[y0 - 8:y0, x0:].reshape(-1, 3), im[y0:, x0 - 8:x0].reshape(-1, 3)])
            im[y0:, x0:] = np.median(ring, axis=0).astype(np.uint8)
    out = WORK / "gen" / "gemini" / f"{name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(im).save(out)
    print(f"{src.name} -> {out} {w}x{h}")


if __name__ == "__main__":
    main()
