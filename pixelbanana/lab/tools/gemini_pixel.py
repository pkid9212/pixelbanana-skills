"""Get one N×N pixel art image from Gemini with a checkerboard canvas. Tool used by the /pixelbanana skill.

  # 1) Make the canvas + prompt → Test/templates/gemini/<name>.png (+.json), Test/prompts/canvas/_<name>.txt
  python tools/gemini_pixel.py prep <name> <N> "<subject>" [--kind character|front|object|free] [--exemplar auto|proven|none|<1x.png>] [--place swap|beside]
  # 2) Upload the canvas to Gemini with the prompt, download the image, then:
  python tools/gemini_pixel.py read <name> [--image <downloaded.png>]
     → Test/out/gemini/pixel/<name>/<name>_NxN.png (1x, transparent), _x<k>.png (preview), info.json

--out-px 1024|2048: the size of the images Gemini returns on the account (check the plan first, SKILL.md step 2.1).
Result cells = out_px / canvas cells. 128 cells are 8 px (1024) or 16 px (2048); 256 cells are 4 px on a 1024 px result
(often slightly off the grid) and 8 px on a 2048 px result (clean in tests). read warns when the image size differs.

N and the canvas (uploaded at 2048 px):
  N = 128 → the whole canvas is 128 cells (16 px each)    N = 256 → the whole canvas is 256 cells (8 px each)
  N < 128 → N×N frame in the middle of a 128-cell canvas   128 < N < 256 → N×N frame in the middle of a 256-cell canvas
  With a sample: N ≤ 10 → 32-cell canvas (64 px cells), N ≤ 24 → 64-cell canvas (32 px cells).
  Without a sample Gemini ignored 32 px cells or split them, and often split cells below N = 48. A 512-cell canvas (4 px cells) is ignored.
  auto (default) places the largest templates/gemini/exemplars/axe_<cells>.png ≤ N in the drawing spot and asks Gemini to draw
  something else there (--place swap). 129–256 cells use the detailed 256-cell axe (exemplars/detail). New files there are picked up automatically.
  proven and your own PNG are placed to the left of the drawing spot (--place beside).

512 cells: prep first makes a 256-cell canvas (<name>_256). After that image is downloaded, tools/tile512.py next <name> gives the next canvas and prompt at each step.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

LAB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB))
from pxlab import canvas as pxcanvas  # noqa: E402

PY = sys.executable
WORK = Path(os.environ.get("PIXELBANANA_WORK") or LAB / "Test")   # run outputs go under lab/Test (PIXELBANANA_WORK overrides it)
TPL = WORK / "templates" / "gemini"          # canvases and specs (.json)
OUT = WORK / "out" / "gemini" / "pixel"      # read results
PROMPTS = WORK / "prompts" / "canvas"        # prompts


EX_NOUN = "axe"             # what the default sample is (used in prompts)
EXDIR = LAB / "templates" / "gemini" / "exemplars"   # bundled default samples: axe_<cells>.png (1x, transparent)
DETAIL = EXDIR / "detail" / "axe_detail_256.png"   # detailed 256-cell axe (a plain large sample made 256-cell images clump pixels 2×2)
GAP = 4


def canvas_for(n, exemplar):
    """(cells, cell px). Small N gets bigger cells so the frame is about 1/4 of the canvas. 64 px and 32 px cells only with a sample (Gemini ignores them otherwise)."""
    if exemplar and n <= 10:
        return 32, 64
    if exemplar and n <= 24:
        return 64, 32
    return (128, 16) if n <= 128 else (256, 8)


def sprite_size(path):
    b = Image.open(path).convert("RGBA").getchannel("A").getbbox()
    return b[2] - b[0], b[3] - b[1]


def ex_frame(n, cells, size, foot):
    """Sample frame size (cells): N×N if the sample fits and there is room, otherwise exactly the sample's size."""
    w, h = size
    if w <= n and h + foot <= n and 2 * n + GAP + 4 <= cells:
        return n, n
    return w + 2, h + 2 * foot


def fits(n, cells, size, foot):
    w, h = ex_frame(n, cells, size, foot)
    return w + GAP + n + 4 <= cells and h <= cells


def auto_exemplar(n, foot, place):
    """Pick an axe sample. swap: the largest ≤ N. beside: the largest ≤ N that fits beside the spot (or the smallest if none)."""
    if n > 128:      # 8 px cells with a sample beside the spot rarely produced an image (1 in 9)
        return DETAIL if place == "swap" else None
    cells = canvas_for(n, True)[0]
    lib = {int(f.stem.rsplit("_", 1)[1]): f for f in EXDIR.glob(f"{EX_NOUN}_*.png")}
    if place == "swap":
        ok = [m for m in lib if m <= n and m * 3 >= n]
        return lib[max(ok)] if ok else None
    ok = sorted(m for m, f in lib.items() if m * 3 >= n and fits(n, cells, sprite_size(f), foot))   # skip samples that are too small
    if not ok:
        return None
    small = [m for m in ok if m <= n]
    return lib[small[-1] if small else ok[0]]


def proven_exemplar(n, foot):
    """Samples that produced images in testing (fallback when the default sample errors)."""
    f = EXDIR / "proven" / ("chicks_8.png" if n <= 10 else "hen_16.png" if n <= 24 else "shield_32.png" if n <= 48 else "swordsman_64.png")
    return f if n <= 128 and fits(n, canvas_for(n, True)[0], sprite_size(f), foot) else None


def plan(n: int, exemplar, foot: int, place: str = "beside"):
    if n < 8 or n > 256:
        sys.exit(f"N={n}: only 8–256 and 512 are supported (Gemini ignores 4 px cells, so 512 is drawn in tiles)")
    cells, px = canvas_for(n, exemplar)
    if exemplar and place == "swap" and max(sprite_size(exemplar)) > n:
        sys.exit(f"N={n}: the sample ({'x'.join(map(str, sprite_size(exemplar)))} cells) is larger than the drawing spot. Use a smaller sample or --place beside")
    if exemplar and place == "beside":   # left frame = sample, right frame = drawing spot (N×N), vertically centered
        size = sprite_size(exemplar)
        while not fits(n, cells, size, foot) and cells < 256:
            cells, px = cells * 2, px // 2
        if not fits(n, cells, size, foot):
            sys.exit(f"N={n}: no room to place the sample ({size[0]}x{size[1]} cells) beside the drawing spot. Use a smaller sample or --exemplar none")
        w, h = ex_frame(n, cells, size, foot)
        x0 = (cells - (w + GAP + n)) // 2
        rects = [(x0, (cells - h) // 2, w, h), (x0 + w + GAP, (cells - n) // 2, n, n)]
    elif n == cells:
        rects = None                  # the whole canvas is the frame
    else:
        o = (cells - n) // 2
        rects = [(o, o, n, n)]
    return cells, px, rects


GUIDE = {  # kind → (gcanvas guide, guide height ratio, foot margin ratio)
    "character": ("stand", 0.90, 0.03),
    "front": ("front", 0.90, 0.03),
    "object": ("disc", 0.80, 0.10),
    "free": (None, 0, 0.0),
}


def swap_prompt(n, cells, px, kind, subject, whole, gh, default_ex, detail=False):
    """Prompt for a canvas with the sample in the drawing spot (wording that worked on the first try). The main verb is Draw."""
    where = "on the canvas" if whole else f"in the light gray frame of {n} x {n} cells"
    # when drawing an axe, "the axe does not appear in the result" would contradict the request, so the sample is called "sample drawing"
    noun = EX_NOUN if default_ex and EX_NOUN not in subject.lower() else "sample drawing"
    if kind in ("character", "front"):
        view = "seen from the side, facing right" if kind == "character" else "seen from the front"
        draw = (f"one game character {view}, in the place of the {noun}: {subject}, standing, about {gh} cells tall from the top of the head or hat "
                f"to the soles, centered {where}.")
    elif kind == "object":
        draw = f"{'a different' if noun == EX_NOUN else 'a new'} game object in the place of the {noun}: {subject}, about {gh} cells along its longer side, centered {where}."
    else:
        draw = f"new pixel art in the place of the {noun}: {subject}, filling the whole {'canvas' if whole else f'light gray frame of {n} x {n} cells'}."
    the = noun
    if detail:
        the = f"detailed {EX_NOUN} {where} is a sample that shows" if noun == EX_NOUN else f"{noun} {where} shows"
        draw = draw.replace(f", centered {where}.", f", the whole {'character' if kind in ('character', 'front') else 'object'} visible, "
                            f"with the same fine 1-cell detail as the sample, centered {where}.")
    return (f"The attached image is a pixel art canvas: a {cells} x {cells} grid of square cells, each cell exactly {px} x {px} px, "
            f"drawn as a magenta checkerboard so that every cell is visible. The {the if detail else f'{noun} {where} '}"
            + ("" if detail else "is a sample that shows" if noun == EX_NOUN else "shows") +
            (" the pixel size, the amount of detail and the drawing style to use: each of its art pixels is one checker cell, with fine 1-cell highlights, engraved lines and scratches."
             if detail else " the pixel size and drawing style to use: each of its art pixels is one checker cell.") +
            f" Draw this canvas again with {draw}"
            f" The {noun} does not appear in the result."
            " Every art pixel is exactly ONE checker cell, aligned to the checkerboard, not smaller and not larger."
            f" In the result, the checkerboard {'is' if whole else 'and the gray frame are'} replaced by one flat solid magenta #FF00FF background."
            " Same image size, nothing else: no text, labels, borders, floor or shadow. 1-cell dark outline, limited palette, no anti-aliasing, no gradients.")


def prompt_text(name, n, cells, px, kind, subject, rects, gh, exemplar):
    canvas = (f"The attached image is a pixel art canvas: a {cells} x {cells} grid of square cells, each cell exactly {px} x {px} px, "
              f"drawn as a magenta checkerboard so that every cell is visible.")
    if rects is None:
        where = "the whole canvas"
        frame_txt = ""
    else:
        where = "the light gray frame" if not exemplar else "the empty right frame"
        if exemplar and tuple(rects[0][2:]) != (n, n):
            frame_txt = f" It has two light gray frames: a left one of {rects[0][2]} x {rects[0][3]} cells and a right one of {n} x {n} cells."
        else:
            frame_txt = (f" It has {'two light gray frames' if exemplar else 'one light gray frame'} of {n} x {n} cells.")
    ex_txt = (" The left frame shows a finished example in the pixel size and drawing style to use: each of its art pixels is one checker cell."
              if exemplar else "")
    if kind in ("character", "front"):
        view = "seen from the side, facing right" if kind == "character" else "seen from the front"
        guide_txt = (f" The gray placeholder mannequin in {where} shows the size ({gh} cells tall) and position of the character.")
        draw = (f" Draw one pixel art game character {view} in {where}, standing exactly where the mannequin stands, the same height as the mannequin "
                f"({gh} cells from the top of the head or hat to the soles), with its feet on the same row; the hat, sleeves and weapon may extend beyond the mannequin outline.")
    elif kind == "object":
        guide_txt = f" The darker gray disc in {where} ({gh} cells across) marks how big the object is."
        draw = f" Draw one pixel art game object in {where}, about as large as the disc, centered on it."
    else:
        guide_txt = ""
        draw = f" Draw pixel art filling {where}."
    keep = f" Everything stays inside {where} ({n} x {n} cells)." if rects is not None else ""
    ex_keep = ""   # phrases like "keep ... exactly as it is" triggered Gemini errors
    return (canvas + frame_txt + ex_txt + guide_txt + draw + f" Subject: {subject}." + keep + ex_keep +
            " Every art pixel is exactly ONE checker cell, aligned to the checkerboard, not smaller and not larger."
            " In the result, the checkerboard, the gray frames and the placeholder are replaced by one flat solid magenta #FF00FF background."
            " Same image size, nothing else: no text, labels, borders, floor or shadow. 1-cell dark outline, limited palette, no anti-aliasing, no gradients.")


def cmd_prep(a):
    if a.n == 512:
        a.big, a.n, a.name = a.name, 256, f"{a.name}_256"
    n = a.n
    guide, hr, fr = GUIDE[a.kind]
    gh = max(4, round(n * hr)) if guide else 0
    if n > 128 and a.exemplar == "auto" and guide:
        gh = round(n * (0.86 if a.kind == "object" else 0.82))      # keep it within 236 cells so 512 tiles overlap when scaled up
    if getattr(a, "height", None) and guide:
        gh = max(4, min(n - 2, a.height))
    foot = max(1, round(n * fr)) if guide else 0
    if a.kind == "object":
        foot = (n - gh) // 2
    place = a.place or ("swap" if a.exemplar == "auto" else "beside")
    default_ex = a.exemplar == "auto" or Path(a.exemplar).stem.startswith(EX_NOUN)   # is the default (axe) sample used
    if a.exemplar in ("auto", "proven"):
        a.exemplar = auto_exemplar(n, foot, place) if a.exemplar == "auto" else proven_exemplar(n, foot)
        print(f"sample: {a.exemplar or 'none (no room beside the spot, or the sample folder is empty)'}")
    elif a.exemplar == "none":
        a.exemplar = None
    swap = bool(a.exemplar) and place == "swap"
    detail = swap and a.exemplar == DETAIL
    if detail and n < 256:
        o = (256 - n) // 2
        TPL.mkdir(parents=True, exist_ok=True)
        a.exemplar = TPL / f"{a.name}_sample.png"
        Image.open(DETAIL).crop((o, o, o + n, o + n)).save(a.exemplar)
    cells, px, rects = plan(n, a.exemplar, foot, place)
    cmd = [PY, str(LAB / "tools" / "gcanvas.py"), "make", a.name, "--cells", f"{cells}x{cells}", "--px", str(px), "--gutter", "0"]
    guides = []
    if a.exemplar:
        guides.append(str(Path(a.exemplar).resolve()))
    if swap:
        foot = (n - sprite_size(a.exemplar)[1]) // 2      # center the sample in the frame; no mannequin or disc
    elif guide:
        guides.append(guide)
    elif a.exemplar:
        guides.append("none")
    if guides:
        cmd += ["--guide", ",".join(guides), "--guide-h", str(gh), "--foot", str(foot)]
    if rects is not None:
        cmd += ["--rects", ";".join(",".join(map(str, r)) for r in rects)]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", cwd=LAB)
    if r.returncode:
        sys.exit(r.stderr or r.stdout)
    print(r.stdout.strip())
    spec = json.loads((TPL / f"{a.name}.json").read_text(encoding="utf-8"))
    spec["pixel_job"] = {"n": n, "kind": a.kind, "subject": a.subject, "target_frame": len(spec["frames"]) - 1, "exemplar": bool(a.exemplar),
                         "place": place if a.exemplar else None, "out_px": a.out_px}
    print(f"canvas {cells} cells ({px} px each uploaded, {pxcanvas.cell_px(cells, a.out_px):g} px each in a {a.out_px} px result)")
    w = pxcanvas.warn(cells, a.out_px)
    if w:
        print("Note: " + w)
    (TPL / f"{a.name}.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")
    text = (swap_prompt(n, cells, px, a.kind, a.subject, rects is None, gh, default_ex, detail) if swap
            else prompt_text(a.name, n, cells, px, a.kind, a.subject, rects, gh, bool(a.exemplar)))
    PROMPTS.mkdir(parents=True, exist_ok=True)
    pf = PROMPTS / f"_{a.name}.txt"
    pf.write_text(text, encoding="utf-8")
    print(f"\ncanvas: {TPL / (a.name + '.png')}\nprompt: {pf}\n---\n{text}")
    if a.big:
        print(f"\n512 cells, step 1: get a 256-cell image with the canvas above, download it, then  python tools/tile512.py next {a.big}")
    if n < 48 and not a.exemplar:
        print("\nNote: N < 48 without a sample: Gemini often split cells (3 of 4 images). Use --exemplar if you can.")


def even_share(arr):
    """Share of color changes on even cells (x, y). Near 1 means pixels are clumped 2×2 (the grid check misses this)."""
    v = arr.astype(int).copy()
    v[v[..., 3] == 0] = 0
    dx = np.abs(np.diff(v, axis=1)).sum(2) > 24
    dy = np.abs(np.diff(v, axis=0)).sum(2) > 24
    return [round(float(dx[:, 1::2].sum() / max(1, dx.sum())), 3), round(float(dy[1::2].sum() / max(1, dy.sum())), 3)]


def cmd_read(a):
    spec_p = TPL / f"{a.name}.json"
    spec = json.loads(spec_p.read_text(encoding="utf-8"))
    job = spec.get("pixel_job") or {"n": spec["cells"][0], "target_frame": 0}
    img = Path(a.image) if a.image else WORK / "gen" / "gemini" / f"{a.name}.png"
    if not a.image:
        r = subprocess.run([PY, str(LAB / "tools" / "gemini_import.py"), a.name, "--magenta"], capture_output=True, text=True, encoding="utf-8", cwd=LAB)
        if r.returncode:
            sys.exit("No downloaded image found: " + (r.stderr or r.stdout).strip())
        print(r.stdout.strip())
    out = OUT / a.name
    r = subprocess.run([PY, str(LAB / "tools" / "gcanvas.py"), "read", str(img), "--spec", str(spec_p), "--out", str(out), "--keep-dots"],
                       capture_output=True, text=True, encoding="utf-8", cwd=LAB)
    if r.returncode:
        sys.exit(r.stderr or r.stdout)
    print(r.stdout.strip())
    info = json.loads((out / "info.json").read_text(encoding="utf-8"))
    n = job["n"]
    split = info.get("split", 1)
    frame = Image.open(out / f"frame_{job['target_frame']:02d}.png").convert("RGBA")
    if frame.size != (n, n) and split == 1:
        frame = frame.crop((0, 0, n, n))
    res = out / f"{a.name}_{frame.size[0]}x{frame.size[1]}.png"
    frame.save(res)
    arr = np.array(frame)
    fg = arr[..., 3] > 0
    k = max(1, min(8, 768 // max(frame.size)))
    prev = Image.new("RGB", (frame.size[0] * k, frame.size[1] * k), (112, 118, 136))
    big = frame.resize(prev.size, Image.NEAREST)
    prev.paste(big, (0, 0), big)
    prev.save(out / f"{a.name}_x{k}.png")
    ys, xs = np.where(fg)
    verdict = {
        "grid_ok": info.get("grid_ok"), "clean": info.get("clean"), "on_grid": info["on_grid"], "split": split,
        "size": list(frame.size), "content": [int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)] if fg.any() else [0, 0],
        "colors": int(len({tuple(p) for p in arr[fg][:, :3]})) if fg.any() else 0,
    }
    (out / "result.json").write_text(json.dumps(verdict, indent=1), encoding="utf-8")
    print(f"\nresult: {res}  ({frame.size[0]}x{frame.size[1]} cells, drawing {verdict['content'][0]}x{verdict['content'][1]} cells, {verdict['colors']} colors)")
    print(f"preview: {out / (a.name + f'_x{k}.png')}")
    w = pxcanvas.check_result(info["image"][0], job.get("out_px"), spec["cells"][0])
    if w:
        print("Note: " + w)
    # A result drawn at another cell size than the canvas is never accepted (never shrunk or re-read on another grid):
    # the tool exits with an error and the same canvas must be sent again until it comes back at the canvas resolution.
    if split != 1:
        sys.exit("REJECTED: Gemini split the cells in half (drawn at another resolution than the canvas). "
                 "Do not use or resize this image: resend the same canvas in a new chat (with a sample, --exemplar, if it keeps happening).")
    elif not info.get("grid_ok") or min(info.get("on_grid") or [0]) < 0.9:
        if n > 128:
            sys.exit(f"REJECTED: off grid. Do not use or resize this image: resend the same canvas, or redraw it from this draft: python tools/tile512.py fix {a.name}")
        sys.exit("REJECTED: off grid (drawn at another cell size than the canvas). Do not use or resize this image: resend the same canvas in a new chat.")
    elif n > 128 and job.get("place") != "draft":
        verdict["even"] = even_share(arr)
        (out / "result.json").write_text(json.dumps(verdict, indent=1), encoding="utf-8")
        print(f"pixel clumping: {verdict['even'][0]:.0%} (x) / {verdict['even'][1]:.0%} (y) of color changes fall on even cells (about 50% is normal)")
        if min(verdict["even"]) > 0.62:
            sys.exit("REJECTED: most pixels are clumped 2×2. It is really a half-size drawing; resend the same canvas.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("prep")
    s.add_argument("name")
    s.add_argument("n", type=int)
    s.add_argument("subject")
    s.add_argument("--kind", choices=list(GUIDE), default="character")
    s.add_argument("--exemplar", default="auto", help="finished 1x PNG. auto (default) = pick an axe from templates/gemini/exemplars/, proven = samples with a track record, none = no sample")
    s.add_argument("--place", choices=["swap", "beside"], help="where the sample goes: swap = in the drawing spot, to be replaced (default for auto), beside = to the left (default otherwise)")
    s.add_argument("--height", type=int, help="character/mannequin height in cells (default: about 0.9 N); use it to keep one scale across poses in a wider frame")
    s.add_argument("--out-px", type=pxcanvas.out_px_arg, default=1024,
                   help="size of the images Gemini returns on the account in use: 1024 (default) or 2048 (Google membership account; SKILL.md step 2.1 checks it)")
    s = sub.add_parser("read")
    s.add_argument("name")
    s.add_argument("--image", help="a Gemini image you already have (default: import the newest one from Downloads)")
    a = p.parse_args()
    a.big = None
    {"prep": cmd_prep, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    main()
