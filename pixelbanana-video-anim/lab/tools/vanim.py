"""8-direction pixel art animation from ONE Gemini (Veo) video. Main tool of the /pixelbanana-video-anim skill.

Flow (one Gemini image each for ref and grid, one Gemini video):
  ref    the character as 1x pixel art (pixelbanana front canvas; an image that is not at the canvas resolution is refused)
  grid   one canvas (2048 px result assumed): 3x3 frames, the reference in the centre, a gray mannequin turned to each of the
         8 directions around it (NW N NE / W . E / SW S SE)  ->  Gemini draws all 8 directions at once
  video  start image = the 3x3 sheet on a flat key colour (16:9). Gemini video: centre idles, the 8 others walk in place.
  pixel  the downloaded MP4: a 2 s window is read back cell by cell onto the same pixel grid, keyed, mapped onto the
         character's palette, aligned per frame, written as a sheet, frames and GIFs (3x3 together and one per direction)

  python tools/vanim.py ref   <name> [--image <PNG>] [--height 32]             # after the pixelbanana canvas (gemini_pixel.py prep)
  python tools/vanim.py grid  <name> --subject "..." [--out-px 2048]          # 3x3 direction canvas + prompt
  python tools/vanim.py read  <name> [--image <PNG>]                          # read the 3x3 image -> video start image + video prompt
  python tools/vanim.py pixel <name> [--video <MP4>] [--start 0] [--dur 2] [--fps 12]
  python tools/vanim.py show  <name> grid|video                               # print a stage again (to resend)
Needs the pixelbanana and pixelbanana-anim skills next to this one.
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

LAB = Path(__file__).resolve().parent.parent
SKILLS = LAB.parent.parent
ANIM_TOOLS = Path(os.environ.get("PIXELBANANA_ANIM_LAB") or SKILLS / "pixelbanana-anim" / "lab") / "tools"
if not (ANIM_TOOLS / "eight.py").exists():
    sys.exit(f"pixelbanana-anim not found at {ANIM_TOOLS}. Install pixelbanana and pixelbanana-anim next to this skill.")
sys.path.insert(0, str(ANIM_TOOLS))
import anim  # noqa: E402
import eight  # noqa: E402
from anim import PB, PY, bbox, crop, preview  # noqa: E402
from pxlab import canvas as pxcanvas  # noqa: E402

WORK = LAB / "Test"
TPL = WORK / "templates" / "gemini"
PROMPTS = WORK / "prompts" / "canvas"
OUT = WORK / "out" / "vanim"
# eight's canvas and reader write into this skill's Test folder
eight.WORK, eight.TPL, eight.PROMPTS, eight.OUT = WORK, TPL, PROMPTS, OUT

DOWNLOADS = Path(os.environ.get("USERPROFILE") or Path.home()) / "Downloads"
ON_GRID_MIN = eight.ON_GRID_MIN
FOOT = eight.FOOT
GAP = 3

# 3x3 layout: (column, row) of each direction; C = centre (idle, the reference itself)
LAYOUT = {"NW": (0, 0), "N": (1, 0), "NE": (2, 0), "W": (0, 1), "C": (1, 1), "E": (2, 1), "SW": (0, 2), "S": (1, 2), "SE": (2, 2)}
IW_DIRS = ["S", "SE", "E", "NE", "N", "NW", "W", "SW"]   # default video: 4x2 in this order, idle then walk
SLOTS = ["C", "S", "SE", "E", "NE", "N", "NW", "W", "SW"]     # sheet rows: centre idle, then clockwise from the front
DIR_TXT = dict(eight.DIR_TXT)
DIR_TXT.update({
    "SW": "three-quarter front view, facing down-left (we see the face and the left side of the body)",
    "W": "side view, facing left",
    "NW": "three-quarter back view, facing up-left (we see the back and the left side, the face turned away)",
})
VID_TXT = {"C": "idles", "N": "walks away from the viewer (back view)", "NE": "walks toward the upper right",
           "E": "walks to the right (side view)", "SE": "walks toward the lower right", "S": "walks toward the viewer (front view)",
           "SW": "walks toward the lower left", "W": "walks to the left (side view)", "NW": "walks toward the upper left"}
VID_FACE = {"C": "the viewer", "N": "away from the viewer (back view)", "NE": "the upper right", "E": "right (side view)",
            "SE": "the lower right", "S": "the viewer (front view)", "SW": "the lower left", "W": "left (side view)", "NW": "the upper left"}
# Idle motion (every idle prompt). Veo overdid "breathing" (heaving chest, the character growing and shrinking), so ask for a
# small, slow upper-body rise only: the feet, legs and overall height stay fixed.
IDLE_TXT = ("only the upper body (head, chest and shoulders) moves, slowly rising by about one pixel and settling back down "
            "once every two seconds, a subtle and barely visible motion. The character's height and size stay exactly the same: "
            "the feet stay planted, the legs and knees do not move, nothing stretches, squashes or grows, and there is no deep "
            "breathing and no heaving chest. The motion is straight up and down only: no side-to-side sway, the body does not "
            "lean, rock, tilt or shift to the left or right.")
# Walk: every character keeps its own direction for the whole walk (Veo turned single directions, or all of them, toward
# another side when the walk part only said "facing its own direction").
WALK_KEEP = ("Each character walks toward its own direction for the whole walk and never turns its body or head toward "
             "another direction.")
KEYS = [(0, 255, 0), (0, 200, 255), (255, 0, 255), (255, 255, 255), (40, 40, 40)]   # flat key colours for the video background
KEY_NAME = {(0, 255, 0): "bright green", (0, 200, 255): "bright cyan", (255, 0, 255): "magenta", (255, 255, 255): "white", (40, 40, 40): "dark gray"}


def job_path(name):
    return OUT / name / "job.json"


def load_job(name):
    p = job_path(name)
    if not p.exists():
        sys.exit(f"no job {name}: run  ref {name}  first")
    return json.loads(p.read_text(encoding="utf-8"))


def save_job(job):
    p = job_path(job["name"])
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(job, indent=1, ensure_ascii=False), encoding="utf-8")


def newest(patterns, since, label):
    files = [f for pat in patterns for f in DOWNLOADS.glob(pat) if f.stat().st_mtime >= since]
    if not files:
        sys.exit(f"no new {label} in {DOWNLOADS} (newer than {time.strftime('%H:%M:%S', time.localtime(since))}): "
                 "download it first or pass the file with --image / --video")
    f = max(files, key=lambda f: f.stat().st_mtime)
    print(f"using {f}")
    return f


def scratch_copy(paths):
    """Copies of the uploads in one folder (file_upload may refuse the skill folder)."""
    d = WORK / "upload"
    d.mkdir(parents=True, exist_ok=True)
    out = []
    for p in paths:
        q = d / Path(p).name
        shutil.copyfile(p, q)
        out.append(q)
    return out


# ---------- 1. ref: the pixelbanana result, refused unless it is at the canvas resolution ----------

def cmd_ref(a):
    d = OUT / a.name
    d.mkdir(parents=True, exist_ok=True)
    if a.pixel:   # an existing 1x pixel art image (transparent background)
        arr = np.array(Image.open(a.pixel).convert("RGBA"))
        if not (arr[..., 3] == 0).any() or max(arr.shape[:2]) > 256:
            sys.exit("--pixel needs a 1x pixel art PNG with a transparent background (at most 256 px)")
    else:
        cmd = [PY, str(PB / "tools" / "gemini_pixel.py"), "read", a.name]
        if a.image:
            cmd += ["--image", a.image]
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", cwd=PB, env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        print(r.stdout.strip())
        resend = (f"Resend the same canvas in a new chat ({PB / 'Test' / 'templates' / 'gemini' / (a.name + '.png')}), "
                  f"then  python tools/vanim.py ref {a.name} --image <PNG>")
        if r.returncode:
            sys.exit((r.stderr or r.stdout).strip() + "\nREJECTED: no reference was made. " + resend)
        rd = PB / "Test" / "out" / "gemini" / "pixel" / a.name
        res = json.loads((rd / "result.json").read_text(encoding="utf-8"))
        if res.get("split", 1) != 1 or not res.get("grid_ok") or min(res.get("on_grid") or [0]) < ON_GRID_MIN:
            sys.exit(f"REJECTED: the image is not at the canvas resolution (split {res.get('split')}, on-grid {res.get('on_grid')}). " + resend)
        n = res["size"][0]
        if a.height and n != a.height:
            print(f"Note: the pixelbanana canvas was {n} cells, asked {a.height}")
        arr = np.array(Image.open(rd / f"{a.name}_{res['size'][0]}x{res['size'][1]}.png").convert("RGBA"))
        b = bbox(arr)
        if b is None:
            sys.exit("REJECTED: the frame is empty. " + resend)
        lim = a.height or n
        if b[3] - b[1] > lim or b[2] - b[0] > lim:
            sys.exit(f"REJECTED: the character is {b[2] - b[0]}x{b[3] - b[1]} cells, larger than {lim}x{lim}; it is never shrunk. " + resend)
    ref = crop(arr)
    ref[..., 3] = np.where(ref[..., 3] > 0, 255, 0)
    Image.fromarray(ref).save(d / "ref.png")
    preview(ref, 8).save(d / "ref_x8.png")
    h, w = ref.shape[:2]
    cols = len(np.unique(ref[ref[..., 3] > 0][:, :3], axis=0))
    job = {"name": a.name, "ref": str(d / "ref.png"), "size": [w, h], "frame": a.height or max(w, h), "subject": a.subject or ""}
    save_job(job)
    print(f"reference: {d / 'ref.png'}  {w}x{h} cells, {cols} colors\npreview: {d / 'ref_x8.png'}\n"
          f"Next: python tools/vanim.py grid {a.name} --subject \"...\" --out-px 2048")


# ---------- 2. grid: all 8 directions in one 3x3 canvas ----------

def grid_prompt(cells, px, H, w, subject):
    who = f" ({subject})" if subject else ""
    order = "; ".join(f"{pos}: {DIR_TXT[d]}" for pos, d in [
        ("top left", "NW"), ("top middle", "N"), ("top right", "NE"), ("middle left", "W"), ("middle right", "E"),
        ("bottom left", "SW"), ("bottom middle", "S"), ("bottom right", "SE")])
    return (eight.head_txt(cells, px) +
            f"It has 9 light gray frames in a 3 x 3 grid. The centre frame holds a finished pixel art game character{who}, "
            f"{w} x {H} cells, seen from the front: each of its art pixels is one checker cell. "
            "Each of the 8 frames around it holds a flat gray placeholder mannequin standing and turned to one direction "
            "(the dark dots on a mannequin's head are its eyes and the bump is its nose: they show where it faces; the lighter limbs are nearer to the viewer). "
            "The frames face these directions: " + order + ". "
            "Draw this canvas again as an 8-direction sprite sheet: in each of the 8 outer frames, exactly the same character as the centre one, "
            "turned to that frame's direction, standing relaxed in the mannequin's pose, at the mannequin's place, at the same scale as the centre "
            f"character ({H} cells tall, never larger than the mannequin), with its feet on the same row as the mannequin's feet. "
            "Every frame shows the same character: the same outfit, colors, proportions, outline, hair, face and equipment as the centre character; "
            "only the direction changes. Left and right matter: every frame in the RIGHT column (top right, middle right, bottom right) "
            "faces to the RIGHT side of the image, its nose and eyes pointing right; every frame in the LEFT column faces to the LEFT side. "
            "Each left-column frame is the exact horizontal mirror image of the right-column frame in the same row. " + eight.palette_txt() +
            "The centre frame keeps the centre character unchanged. The mannequins do not appear in the result. " + eight.TAIL)


def cmd_grid(a):
    job = load_job(a.name)
    ref = np.array(Image.open(job["ref"]).convert("RGBA"))
    h, w = ref.shape[:2]
    eight.set_body(w, h, eight.head_extra(ref))
    mans = {d: eight.mannequin8(h, d, "idle1")[0] for d in LAYOUT if d != "C"}
    fw = max([w] + [m.shape[1] for m in mans.values()]) + 4
    fh = h + FOOT + 3
    tw, th = 3 * fw + 2 * GAP, 3 * fh + 2 * GAP
    cells, px = pxcanvas.first_fit(a.out_px, lambda c: tw <= c - 4 and th <= c - 4)
    if cells is None:
        sys.exit(f"3x3 frames of {fw}x{fh} cells do not fit a canvas for {a.out_px} px results")
    x0, y0 = (cells - tw) // 2, (cells - th) // 2
    order = list(LAYOUT)
    rects = [[x0 + c * (fw + GAP), y0 + r * (fh + GAP), x0 + c * (fw + GAP) + fw, y0 + r * (fh + GAP) + fh] for c, r in (LAYOUT[d] for d in order)]
    items = [("png", ref) if d == "C" else ("man", (d, "idle1", None)) for d in order]
    cname = f"{a.name}_grid"
    eight.make_canvas(cname, cells, px, rects, items, h)
    prompt = grid_prompt(cells, px, h, w, a.subject or job.get("subject"))
    PROMPTS.mkdir(parents=True, exist_ok=True)
    (PROMPTS / f"_{cname}.txt").write_text(prompt, encoding="utf-8")
    job.update({"grid": {"canvas": cname, "order": order, "cells": cells, "px": px, "out_px": a.out_px, "frame": [fw, fh]},
                "subject": a.subject or job.get("subject", "")})
    save_job(job)
    cp = pxcanvas.cell_px(cells, a.out_px)
    print(f"3x3 canvas: {cells} cells, frames {fw}x{fh}, {px} px uploaded, {cp:g} px per cell in a {a.out_px} px result"
          + ("" if cp >= pxcanvas.GOOD else "  (under 8 px: often off the grid)"))
    show_grid(job)


def show_grid(job):
    cname = job["grid"]["canvas"]
    up = scratch_copy([TPL / f"{cname}.png", PROMPTS / f"_{cname}.txt"])
    print(f"\n[grid] canvas: {up[0]}\n[grid] prompt file: {up[1]}\n[grid] preview: {TPL / (cname + '_1x.png')}\n---\n"
          + (PROMPTS / f"_{cname}.txt").read_text(encoding="utf-8"))
    print(f"\nNext: draw it in Gemini (image), then  python tools/vanim.py read {job['name']} [--image <PNG>]")


def pair_diff(x, y):
    """Share of differing pixels of two characters placed bottom-centre on one canvas (alpha and colour)."""
    h, w = max(x.shape[0], y.shape[0]), max(x.shape[1], y.shape[1]) + 2
    def put(f):
        c = np.zeros((h, w, 4), np.int32)
        x0, y0 = (w - f.shape[1]) // 2, h - f.shape[0]
        c[y0:y0 + f.shape[0], x0:x0 + f.shape[1]] = f
        return c
    A, B = put(x), put(y)
    best = 1.0
    for dx in (-2, -1, 0, 1, 2):
        Bs = np.roll(B, dx, 1)
        ma, mb = A[..., 3] > 0, Bs[..., 3] > 0
        union = (ma | mb).sum()
        diff = (ma != mb) | (ma & mb & (np.abs(A[..., :3] - Bs[..., :3]).sum(-1) > 60))
        best = min(best, diff.sum() / max(1, union))
    return best


def cmd_read(a):
    job = load_job(a.name)
    g = job.get("grid") or sys.exit("run grid first")
    cname = g["canvas"]
    canvas_t = (TPL / f"{cname}.png").stat().st_mtime
    image = a.image or str(newest(["Gemini_Generated_Image_*.png", "Gemini_Generated_Image_*.jpg"], canvas_t, "Gemini image"))
    (WORK / "gen" / "gemini").mkdir(parents=True, exist_ok=True)
    frames, info, notes, spec = eight.read_stage_image(job, {"id": "grid", "canvas": cname}, image)
    for n in notes:
        print("Note: " + n)
    note = pxcanvas.check_result(Image.open(image).width, g["out_px"], g["cells"])
    if note:
        print("Note: " + note)
    resend = f"Resend the same canvas in a new chat:  python tools/vanim.py show {a.name} grid"
    ref = np.array(Image.open(job["ref"]).convert("RGBA"))
    H = ref.shape[0]
    by = {}
    bad = []
    for d, fr in zip(g["order"], frames):
        b = bbox(fr)
        if b is None or (b[3] - b[1]) < 0.6 * H:
            bad.append(f"{d} empty or cut")
            continue
        if (b[3] - b[1]) > H + 2:
            bad.append(f"{d} is {b[3] - b[1]} cells tall (reference {H})")
        by[d] = crop(fr)
    if any("empty" in x for x in bad) or sum("tall" in x for x in bad) > 2:
        sys.exit("REJECTED: " + "; ".join(bad) + ". " + resend)
    for x in bad:
        print("Note: " + x + ": check it in the preview")
    # facing check: a right-column frame must look like the MIRROR of its left-column partner, not like the partner itself
    same = []
    for r_, l_ in (("NE", "NW"), ("E", "W"), ("SE", "SW")):
        if r_ in by and l_ in by:
            d_same, d_mir = pair_diff(by[r_], by[l_]), pair_diff(by[r_], by[l_][:, ::-1])
            print(f"facing {r_}/{l_}: difference as drawn {d_same:.2f}, mirrored {d_mir:.2f}")
            if d_same < d_mir:
                same.append(f"{r_} and {l_} face the same way")
    if same:
        sys.exit("REJECTED: " + "; ".join(same) + " (a right-column frame must face right). " + resend)
    by["C"] = ref   # the centre is the reference itself
    pal = eight.master_palette(ref, [by[d] for d in by if d != "C"])
    by = {d: eight.to_palette(f, pal) for d, f in by.items()}
    d0 = OUT / a.name
    (d0 / "dirs").mkdir(parents=True, exist_ok=True)
    for d, f in by.items():
        Image.fromarray(f).save(d0 / "dirs" / f"{d}.png")
    pal_img = np.concatenate([pal[None], np.full((1, len(pal), 1), 255, np.uint8)], axis=2)
    Image.fromarray(pal_img).save(d0 / "palette.png")
    job["palette"] = str(d0 / "palette.png")
    print(f"8 directions read ({info.get('pitch')} px cells, on-grid {info.get('on_grid')}), palette {len(pal)} colors")
    if a.layout == "3x3":   # centre idles, the 8 directions walk (no idle per direction)
        make_start(job, by, pal, dict(LAYOUT), "")
    else:   # default: 4x2, every direction idles IW s, then walks
        make_start(job, by, pal, {d: (i % 4, i // 4) for i, d in enumerate(IW_DIRS)}, "", None, a.idle_walk)
    print(f"start sheet: {d0 / 'grid_1x.png'}  preview: {d0 / 'grid_x6.png'}")
    show_video(job, "")


def make_start(job, by, pal, layout, tag, max_scale=None, idle_walk=None):
    """Sheet of the characters in `layout` ({dir: (col, row)}), bottom-aligned and head-centred in equal slots, and the
    16:9 video start image on a flat key colour at the largest whole scale that fits (or max_scale). Stored as
    job['video'] (tag '') or job['videos'][tag]; files in out/<name>/ or out/<name>/<tag>/."""
    d0 = OUT / job["name"] / tag if tag else OUT / job["name"]
    d0.mkdir(parents=True, exist_ok=True)
    sw = max(by[d].shape[1] for d in layout) + 4
    sh = max(by[d].shape[0] for d in layout) + 3
    gap = 3
    ncol = max(c for c, _ in layout.values()) + 1
    nrow = max(r for _, r in layout.values()) + 1
    sheet = np.zeros((nrow * sh + (nrow - 1) * gap, ncol * sw + (ncol - 1) * gap, 4), np.uint8)
    slots = {}
    for d, (c, r) in layout.items():
        f = by[d]
        sx, sy = c * (sw + gap), r * (sh + gap)
        hx = eight.head_x(f) or f.shape[1] / 2
        px0 = int(round(sx + sw / 2 - hx))
        py0 = sy + sh - 2 - f.shape[0]
        px0 = min(max(px0, sx), sx + sw - f.shape[1])
        m = f[..., 3] > 0
        sheet[py0:py0 + f.shape[0], px0:px0 + f.shape[1]][m] = f[m]
        slots[d] = [sx, sy, sx + sw, sy + sh]
    Image.fromarray(sheet).save(d0 / "grid_1x.png")
    preview(sheet, 6).save(d0 / "grid_x6.png")
    cols = pal.astype(int)
    key = max(KEYS, key=lambda k: np.abs(cols - np.array(k)).sum(1).min())
    VW, VH = 1920, 1080
    s = max(2, min(int(VH * 0.95 / sheet.shape[0]), int(VW * 0.95 / sheet.shape[1])))
    if max_scale:
        s = min(s, max_scale)
    big = np.repeat(np.repeat(sheet, s, 0), s, 1)
    img = np.zeros((VH, VW, 3), np.uint8)
    img[:] = key
    ox, oy = (VW - big.shape[1]) // 2, (VH - big.shape[0]) // 2
    m = big[..., 3] > 0
    img[oy:oy + big.shape[0], ox:ox + big.shape[1]][m] = big[..., :3][m]
    Image.fromarray(img).save(d0 / "video_start.png")
    v = {"start": str(d0 / "video_start.png"), "size": [VW, VH], "scale": s, "origin": [ox, oy],
         "sheet": [sheet.shape[1], sheet.shape[0]], "slots": slots, "slot": [sw, sh], "key": list(key),
         "key_name": KEY_NAME[key], "layout": {d: list(cr) for d, cr in layout.items()}, "dir": str(d0)}
    if idle_walk:
        v["idle_walk"] = idle_walk
    if tag:
        job.setdefault("videos", {})[tag] = v
    else:
        job["video"] = v
    (d0 / "video_prompt.txt").write_text(video_prompt(job, v), encoding="utf-8")
    save_job(job)
    print(f"video start image: {d0 / 'video_start.png'}  ({VW}x{VH}, {s} px per cell = {s * 2 / 3:g} px in a 720p video, "
          f"{KEY_NAME[key]} background, {len(layout)} characters)")
    return v


def cmd_video(a):
    """A start image with only some of the directions (e.g. C,S), in one row, at a larger scale."""
    job = load_job(a.name)
    d0 = OUT / a.name
    if not job.get("palette"):
        sys.exit("run read first")
    dirs = [d.strip().upper() for d in a.dirs.split(",") if d.strip()]
    bad = [d for d in dirs if d not in LAYOUT]
    if bad:
        sys.exit(f"unknown directions {bad}; use {', '.join(LAYOUT)}")
    by = {d: np.array(Image.open(d0 / "dirs" / f"{d}.png").convert("RGBA")) for d in dirs}
    pal = np.array(Image.open(job["palette"]).convert("RGB"))[0]
    tag = a.tag or "_".join(d.lower() for d in dirs)
    cols = a.cols or len(dirs)
    make_start(job, by, pal, {d: (i % cols, i // cols) for i, d in enumerate(dirs)}, tag, a.max_scale, a.idle_walk)
    show_video(job, tag)


# ---------- 3. video ----------

NUM = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}


def video_prompt(job, v):
    who = f" ({job['subject']})" if job.get("subject") else ""
    lay = {d: tuple(cr) for d, cr in v["layout"].items()}
    n = len(lay)
    ncol = max(c for c, _ in lay.values()) + 1
    nrow = max(r for _, r in lay.values()) + 1
    if nrow == 3 and ncol == 3:
        pos = {"NW": "top left", "N": "top middle", "NE": "top right", "W": "middle left", "C": "centre", "E": "middle right",
               "SW": "bottom left", "S": "bottom middle", "SE": "bottom right"}
        where, arrange = (lambda d: pos[d]), f"{NUM[n]} times in a 3 x 3 grid"
    elif nrow > 1:
        rown = {0: "top", nrow - 1: "bottom"} if nrow == 2 else {0: "top", nrow - 1: "bottom", **{r: f"row {r + 1}" for r in range(1, nrow - 1)}}
        ordn = ["1st", "2nd", "3rd", "4th", "5th", "6th"]
        where = lambda d: f"{rown[lay[d][1]]} row {ordn[lay[d][0]]} from the left"
        arrange = f"{NUM[n]} times in a grid of {nrow} rows and {ncol} columns"
    else:
        names = ["left", "right"] if n == 2 else [f"number {i + 1} from the left" for i in range(n)]
        where, arrange = (lambda d: names[lay[d][0]]), f"{NUM[n]} times side by side in one row"
        if n == 1:
            where, arrange = (lambda d: "single"), "once"
    idle = [d for d in lay if d == "C"]
    walk = [d for d in lay if d != "C"]
    parts = []
    iw = v.get("idle_walk")
    if iw:   # every character: idle first, then walk in place
        face = "; ".join(f"{where(d)} faces {VID_FACE[d]}" for d in lay)
        parts.append(f"The video has two parts. Part 1, from 0 to {iw:g} seconds: every character stands idle on the spot, facing its "
                     f"own direction ({face}), in a calm, standard game idle: {IDLE_TXT} During the idle the head does not turn, the "
                     "character keeps looking straight ahead in its own direction and never looks around, the face stays the same apart from an occasional blink, and the arms and "
                     "the held items stay where they are; nothing else moves. "
                     f"Part 2, from {iw:g} seconds to the end: every character walks on the spot, as if on a treadmill, still facing its "
                     "own direction, with a steady looping walk cycle (legs alternate, arms swing, a small bob): "
                     + "; ".join(f"{where(d)} {VID_TXT[d]}" for d in lay) + f". {WALK_KEEP} All characters switch "
                     f"from idle to walking at the same moment, at {iw:g} seconds.")
        idle, walk = [], []
    if idle:
        parts.append(f"The {where('C')} character stands in a calm, standard game idle on the spot: {IDLE_TXT} An occasional blink; "
                     "the head does not turn and it does not look around.")
    if walk:
        if len(walk) == 1:
            subj = f"The {where(walk[0])} character walks"
        else:
            subj = ("The other " + NUM[len(walk)] if idle else "Every character") + " walk"
        parts.append(subj + " on the spot, as if on a treadmill, facing its own direction with a steady looping walk cycle "
                     "(legs alternate, arms swing, a small bob): " + "; ".join(f"{where(d)} {VID_TXT[d]}" for d in walk) + ". " + WALK_KEEP)
    return (f"Animate this image as a pixel art sprite animation. It shows the same pixel art character{who} {arrange} "
            f"on a flat {v['key_name']} background. The camera stays completely still: no zoom, no pan, no camera shake, no cuts. "
            "Every character stays in its own place, keeps its size and keeps facing its own direction; nobody moves across the screen. "
            + " ".join(parts) + " Keep the crisp blocky pixel art look with hard pixel edges, exactly the same colors and outfit, "
            f"and the flat {v['key_name']} background unchanged. No new objects, no text, no shadows, no particles, no motion blur, no music.")


def video_of(job, tag):
    if tag:
        v = (job.get("videos") or {}).get(tag)
        if not v:
            sys.exit(f"no video start image '{tag}': run  video {job['name']} --dirs ... --tag {tag}  first")
        return v
    return job.get("video") or sys.exit("run read first (it makes the video start image)")


def show_video(job, tag=""):
    v = video_of(job, tag)
    d0 = Path(v.get("dir") or OUT / job["name"])
    up = scratch_copy([d0 / "video_start.png", d0 / "video_prompt.txt"])
    if tag:   # unique upload names per variant
        up2 = [u.with_name(f"{tag}_{u.name}") for u in up]
        for s_, d_ in zip(up, up2):
            shutil.copyfile(s_, d_)
        up = up2
    print(f"\n[video] start image: {up[0]}\n[video] prompt file: {up[1]}\n---\n" + (d0 / "video_prompt.txt").read_text(encoding="utf-8"))
    print(f"\nNext: make the video in Gemini (동영상 만들기 / Create video), download the MP4, then  python tools/vanim.py pixel {job['name']}"
          + (f" --tag {tag}" if tag else "") + " [--video <MP4>]")


# ---------- 4. pixel: video -> pixel frames -> GIF ----------

def ffmpeg():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        exe = shutil.which("ffmpeg")
        if not exe:
            sys.exit("ffmpeg not found: install it, or  python -m pip install imageio-ffmpeg  (ask the user first)")
        return exe


def extract(video, start, dur, fps, d):
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    r = subprocess.run([ffmpeg(), "-v", "error", "-ss", str(start), "-t", str(dur), "-i", str(video), "-vf", f"fps={fps}", str(d / "%03d.png")],
                       capture_output=True, text=True)
    if r.returncode:
        sys.exit(r.stderr)
    fs = sorted(d.glob("*.png"))
    if not fs:
        sys.exit(f"no frames in {video} between {start} s and {start + dur} s")
    return fs


def fg_mask(rgb, key, thr):
    return np.abs(rgb.astype(int) - np.array(key)).sum(-1) > thr


def register(first, v):
    """Where the start image's sheet landed in the video: (scale, x0, y0) in video px. Expected: the start image scaled to
    the video size; refined by the bounding box of everything that is not the background."""
    H, W = first.shape[:2]
    k = W / v["size"][0]
    if abs(H / v["size"][1] - k) > 0.02:
        print(f"Note: the video is {W}x{H}, not 16:9 like the start image: the framing may be cropped")
    key = np.median(np.concatenate([first[:4].reshape(-1, 3), first[-4:].reshape(-1, 3), first[:, :4].reshape(-1, 3), first[:, -4:].reshape(-1, 3)]), 0)
    p = v["scale"] * k
    ox, oy = v["origin"][0] * k, v["origin"][1] * k
    mv = video_mask(first, key)
    if mv.sum() < 50:
        sys.exit("REJECTED: the video's first frame shows no characters on the background")
    # the sheet's own mask (1 px per cell), placed at scale q and offset (x, y): best overlap with the video's mask
    sheet = np.array(Image.open(Path(v["start"]).parent / "grid_1x.png").convert("RGBA"))[..., 3] > 0
    D = 4   # search on a 1/4 size copy, then refine at full size
    small = mv[::D, ::D]

    def score(q, x, y, m, d):
        w, h = int(round(sheet.shape[1] * q / d)), int(round(sheet.shape[0] * q / d))
        if w < 4 or h < 4:
            return -1
        s = np.array(Image.fromarray(sheet).resize((w, h), Image.NEAREST))
        xi, yi = int(round(x / d)), int(round(y / d))
        H, W = m.shape
        x0c, y0c, x1c, y1c = max(0, xi), max(0, yi), min(W, xi + w), min(H, yi + h)
        if x1c <= x0c or y1c <= y0c:
            return -1
        inter = (s[y0c - yi:y1c - yi, x0c - xi:x1c - xi] & m[y0c:y1c, x0c:x1c]).sum()
        return inter / (s.sum() + m.sum() - inter)

    best = (-1, p, ox, oy)
    for q in p * np.linspace(0.85, 1.15, 13):
        for dy in range(-48, 49, 8):
            for dx in range(-48, 49, 8):
                x = ox + (p * sheet.shape[1] - q * sheet.shape[1]) / 2 + dx
                y = oy + (p * sheet.shape[0] - q * sheet.shape[0]) / 2 + dy
                s_ = score(q, x, y, small, D)
                if s_ > best[0]:
                    best = (s_, q, x, y)
    _, q, x, y = best
    for q2 in q * np.linspace(0.98, 1.02, 5):   # refine at full size
        for dy in range(-6, 7):
            for dx in range(-6, 7):
                s_ = score(q2, x + dx, y + dy, mv, 1)
                if s_ > best[0]:
                    best = (s_, q2, x + dx, y + dy)
    iou, pm, x0, y0 = best
    print(f"framing match (IoU of the characters with the start image): {iou:.2f}")
    if iou < 0.5:
        print("Note: the video does not match the start image well (zoomed, cropped or redrawn): look at the check image")
    return pm, x0, y0, tuple(int(c) for c in key), (p, ox, oy)


def video_mask(fr, key, thr=90):
    """Foreground of a video frame without the small specks and the corner watermark."""
    m = ndi.binary_opening(fg_mask(fr, key, thr), iterations=1)
    lab, n = ndi.label(ndi.binary_dilation(m, iterations=2))
    if not n:
        return m
    sizes = ndi.sum(m, lab, range(1, n + 1))
    keep = np.zeros(n + 1, bool)
    keep[1:] = sizes >= 0.15 * sizes.max()
    return m & keep[lab]


def drop_blobs(fr, key, thr=90):
    """The frame with small foreground blobs that touch no character (the corner watermark, specks) painted with the key
    colour. Blobs are grouped with a 3 px dilation, so thin parts of a character (a staff) stay with it."""
    m = fg_mask(fr, key, thr)
    lab, n = ndi.label(ndi.binary_dilation(m, iterations=3))
    if not n:
        return fr
    sizes = ndi.sum(m, lab, range(1, n + 1))
    drop = np.zeros(n + 1, bool)
    drop[1:] = sizes < 0.05 * sizes.max()
    out = fr.copy()
    out[m & drop[lab]] = key
    return out


def shift_of(ref_m, m, r):
    """Whole-frame shift (dx, dy) in px that best puts mask m on ref_m (camera drift), searched within r px."""
    a = ref_m.astype(np.float32)
    best, bs = (0, 0), -1
    small = 4
    A = a[::small, ::small]
    B = m.astype(np.float32)[::small, ::small]
    rr = max(1, r // small)
    for dy in range(-rr, rr + 1):
        for dx in range(-rr, rr + 1):
            s = (A * np.roll(np.roll(B, -dy, 0), -dx, 1)).sum()
            if s > bs:
                bs, best = s, (dx * small, dy * small)
    # refine at full size around the coarse result; keep (0, 0) unless a shift is clearly better (walking legs move too)
    A, B = a, m.astype(np.float32)
    zero = (A * B).sum()
    bs, cx, cy = -1, best[0], best[1]
    for dy in range(cy - small, cy + small + 1):
        for dx in range(cx - small, cx + small + 1):
            s = (A * np.roll(np.roll(B, -dy, 0), -dx, 1)).sum()
            if s > bs:
                bs, best = s, (dx, dy)
    return best if bs > 1.03 * zero else (0, 0)


def sample_cells(frame, x0, y0, p, nx, ny, sub=4):
    """Mean colour of the central part of each cell of an nx x ny grid whose top-left corner is (x0, y0), cells p px."""
    pad = int(max(0, -x0, -y0, x0 + nx * p - frame.shape[1], y0 + ny * p - frame.shape[0])) + 2
    if pad > 2:   # the sheet reaches past the frame edge: pad with the edge colour (the key)
        frame = np.pad(frame, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
        x0, y0 = x0 + pad, y0 + pad
    im = Image.fromarray(frame)
    big =np.array(im.resize((nx * sub, ny * sub), Image.BOX, box=(x0, y0, x0 + nx * p, y0 + ny * p))).astype(np.float32)
    big = big.reshape(ny, sub, nx, sub, 3)[:, 1:sub - 1, :, 1:sub - 1]
    return big.mean((1, 3))


def edge_share(fr, x0, y0, p, slot, key):
    """Share of this character's strong colour edges (top 10%) that fall on cell borders (within 1 video px or 1/6 cell, whichever is more), for x
    (vertical edges) and y (horizontal edges). 1.0 = every edge on the grid; about 2/p = placed at random."""
    sx, sy, ex, ey = slot
    xs, ys = int(round(x0 + sx * p)), int(round(y0 + sy * p))
    H, W = fr.shape[:2]
    reg = fr[max(0, ys):min(H, ys + int((ey - sy) * p)), max(0, xs):min(W, xs + int((ex - sx) * p))].astype(np.float32)
    ox, oy = max(0, ys) - ys, max(0, xs) - xs   # crop offsets
    m = np.abs(reg - np.array(key)).sum(-1) > 120
    g = reg.mean(-1)
    out = []
    for ax, off in ((1, oy), (0, ox)):
        gg = np.abs(np.diff(g, axis=ax))
        mm = (m[:, 1:] | m[:, :-1]) if ax == 1 else (m[1:] | m[:-1])
        vals = gg[mm]
        if len(vals) < 20:
            out.append(None)
            continue
        idx = np.argwhere((gg > np.percentile(vals, 90)) & mm)
        ph = np.mod(idx[:, 1 if ax == 1 else 0] + 0.5 + off, p)
        out.append(float((np.minimum(ph, p - ph) <= max(1.0, p / 6)).mean()))
    return out


def snap_phase(fr, x0, y0, p, slot, key, r=None):
    """Sub-cell offset (dx, dy) in video px that puts this character on the cell grid: the video moves each character by
    fractions of a cell (walk bob), so every slot is snapped on its own, x and y separately, to the offset that puts the
    most of its edges on cell borders. Returns (dx, dy, (x, y) share after, (x, y) share at 0)."""
    r = r if r is not None else int(p // 2)
    zero = edge_share(fr, x0, y0, p, slot, key)
    if zero[0] is None or zero[1] is None:
        return 0, 0, None, None
    bx = max(range(-r, r + 1), key=lambda dx: ((edge_share(fr, x0 + dx, y0, p, slot, key)[0] or 0), -abs(dx)))
    by = max(range(-r, r + 1), key=lambda dy: ((edge_share(fr, x0, y0 + dy, p, slot, key)[1] or 0), -abs(dy)))
    return bx, by, edge_share(fr, x0 + bx, y0 + by, p, slot, key), zero


def unmix_edges(rgba, cells, key, pal):
    """Cells on the character's edge are partly the key colour (video blur): pick the palette colour q for which the cell is
    best explained as a mix t*q + (1-t)*key with t in [0.45, 1], instead of the nearest colour to the mix."""
    m = rgba[..., 3] > 0
    edge = m & ~ndi.binary_erosion(m, border_value=0)
    if not edge.any():
        return
    c = cells[edge].astype(np.float32)[:, None, :]                  # (n, 1, 3)
    q = pal.astype(np.float32)[None]                                # (1, k, 3)
    kk = np.array(key, np.float32)
    dq = q - kk
    t = ((c - kk) * dq).sum(-1) / np.maximum((dq * dq).sum(-1), 1.0)
    t = np.clip(t, 0.45, 1.0)
    res = np.linalg.norm(c - (kk + t[..., None] * dq), axis=-1)
    rgba[edge, :3] = pal[res.argmin(1)]


def clean(fr, min_px=3):
    m = fr[..., 3] > 0
    lab, n = ndi.label(m)
    if n:
        sizes = ndi.sum(m, lab, range(1, n + 1))
        keep = np.zeros(n + 1, bool)
        keep[1:] = sizes >= min_px
        if sizes.max() >= min_px:
            keep[1 + int(np.argmax(sizes))] = True
        m = keep[lab]
    # holes stay holes (the gap between a staff and the body is background); only 1-cell pinholes are closed, with the
    # most common colour around them
    pin = ndi.binary_fill_holes(m) & ~m
    lab2, n2 = ndi.label(pin)
    out = fr.copy()
    if n2:
        sz = ndi.sum(pin, lab2, range(1, n2 + 1))
        for i in np.where(sz == 1)[0]:
            y, x = map(int, np.argwhere(lab2 == i + 1)[0])
            nb = [tuple(out[yy, xx, :3]) for yy, xx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)) if m[yy, xx]]
            if nb:
                out[y, x, :3] = max(set(nb), key=nb.count)
                m[y, x] = True
    out[..., 3] = np.where(m, 255, 0)
    out[~m] = 0
    return out


def align(frames, sw, sh, ground):
    """Each frame: lowest pixel on one ground row, head centred (walk in place, even if the video slid the character)."""
    out = []
    for fr in frames:
        c = np.zeros((sh, sw, 4), np.uint8)
        b = bbox(fr)
        if b is None:
            out.append(c)
            continue
        f = fr[b[1]:b[3], b[0]:b[2]]
        hx = eight.head_x(f) or f.shape[1] / 2
        x = int(round(sw / 2 - hx))
        y = ground - f.shape[0]
        xs, ys = max(0, x), max(0, y)
        fx, fy = xs - x, ys - y
        w, h = min(f.shape[1] - fx, sw - xs), min(f.shape[0] - fy, sh - ys)
        if w > 0 and h > 0:
            c[ys:ys + h, xs:xs + w] = f[fy:fy + h, fx:fx + w]
        out.append(c)
    return out


def save_gif_alpha(frames, path, ms, scale=1, bg=None):
    """GIF; bg=None keeps transparency (one transparent palette index)."""
    ims = []
    for fr in frames:
        if scale > 1:
            fr = np.repeat(np.repeat(fr, scale, 0), scale, 1)
        if bg is not None:
            rgb = fr[..., :3].copy()
            rgb[fr[..., 3] == 0] = bg
            ims.append(Image.fromarray(rgb).quantize(255, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
        else:
            ims.append(fr)
    if bg is None:
        allc = np.unique(np.concatenate([f[f[..., 3] > 0][:, :3] for f in frames if (f[..., 3] > 0).any()]), axis=0)[:255]
        lut = {tuple(c): i + 1 for i, c in enumerate(allc)}
        palette = [255, 0, 255] + [int(v) for c in allc for v in c]
        palette += [0] * (768 - len(palette))
        P = []
        for fr in ims:
            idx = np.zeros(fr.shape[:2], np.uint8)
            m = fr[..., 3] > 0
            cols = fr[m][:, :3]
            idx[m] = [lut.get(tuple(c), 1) for c in cols]
            im = Image.fromarray(idx, "P")
            im.putpalette(palette)
            im.info["transparency"] = 0
            P.append(im)
        ims = P
        ims[0].save(path, save_all=True, append_images=ims[1:], duration=ms, loop=0, disposal=2, transparency=0, optimize=False)
    else:
        ims[0].save(path, save_all=True, append_images=ims[1:], duration=ms, loop=0, disposal=2, optimize=False)


def cmd_pixel(a):
    job = load_job(a.name)
    v = video_of(job, a.tag)
    iw = v.get("idle_walk")
    if iw and a.start is None and a.dur is None and not a.label:
        # idle-then-walk video: read both parts, then join them into one GIF
        video = a.video or str(newest(["*.mp4", "*.webm", "*.mov"], Path(v["start"]).stat().st_mtime, "video"))
        for label, st in (("idle", 0.0), ("walk", iw)):
            print(f"\n== {label}: {st:g}-{st + iw:g} s ==")
            cmd_pixel(argparse.Namespace(**{**vars(a), "video": video, "start": st, "dur": iw, "label": label}))
        d0 = Path(v.get("dir") or OUT / a.name)
        stem = f"{a.name}_{a.tag or 'all'}" if len(v["slots"]) != 9 else f"{a.name}_3x3"
        ms = int(round(1000 / a.fps))
        for suf, kw in (("", {}), ("_x4", {"scale": 4, "bg": (112, 118, 136)})):
            fr = []
            for label in ("idle", "walk"):
                im = Image.open(d0 / label / f"{stem}.gif")
                for k in range(im.n_frames):
                    im.seek(k)
                    fr.append(np.array(im.convert("RGBA")))
            save_gif_alpha(fr, d0 / f"{a.name}_idle_walk{suf}.gif", ms, **kw)
        print(f"\nidle + walk: {d0 / (a.name + '_idle_walk.gif')}  (x4: {a.name}_idle_walk_x4.gif); "
              f"idle in {d0 / 'idle'}, walk in {d0 / 'walk'} (sheet, per-direction GIFs, check image each)")
        return
    if a.start is None:
        a.start = 0.0
    if a.dur is None:
        a.dur = 2.0
    SLOTS_ = [d for d in SLOTS if d in v["slots"]]
    layout = {d: tuple(cr) for d, cr in (v.get("layout") or LAYOUT).items()}
    video = Path(a.video) if a.video else newest(["*.mp4", "*.webm", "*.mov"], Path(v["start"]).stat().st_mtime, "video")
    d0 = Path(v.get("dir") or OUT / a.name)
    if a.label:
        d0 = d0 / a.label
        d0.mkdir(parents=True, exist_ok=True)
    raw = extract(video, a.start, a.dur, a.fps, d0 / "video_frames")
    vid = [np.array(Image.open(f).convert("RGB")) for f in raw]
    p, x0, y0, key, planned = register(vid[0], v)
    print(f"video {vid[0].shape[1]}x{vid[0].shape[0]}, {len(vid)} frames ({a.dur} s at {a.fps} fps from {a.start} s); "
          f"cell {p:.2f} px (planned {planned[0]:.2f}), sheet at ({x0:.1f}, {y0:.1f}) (planned ({planned[1]:.1f}, {planned[2]:.1f})), key {key}")
    if p < 3:
        print("Note: under 3 video px per cell: the read will be coarse")
    pal = np.array(Image.open(job["palette"]).convert("RGB"))[0]
    sw, sh = v["slot"]
    ref_m = video_mask(vid[0], key)
    per = {d: [] for d in SLOTS_}
    drift, spreads, snaps = [], [], []
    for fr in vid:
        fr = drop_blobs(fr, key)
        dx, dy = shift_of(ref_m, video_mask(fr, key), int(3 * p))
        drift.append((dx, dy))
        cx, cy = x0 + dx, y0 + dy
        for d in SLOTS_:
            sx, sy, ex, ey = v["slots"][d]
            px_, py_ = 0, 0
            if not a.no_snap:   # each character on its own grid phase (the video moves them by fractions of a cell)
                px_, py_, s1, s0 = snap_phase(fr, cx, cy, p, (sx, sy, ex, ey), key)
                if s1 is not None and s0 is not None:
                    spreads.append((s0, s1, d, len(per[d])))
                snaps.append((px_, py_))
            cells = sample_cells(fr, cx + sx * p + px_, cy + sy * p + py_, p, ex - sx, ey - sy)
            alpha = np.abs(cells - np.array(key)).sum(-1) > a.key_thr
            rgba = np.zeros(cells.shape[:2] + (4,), np.uint8)
            rgba[..., :3] = np.clip(cells, 0, 255).astype(np.uint8)
            rgba[..., 3] = np.where(alpha, 255, 0)
            rgba = eight.to_palette(rgba, pal)
            unmix_edges(rgba, cells, key, pal)
            per[d].append(clean(rgba))
    mx = max(max(abs(x), abs(y)) for x, y in drift)
    if mx:
        print(f"camera drift corrected: up to {mx} px")
    if spreads:
        b = np.array([s[0] for s in spreads]); f = np.array([s[1] for s in spreads])
        moved = sum(1 for s in snaps if s != (0, 0))
        print(f"on grid (edges on cell borders, x / y; 1.00 = all, {2 * max(1.0, p / 6) / p:.2f} = random): sheet grid {b[:, 0].mean():.2f} / {b[:, 1].mean():.2f} "
              f"-> snapped per character {f[:, 0].mean():.2f} / {f[:, 1].mean():.2f} ({moved} of {len(snaps)} character frames moved)")
        weak = [(s[2], s[3], s[1]) for s in spreads if min(s[1]) < 0.5]
        if weak:
            print(f"Note: {len(weak)} character frames stay under 0.5 on an axis (the video redrew them off any grid): "
                  + ", ".join(f"{d}#{k} {x:.2f}/{y:.2f}" for d, k, (x, y) in weak[:10]) + (" ..." if len(weak) > 10 else "")
                  + "  -> look at them in the check image")
    ground = sh - 2
    if not a.no_align:
        per = {d: align(fr, sw, sh, ground) for d, fr in per.items()}
    # outputs
    fd = d0 / "frames"
    if fd.exists():
        shutil.rmtree(fd)
    (d0 / "gif").mkdir(parents=True, exist_ok=True)
    fd.mkdir(parents=True)
    ms = int(round(1000 / a.fps))
    n = len(vid)
    sheet = np.zeros((len(SLOTS_) * sh, n * sw, 4), np.uint8)
    for r, d in enumerate(SLOTS_):
        for k, fr in enumerate(per[d]):
            Image.fromarray(fr).save(fd / f"{d}_{k:02d}.png")
            sheet[r * sh:(r + 1) * sh, k * sw:(k + 1) * sw] = fr
        save_gif_alpha(per[d], d0 / "gif" / f"{a.name}_{d}.gif", ms)
        save_gif_alpha(per[d], d0 / "gif" / f"{a.name}_{d}_x4.gif", ms, scale=4, bg=(112, 118, 136))
    Image.fromarray(sheet).save(d0 / f"{a.name}_sheet.png")
    # all together, laid out like the video
    allname = f"{a.name}_3x3" if len(SLOTS_) == 9 else f"{a.name}_{a.tag or 'all'}"
    gap = 4
    ncol = max(c for c, _ in layout.values()) + 1
    nrow = max(r for _, r in layout.values()) + 1
    grid_frames = []
    for k in range(n):
        g = np.zeros((nrow * sh + (nrow - 1) * gap, ncol * sw + (ncol - 1) * gap, 4), np.uint8)
        for d, (c, r) in layout.items():
            g[r * (sh + gap):r * (sh + gap) + sh, c * (sw + gap):c * (sw + gap) + sw] = per[d][k]
        grid_frames.append(g)
    save_gif_alpha(grid_frames, d0 / f"{allname}.gif", ms)
    save_gif_alpha(grid_frames, d0 / f"{allname}_x4.gif", ms, scale=4, bg=(112, 118, 136))
    # check image: every 3rd frame of every row, labelled by row order
    pick = list(range(0, n, max(1, n // 8)))[:8]
    chk = np.full((len(SLOTS_) * (sh + 1) + 1, len(pick) * (sw + 1) + 1, 3), (90, 95, 112), np.uint8)
    for r, d in enumerate(SLOTS_):
        for j, k in enumerate(pick):
            fr = per[d][k]
            cell = np.full((sh, sw, 3), (112, 118, 136), np.uint8)
            m = fr[..., 3] > 0
            cell[m] = fr[..., :3][m]
            chk[1 + r * (sh + 1):1 + r * (sh + 1) + sh, 1 + j * (sw + 1):1 + j * (sw + 1) + sw] = cell
    Image.fromarray(np.repeat(np.repeat(chk, 4, 0), 4, 1)).save(d0 / f"{a.name}_check.png")
    meta = {"rows": SLOTS_, "frames": n, "frame_size": [sw, sh], "fps": a.fps, "ms": ms, "video": str(video), "start": a.start,
            "dur": a.dur, "cell_px_in_video": round(p, 3), "palette": [eight._hex(c) for c in pal]}
    (d0 / "sheet.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    counts = {d: int(np.median([(f[..., 3] > 0).sum() for f in per[d]])) for d in SLOTS_}
    ref_n = int((np.array(Image.open(job["ref"]))[..., 3] > 0).sum())
    for d, c in counts.items():
        if c < 0.5 * ref_n or c > 1.6 * ref_n:
            print(f"Note: {d} has {c} pixels per frame (reference {ref_n}): the video may have changed its size or keyed it badly; look at the check image")
    print(f"sheet: {d0 / (a.name + '_sheet.png')}  ({len(SLOTS_)} rows {', '.join(SLOTS_)} x {n} frames of {sw}x{sh} cells)\n"
          f"together: {d0 / (allname + '.gif')}  (x4: {allname}_x4.gif)\n"
          f"per direction: {d0 / 'gif'}\ncheck: {d0 / (a.name + '_check.png')}")


def cmd_show(a):
    job = load_job(a.name)
    if a.stage == "grid":
        show_grid(job)
    else:
        show_video(job, a.tag)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("ref")
    r.add_argument("name")
    r.add_argument("--image", help="the downloaded Gemini image of the pixelbanana canvas (default: newest download)")
    r.add_argument("--pixel", help="use an existing 1x pixel art PNG instead")
    r.add_argument("--height", type=int, help="the size asked (N of the pixelbanana canvas); a larger character is refused")
    r.add_argument("--subject", default="")
    g = sp.add_parser("grid")
    g.add_argument("name")
    g.add_argument("--subject", default="")
    g.add_argument("--out-px", type=pxcanvas.out_px_arg, default=2048)
    rd = sp.add_parser("read")
    rd.add_argument("name")
    rd.add_argument("--image")
    rd.add_argument("--layout", choices=["4x2", "3x3"], default="4x2",
                    help="video start image: 4x2 = every direction idles, then walks (default); 3x3 = centre idle, 8 directions walk")
    rd.add_argument("--idle-walk", type=float, default=4.0, help="4x2: seconds of idle before the walk (default 4)")
    px = sp.add_parser("pixel")
    px.add_argument("name")
    px.add_argument("--video")
    px.add_argument("--start", type=float, help="seconds (default 0; an idle-walk video reads both parts unless --start/--dur is given)")
    px.add_argument("--dur", type=float, help="seconds (default 2, or the idle-walk part length)")
    px.add_argument("--fps", type=int, default=12)
    px.add_argument("--key-thr", type=int, default=120, help="colour distance (sum of RGB) from the key colour that counts as the character")
    px.add_argument("--no-align", action="store_true")
    px.add_argument("--no-snap", action="store_true", help="do not snap each character to its own sub-cell grid phase")
    px.add_argument("--tag", default="", help="a start image made by `video --dirs` (default: the 3x3 one)")
    px.add_argument("--label", default="", help="write the outputs into a subfolder of this name (e.g. idle, walk)")
    vd = sp.add_parser("video", help="start image with only some directions, in one row, at a larger scale")
    vd.add_argument("name")
    vd.add_argument("--dirs", required=True, help="comma list, e.g. C,S (C = idle centre, others walk)")
    vd.add_argument("--tag", default="", help="name of this variant (default: the directions, e.g. c_s)")
    vd.add_argument("--max-scale", type=int, help="cap the scale (start-image px per cell; video px = 2/3 of it at 720p)")
    vd.add_argument("--cols", type=int, help="wrap into rows of this many (default: one row)")
    vd.add_argument("--idle-walk", type=float, help="every character idles until this second, then walks in place")
    sh = sp.add_parser("show")
    sh.add_argument("name")
    sh.add_argument("stage", choices=["grid", "video"])
    sh.add_argument("--tag", default="")
    a = ap.parse_args()
    {"ref": cmd_ref, "grid": cmd_grid, "read": cmd_read, "pixel": cmd_pixel, "show": cmd_show, "video": cmd_video}[a.cmd](a)


if __name__ == "__main__":
    main()
