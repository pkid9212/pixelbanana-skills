"""Make a pixel art sprite sheet of one character with Gemini. Tool used by the /pixelbanana-anim skill.

The canvas holds the reference character (top-left frame) and one gray mannequin per animation frame.
Gemini redraws the canvas with the character in every mannequin's pose; the result is read cell by cell.
Needs the pixelbanana skill next to this one (its lab/tools and lab/pxlab are reused).

  python tools/anim.py ref  <name> <image> [--height H]          # any image → 1x reference PNG (skip if it is already 1x pixel art)
  python tools/anim.py prep <name> <1x ref.png> --action walk [--frames 4] [--subject "..."] [--poses p1,p2,...] [--out-px 1024|2048]
  python tools/anim.py read <name> [--image <downloaded PNG>] [--left] [--ms 150]

Outputs go under lab/Test/: ref/, templates/gemini/ (canvas, spec), prompts/canvas/, gen/gemini/ (download), out/anim/<name>/ (results).
"""
import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

LAB = Path(__file__).resolve().parent.parent
WORK = LAB / "Test"
PB = Path(os.environ.get("PIXELBANANA_LAB") or LAB.parent.parent / "pixelbanana" / "lab")   # the pixelbanana skill's lab folder
if not (PB / "tools" / "gcanvas.py").exists():
    sys.exit(f"pixelbanana not found at {PB}. Install the pixelbanana skill next to pixelbanana-anim (or set PIXELBANANA_LAB).")
sys.path.insert(0, str(PB))
sys.path.insert(0, str(PB / "tools"))
from pxlab import animqa  # noqa: E402
from pxlab.color import delta_e, rgb_to_oklab  # noqa: E402
from pxlab.pixelize import pixelize, pixelize_to_height  # noqa: E402
from pxlab.palette import render_indexed  # noqa: E402
from pxlab.sheet import contact_strip, save_gif  # noqa: E402
from pxlab import canvas as pxcanvas  # noqa: E402
import gcanvas  # noqa: E402

PY = sys.executable
ENV = dict(os.environ, PIXELBANANA_WORK=str(WORK), PYTHONIOENCODING="utf-8")
TPL = WORK / "templates" / "gemini"
PROMPTS = WORK / "prompts" / "canvas"
OUT = WORK / "out" / "anim"
GAP, FOOT = 2, 2

# action → (default frames, poses for n frames, description for the prompt, view, grounded, GIF ms)
ACTIONS = {
    "walk": (4, lambda n: [f"walk{k + 1}" for k in range(4)] if n == 4 else [f"cycle{n}_{k}" for k in range(n)],
             "walk cycle", "side", True, 150),
    "run": (6, lambda n: [f"run{n}_{k}" for k in range(n)], "run cycle", "side", False, 100),
    "attack": (4, lambda n: [f"atk{k + 1}" for k in range(4)], "melee attack (raise, strike, follow through, recover)", "side", True, 110),
    "jump": (4, lambda n: [f"jump{k + 1}" for k in range(4)], "jump (crouch, take off, airborne, land)", "side", False, 130),
    "idle": (2, lambda n: [f"idle{k % 2 + 1}" for k in range(n)], "idle breathing loop", "side", True, 400),
    "walk-front": (4, lambda n: [f"fwalk{k + 1}" for k in range(4)], "walk cycle seen from the front", "front", True, 150),
    "walk-back": (4, lambda n: [f"bwalk{k + 1}" for k in range(4)], "walk cycle seen from the back", "back", True, 150),
}
FIXED = {"attack": 4, "jump": 4, "walk-front": 4, "walk-back": 4}


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", env=ENV, cwd=PB)
    if r.returncode:
        sys.exit((r.stderr or r.stdout).strip())
    return r.stdout.strip()


def bbox(a):
    ys, xs = np.where(a[..., 3] > 0)
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1) if len(xs) else None


def crop(a):
    b = bbox(a)
    return a[b[1]:b[3], b[0]:b[2]] if b else a


def preview(a, k, bg=(112, 118, 136)):
    im = Image.fromarray(a).resize((a.shape[1] * k, a.shape[0] * k), Image.NEAREST)
    out = Image.new("RGB", im.size, bg)
    out.paste(im, (0, 0), im)
    return out


# ---------- ref: any image → 1x reference ----------

def cmd_ref(a):
    im = Image.open(a.image).convert("RGBA")
    arr = np.array(im)
    small_1x = max(im.size) <= 256 and (arr[..., 3] == 0).any()
    if small_1x and not a.height:
        out, how = crop(arr), "already 1x (transparent, ≤ 256 px)"
    else:
        rgb = np.array(Image.open(a.image).convert("RGB")) if not (arr[..., 3] == 0).any() else \
            np.where(arr[..., 3:] > 0, arr[..., :3], np.array([255, 0, 255], np.uint8)).astype(np.uint8)
        res = pixelize_to_height(rgb, a.height) if a.height else pixelize(rgb)
        out = crop(render_indexed(res.indexed, res.palette))
        how = (f"shrunk so the figure is {a.height} cells tall" if a.height else
               f"detected pixel size {res.info['pitch'][0]:.2f} x {res.info['pitch'][1]:.2f} px (confidence {res.info['conf'][0]:.2f}/{res.info['conf'][1]:.2f})")
    d = WORK / "ref"
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{a.name}.png"
    Image.fromarray(out).save(f)
    k = max(1, min(8, 512 // max(out.shape[:2])))
    preview(out, k).save(d / f"{a.name}_x{k}.png")
    cols = len({tuple(p) for p in out[out[..., 3] > 0][:, :3]})
    print(f"reference: {f}  {out.shape[1]}x{out.shape[0]} cells, {cols} colors ({how})\npreview: {d / f'{a.name}_x{k}.png'}")
    if out.shape[0] > 96:
        print("Note: taller than 96 cells. Sheets of tall characters need a 256-cell canvas and few frames; consider --height 64.")


# ---------- prep: canvas + prompt ----------

def poses_for(a):
    if a.poses:
        return a.poses.split(","), "animation", "front" if a.poses.startswith(("f", "b")) else "side", True, a.ms or 150
    n0, fn, desc, view, grounded, ms = ACTIONS[a.action]
    n = a.frames or n0
    if a.action in FIXED and n != FIXED[a.action]:
        sys.exit(f"--action {a.action} has exactly {FIXED[a.action]} frames (use --poses for a custom list)")
    return fn(n), desc, view, grounded, ms


def layout(slots, fw, fh, out_px=1024):
    """Smallest canvas (largest cells) that fits the slots in rows, among those with >= 8 px cells in a result of
    out_px (4 px only as a fallback). Returns (cells, px, rects)."""
    for cells, px in pxcanvas.choices(out_px, (64, 128, 256, 512)):
        for rows in range(1, slots + 1):
            cols = math.ceil(slots / rows)
            w, h = cols * fw + (cols - 1) * GAP, rows * fh + (rows - 1) * GAP
            if w <= cells - 2 and h <= cells - 2 and w >= h * 0.6:
                x0, y0 = (cells - w) // 2, (cells - h) // 2
                rects = [(x0 + (i % cols) * (fw + GAP), y0 + (i // cols) * (fh + GAP), fw, fh) for i in range(slots)]
                return cells, px, rects
    return None


def cmd_prep(a):
    ref = np.array(Image.open(a.ref).convert("RGBA"))
    ref = crop(ref)
    H, Wr = ref.shape[:2]
    if H < 12:
        sys.exit(f"the reference is {H} cells tall; at least 12 is needed")
    poses, desc, view, grounded, ms = poses_for(a)
    sizes = []
    for p in poses:
        base = p[:-2] if p.endswith("_L") else p
        front = base.startswith(("fwalk", "bwalk"))
        m = gcanvas.mannequin(getattr(a, "stand_height", None) or H, ("fwalk" + base[5:]) if base.startswith("bwalk") else base, front=front)
        sizes.append(m.shape[:2])
    fh = max([H] + [s[0] for s in sizes]) + FOOT + max(2, round(H * 0.08))
    reach = 0.6 if (a.action == "attack" or any(p.startswith("atk") for p in poses)) else 0.25   # room for a swung weapon
    fw = max([Wr] + [s[1] for s in sizes]) + max(4, round(H * reach))
    plan = layout(len(poses) + 1, fw, fh, a.out_px)
    if plan is None:
        sys.exit(f"{len(poses)} frames of {fw}x{fh} cells do not fit a canvas usable with {a.out_px} px results. "
                 "Use fewer frames or a smaller reference (ref --height).")
    cells, px, rects = plan
    print(f"canvas {cells} cells ({px} px each uploaded, {pxcanvas.cell_px(cells, a.out_px):g} px in a {a.out_px} px result)")
    w = pxcanvas.warn(cells, a.out_px)
    if w:
        print("Note: " + w)
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "ref").mkdir(exist_ok=True)
    ref_f = WORK / "ref" / f"{a.name}_ref.png"
    Image.fromarray(ref).save(ref_f)
    out = run([PY, str(PB / "tools" / "gcanvas.py"), "make", a.name, "--cells", f"{cells}x{cells}", "--px", str(px),
               "--rects", ";".join(",".join(map(str, r)) for r in rects), "--guide", ",".join([str(ref_f)] + poses),
               "--guide-h", str(H), "--foot", str(FOOT)]
              + (["--mannequin-h", str(a.stand_height)] if getattr(a, "stand_height", None) else []))
    print(out)
    spec_f = TPL / f"{a.name}.json"
    spec = json.loads(spec_f.read_text(encoding="utf-8"))
    spec["anim_job"] = {"ref": str(ref_f), "height": H, "poses": poses, "action": a.action if not a.poses else "custom", "view": view,
                        "grounded": grounded, "ms": a.ms or ms, "subject": a.subject or "", "out_px": a.out_px}
    spec_f.write_text(json.dumps(spec, indent=1), encoding="utf-8")
    n = len(poses)
    rows = len({r[1] for r in rects})
    facing = {"side": "facing right, seen from the side", "front": "seen from the front", "back": "seen from the back"}[view]
    who = f" ({a.subject})" if a.subject else ""
    shading = ""
    if view == "side":   # the mannequins use three grays for depth: tell Gemini which limb is which
        lefty = all(p.endswith("_L") for p in poses)
        near, far = ("left", "right") if lefty else ("right", "left")
        shading = ("The mannequins are shaded by depth: the lightest gray arm and leg are nearest to the viewer, the middle gray is the torso and head, "
                   "and the darkest gray arm and leg are farthest from the viewer, behind the body. "
                   f"Seen from the side like this, the lightest arm and leg are the character's {near.upper()} arm and leg (drawn in front, in the lighter colors) "
                   f"and the darkest arm and leg are the character's {far.upper()} arm and leg (partly hidden behind the body, in the darker shadow colors); "
                   "follow the mannequin exactly for which leg is in front and which is behind. ")
    text = (f"The attached image is a pixel art canvas: a {cells} x {cells} grid of square cells, each cell exactly {px} x {px} px, "
            f"drawn as a magenta checkerboard so that every cell is visible. It has {n + 1} light gray frames of {fw} x {fh} cells in {rows} row{'s' if rows > 1 else ''}. "
            f"The top-left frame holds a finished pixel art game character{who}, {H} cells tall: each of its art pixels is one checker cell. "
            f"Each of the other {n} frames holds a flat gray placeholder mannequin showing one pose of a {desc}, in order from left to right and top to bottom. "
            f"{shading}"
            f"Draw this canvas again as a sprite sheet: the same character in every frame that has a mannequin, {facing}, in that mannequin's pose, "
            f"at the mannequin's place, at the same scale as the top-left character and with its feet on the same row as the mannequin's feet. "
            f"Every frame shows exactly the same character: the same outfit, colors, proportions, outline, hair and equipment as the top-left character; "
            f"only the pose changes. The top-left frame shows the top-left character. The mannequins do not appear in the result. "
            "Every art pixel is exactly ONE checker cell, aligned to the checkerboard, not smaller and not larger. "
            "In the result, the checkerboard, the gray frames and the mannequins are replaced by one flat solid magenta #FF00FF background. "
            "Same image size, nothing else: no text, labels, numbers, borders, floor or shadow. 1-cell dark outline, limited palette, no anti-aliasing, no gradients.")
    PROMPTS.mkdir(parents=True, exist_ok=True)
    pf = PROMPTS / f"_{a.name}.txt"
    pf.write_text(text, encoding="utf-8")
    print(f"\nposes: {', '.join(poses)}\ncanvas: {TPL / (a.name + '.png')}\npreview: {TPL / (a.name + '_1x.png')}\nprompt: {pf}\n---\n{text}")


# ---------- read: download → sheet, GIF ----------

def snap_colors(fr, ref, max_de=10.0):
    """Snap frame colors to the nearest reference color when they are close (keeps the palette consistent across frames)."""
    rc = np.unique(ref[ref[..., 3] > 0][:, :3], axis=0)
    m = fr[..., 3] > 0
    if not m.any() or not len(rc):
        return fr, 0
    cols, inv = np.unique(fr[m][:, :3], axis=0, return_inverse=True)
    d = delta_e(rgb_to_oklab(cols)[:, None], rgb_to_oklab(rc)[None])
    j = d.argmin(1)
    near = d[np.arange(len(cols)), j] <= max_de
    new = np.where(near[:, None], rc[j], cols)
    out = fr.copy()
    out[m, :3] = new[inv.ravel()]
    return out, int(near.sum())


def split_frames(sheet, rects, notes, first=1):
    """Cut the animation frames (all but the first rect). A frame takes every connected blob that overlaps its rect most,
    so a weapon swung past the frame edge stays with its character. All frames get the same window: the rect widened on every side."""
    fg = sheet[..., 3] > 0
    lab, n = ndi.label(ndi.binary_dilation(fg, iterations=1))
    lab = np.where(fg, lab, 0)
    owner = np.zeros(n + 1, int) - 1
    best = np.zeros(n + 1)
    for i, (x0, y0, x1, y1) in enumerate(rects):
        ids, cnt = np.unique(lab[y0:y1, x0:x1], return_counts=True)
        for k, c in zip(ids, cnt):
            if k and c > best[k]:
                owner[k], best[k] = i, c
    Hs, Ws = fg.shape
    yy, xx = np.mgrid[0:Hs, 0:Ws]
    dist = np.stack([np.maximum(np.maximum(x0 - xx, xx - (x1 - 1)), 0) + np.maximum(np.maximum(y0 - yy, yy - (y1 - 1)), 0)
                     for x0, y0, x1, y1 in rects])
    nearest = dist.argmin(0)            # the rect each cell is closest to
    split = np.zeros_like(fg)
    for k in range(1, n + 1):           # a blob spread over two frames means two characters touch: split it by the nearest rect
        hits = [i for i, (x0, y0, x1, y1) in enumerate(rects) if i != owner[k] and (lab[y0:y1, x0:x1] == k).sum() > max(50, 0.25 * best[k])]
        if hits:
            split |= lab == k
            notes.append(f"frames {owner[k]} and {hits[0]} touch; they were split at the frame border")
    fw = rects[0][2] - rects[0][0]
    fh = rects[0][3] - rects[0][1]
    E = max(fw, fh) // 2
    out = []
    for i, (x0, y0, x1, y1) in enumerate(rects[first:], start=first):
        win = np.zeros((fh + 2 * E, fw + 2 * E, 4), np.uint8)
        wx0, wy0 = x0 - E, y0 - E
        sx0, sy0, sx1, sy1 = max(0, wx0), max(0, wy0), min(Ws, x1 + E), min(Hs, y1 + E)
        part = sheet[sy0:sy1, sx0:sx1]
        lb, sp = lab[sy0:sy1, sx0:sx1], split[sy0:sy1, sx0:sx1]
        mine = (lb > 0) & np.where(sp, nearest[sy0:sy1, sx0:sx1] == i, np.isin(lb, np.where(owner == i)[0]))
        win[sy0 - wy0:sy1 - wy0, sx0 - wx0:sx1 - wx0][mine] = part[mine]
        out.append(win)
    return out, notes


def shift_y(fr, dy):
    out = np.zeros_like(fr)
    if dy >= 0:
        out[dy:] = fr[:fr.shape[0] - dy]
    else:
        out[:dy] = fr[-dy:]
    return out


def trim_common(frames, pad=1):
    """Crop all frames to the union of their drawings (+pad), so they keep their relative positions."""
    boxes = [bbox(fr) for fr in frames if bbox(fr)]
    if not boxes:
        return frames
    x0, y0 = max(0, min(b[0] for b in boxes) - pad), max(0, min(b[1] for b in boxes) - pad)
    x1 = min(frames[0].shape[1], max(b[2] for b in boxes) + pad)
    y1 = min(frames[0].shape[0], max(b[3] for b in boxes) + pad)
    return [fr[y0:y1, x0:x1] for fr in frames]


def ref_match(sheet, spec, ref):
    """How closely the redrawn top-left frame matches the reference: (silhouette IoU, share of same colors)."""
    x0, y0, x1, y1 = spec["placed"][0]
    ma = ref[..., 3] > 0
    best = (0.0, 0.0)
    for dy in range(-2, 3):             # the grid may be read a cell off: try small shifts
        for dx in range(-2, 3):
            if y0 + dy < 0 or x0 + dx < 0:
                continue
            got = sheet[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
            if got.shape[:2] != ref.shape[:2]:
                continue
            mb = got[..., 3] > 0
            iou = (ma & mb).sum() / max(1, (ma | mb).sum())
            if iou > best[0]:
                both = ma & mb
                same = (delta_e(rgb_to_oklab(ref[..., :3][both]), rgb_to_oklab(got[..., :3][both])) < 10).mean() if both.any() else 0.0
                best = (float(iou), float(same))
    return best


def cmd_read(a):
    spec_f = TPL / f"{a.name}.json"
    spec = json.loads(spec_f.read_text(encoding="utf-8"))
    job = spec["anim_job"]
    img = Path(a.image) if a.image else WORK / "gen" / "gemini" / f"{a.name}.png"
    if not a.image:
        print(run([PY, str(PB / "tools" / "gemini_import.py"), a.name, "--magenta"]))
    d = OUT / a.name
    print(run([PY, str(PB / "tools" / "gcanvas.py"), "read", str(img), "--spec", str(spec_f), "--out", str(d / "read"), "--keep-dots", "--colors", "32"]))
    info = json.loads((d / "read" / "info.json").read_text(encoding="utf-8"))
    # an image that is not at the canvas resolution is never used (never shrunk or re-read on another grid): resend until it is
    if info.get("split", 1) != 1:
        sys.exit("REJECTED: Gemini split the cells in half (drawn at another resolution than the canvas). Resend the same canvas in a new chat.")
    if not info.get("grid_ok") or min(info.get("on_grid") or [0]) < 0.9:
        sys.exit(f"REJECTED: off grid (on-grid edges {info.get('on_grid')}, need 0.9), not drawn at the canvas resolution. Resend the same canvas in a new chat.")
    w = pxcanvas.check_result(info["image"][0], job.get("out_px"), spec["cells"][0])
    if w:
        print("Note: " + w)
    sheet = np.array(Image.open(d / "read" / "sheet.png").convert("RGBA"))
    ref = np.array(Image.open(job["ref"]).convert("RGBA"))
    iou, same = ref_match(sheet, spec, ref)
    H = job["height"]
    frames, notes = split_frames(sheet, spec["frames"], [])
    for i, fr in enumerate(frames, start=1):
        b = bbox(fr)
        if b is None:
            notes.append(f"frame {i} is empty")
            continue
        h = b[3] - b[1]
        if not 0.7 * H <= h <= 1.35 * H and job["poses"][i - 1].split("_")[0] not in ("jump1", "jump3", "idle2"):
            notes.append(f"frame {i} is {h} cells tall (reference {H})")
    if job["grounded"] and not a.no_align:     # put every frame's lowest pixel on the same ground row
        ground = max(bbox(fr)[3] for fr in frames if bbox(fr))
        frames = [shift_y(fr, ground - bbox(fr)[3]) if bbox(fr) else fr for fr in frames]
    frames = trim_common(frames)
    fh, fw = frames[0].shape[:2]
    snapped = 0
    if not a.no_snap:
        out = []
        for fr in frames:
            fr, k = snap_colors(fr, ref)
            out.append(fr)
            snapped += k
        frames = out
    if a.left:
        frames = [fr[:, ::-1].copy() for fr in frames]
    d.mkdir(parents=True, exist_ok=True)
    cols = a.cols or len(frames)
    rows = math.ceil(len(frames) / cols)
    sh = np.zeros((rows * fh, cols * fw, 4), np.uint8)
    for i, fr in enumerate(frames):
        sh[(i // cols) * fh:(i // cols + 1) * fh, (i % cols) * fw:(i % cols + 1) * fw] = fr
        Image.fromarray(fr).save(d / f"{a.name}_{i + 1:02d}.png")
    sheet_f = d / f"{a.name}_sheet.png"
    Image.fromarray(sh).save(sheet_f)
    k = max(1, min(8, 1600 // max(sh.shape[1], 1)))
    preview(sh, k).save(d / f"{a.name}_sheet_x{k}.png")
    ms = a.ms or job["ms"]
    gk = max(2, min(8, 384 // max(fw, fh)))
    save_gif(frames, d / f"{a.name}.gif", scale=gk, ms=ms)
    refpad = np.zeros((fh, fw, 4), np.uint8)
    rb = ref[:, ::-1] if a.left else ref
    rh, rw = rb.shape[:2]
    ground = max((bbox(fr)[3] for fr in frames if bbox(fr)), default=fh)
    oy, ox = max(0, ground - rh), max(0, (fw - rw) // 2)
    refpad[oy:oy + rh, ox:ox + rw] = rb[:fh - oy, :fw - ox]
    Image.fromarray(contact_strip([refpad] + frames, scale=gk)).save(d / f"{a.name}_check.png")
    nonempty = [fr for fr in frames if fr[..., 3].any()]
    qa = animqa.animation_qa(nonempty, loop=True) if len(nonempty) > 1 else {}
    meta = {"name": a.name, "action": job["action"], "poses": job["poses"], "frames": len(frames), "frame_size": [fw, fh],
            "layout": [cols, rows], "ms": ms, "facing": "left" if a.left else ("right" if job["view"] == "side" else job["view"]),
            "grid_ok": info.get("grid_ok"), "on_grid": info["on_grid"], "ref_silhouette_iou": round(iou, 3), "ref_same_colors": round(same, 3),
            "snapped_colors": snapped, "notes": notes, "qa": qa}
    (d / "sheet.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"\nsheet: {sheet_f}  ({len(frames)} frames of {fw}x{fh} cells, {cols}x{rows})")
    print(f"gif: {d / (a.name + '.gif')}  ({ms} ms per frame)\ncheck: {d / (a.name + '_check.png')}  (reference + frames)")
    print(f"reference redrawn in the top-left frame: silhouette {iou:.0%}, same colors {same:.0%}")
    if qa:
        print("qa: " + animqa.fmt(qa))
    for n in notes:
        print("Note: " + n)
    if iou < 0.6:
        print("Note: Gemini changed the reference frame a lot; the character may drift. Compare the check image and resend if it does.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("ref", help="make a 1x reference PNG from any image")
    s.add_argument("name")
    s.add_argument("image")
    s.add_argument("--height", type=int, help="shrink so the figure is this many cells tall (for illustrations or to resize)")
    s.set_defaults(fn=cmd_ref)
    s = sub.add_parser("prep", help="make the canvas and prompt")
    s.add_argument("name")
    s.add_argument("ref", help="1x reference PNG (transparent background, character facing right for side actions)")
    s.add_argument("--action", choices=list(ACTIONS), default="walk")
    s.add_argument("--frames", type=int, help="walk: 4, 6 or 8; run: 4–8; idle: 2–4 (other actions are fixed at 4)")
    s.add_argument("--poses", help="custom comma-separated mannequin poses instead of --action (see gcanvas.py)")
    s.add_argument("--subject", help="short English description of the character (helps Gemini keep details)")
    s.add_argument("--ms", type=int, help="GIF frame time (default per action)")
    s.add_argument("--stand-height", type=int, help="standing height of the mannequins in cells (default: the reference height; "
                   "set it when the reference itself is crouched)")
    s.add_argument("--out-px", type=pxcanvas.out_px_arg, default=1024,
                   help="size of the images Gemini returns on the account in use: 1024 (default) or 2048 (Google membership account)")
    s.set_defaults(fn=cmd_prep)
    s = sub.add_parser("read", help="read the Gemini image into a sprite sheet and GIF")
    s.add_argument("name")
    s.add_argument("--image", help="a Gemini image you already have (default: import the newest one from Downloads)")
    s.add_argument("--left", action="store_true", help="mirror the frames to face left")
    s.add_argument("--cols", type=int, help="frames per row in the sheet (default: all in one row)")
    s.add_argument("--ms", type=int, help="GIF frame time")
    s.add_argument("--no-align", action="store_true", help="keep vertical positions as drawn")
    s.add_argument("--no-snap", action="store_true", help="keep colors as drawn")
    s.set_defaults(fn=cmd_read)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
