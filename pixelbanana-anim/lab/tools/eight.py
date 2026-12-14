"""8-direction idle + walk sprite sheet of one character with Gemini. Main tool of the /pixelbanana-anim skill.

Directions: S (front), SE, E (side), NE, N (back) are drawn by Gemini; SW, W, NW are mirrors of SE, E, NE.
Stages (one Gemini image each):
  turn   reference + 5 directions x (idle1 standing, idle2 breathing dip: upper body one cell lower)
  walkA  per row: that direction's character (from turn) + 4 walk mannequins, rows S, SE, E   (rows per canvas depend on size)
  walkB  rows NE, N
  fixN   (redo) single frames redrawn, e.g. walk frames that lost the held item
One palette per character (fixed from the turn): every frame is mapped onto it in build.
Held items: check BOTH hands. --held-right "a sword" --held-left "a round shield" puts a rod in each holding hand
(brown = right, blue = left) and names the items in every prompt (--held "..." --hand right|left still works for one item).
Every idle and walk prompt says the face must not change.

  # no reference: make one first (the pixelbanana axe canvas, front view)
  python tools/eight.py new  <name> "<subject>" [--height 32] [--out-px 1024|2048]   # → Gemini → python tools/eight.py ref <name>
--out-px: the size of the images Gemini returns on the account (1024, or 2048 on a Google membership account; SKILL.md step 3
checks it). Canvases are chosen so result cells are 8 px or more (4 px only as a fallback): 1024 → 128 cells, 2048 → up to 256 cells.
  # a reference image (any size, pixel art or illustration): kept as the ORIGINAL, not shrunk to pixel art.
  # Gemini sees only the original (attached after each canvas) and draws the pixel art character itself in the turn.
  python tools/eight.py ref  <name> [<image>] [--height 32]       # --height = target character height in cells
  python tools/eight.py prep <name> --subject "..." [--held-right "..."] [--held-left "..."] [--height H] [--out-px 1024|2048]
  python tools/eight.py read <name> <stage> [--image <PNG>]          # after each Gemini image; prints the next canvases; builds at the end
  python tools/eight.py redo <name> N:walk2 W:walk3 ...               # redraw frames (mirrored rows redo SE/E/NE) → read <name> fixN
  python tools/eight.py show <name> [<stage>]                       # print a stage's canvas + prompt again (to resend)
  python tools/eight.py build <name> [--ms-idle 400 --ms-walk 140]   # sheet, frames, GIF (run by read after the last stage)
  python tools/eight.py mannequins [--height 32]                     # sample mannequin sheet (lab/samples/)
"""
import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import anim  # noqa: E402  (sets up the pixelbanana imports)
from anim import PB, PY, ENV, WORK, TPL, PROMPTS, bbox, crop, preview, snap_colors  # noqa: E402
import gcanvas  # noqa: E402
from pxlab import canvas as pxcanvas  # noqa: E402  (canvas size for the result resolution: 1024 or 2048 px)

LAB = anim.LAB
OUT = WORK / "out" / "eight"
ON_GRID_MIN = 0.9   # share of the drawing's edges that fall on canvas cell borders; below it the image is not at the canvas resolution
SAMPLES = LAB / "samples"
GAP, FOOT = 2, 2

DIRS = ["S", "SE", "E", "NE", "N"]                       # drawn by Gemini
YAW = {"S": 0, "SE": 45, "E": 90, "NE": 135, "N": 180}   # 0 = facing the viewer, 90 = facing right
MIRROR = {"SW": "SE", "W": "E", "NW": "NE"}
ORDER8 = ["S", "SE", "E", "NE", "N", "NW", "W", "SW"]   # sheet rows (clockwise from the front)
DIR_TXT = {
    "S": "front view, facing the viewer",
    "SE": "three-quarter front view, facing down-right (we see the face and the right side of the body)",
    "E": "side view, facing right",
    "NE": "three-quarter back view, facing up-right (we see the back and the right side, the face turned away)",
    "N": "back view, facing away from the viewer",
}
IDLE = ["idle1", "idle2"]
WALK = ["walk1", "walk2", "walk3", "walk4"]
PITCH = 20.0        # camera looks down this many degrees (top-down RPG view)
EYE = (60, 60, 74)
TORSO, HAIR = (146, 146, 158), (104, 104, 118)
PROP = {"right": (132, 92, 56), "left": (56, 96, 150)}   # held-item rods: brown (right hand), blue (left hand), never gray
PROP_NAME = {"right": "brown", "left": "blue"}
HANDS = ("right", "left")


def held_of(job):
    """Held items as {hand: item}; old jobs stored one item as held + hand."""
    h = job.get("held")
    if isinstance(h, str):
        return {job.get("hand", "right"): h} if h else {}
    return dict(h or {})


def held_from_args(a):
    held = {}
    if getattr(a, "held", None):
        held[a.hand] = a.held
    if getattr(a, "held_right", None):
        held["right"] = a.held_right
    if getattr(a, "held_left", None):
        held["left"] = a.held_left
    return {k: held[k] for k in HANDS if k in held}


def prop_of(held):
    """Mannequin rod marker: None, 'right', 'left' or 'both'."""
    return "both" if len(held) == 2 else next(iter(held), None)


# How a held item is gripped, read from the character's first frame (the front reference). The rod is a fixed direction in
# body space, so every direction and every walk pose shows the item pointing the same way as in that first frame.
# Each entry: (butt, tip) as functions of the hand point (l, up, f) and the hand's outward side s (-1 right, +1 left).
GRIPS = {
    "up":       lambda l, up, f, s: ((l, up - 0.07, f - 0.03), (l, up + 0.32, f + 0.14)),
    "down":     lambda l, up, f, s: ((l, up + 0.06, f - 0.02), (l, max(0.08, up - 0.42), f + 0.14)),
    "down-out": lambda l, up, f, s: ((l - s * 0.01, up + 0.05, f), (l + s * 0.17, max(0.08, up - 0.36), f + 0.08)),
    "staff":    lambda l, up, f, s: ((l, 0.03, f + 0.05), (l, 1.06, f + 0.05)),
    "upright":  lambda l, up, f, s: ((l, max(0.05, up - 0.30), f + 0.06), (l, up + 0.34, f + 0.06)),
    "forward":  lambda l, up, f, s: ((l, up - 0.02, f - 0.10), (l, up + 0.04, f + 0.44)),
}
GRIP_TXT = {
    "up": "held raised, pointing up",
    "down": "held down along its side, the blade or tip pointing straight toward the ground",
    "down-out": "held low and angled away from the body, the blade or tip pointing down and outward",
    "staff": "held upright beside the body, its foot on the ground and its top above the head",
    "upright": "held upright by its middle, vertical, one end above the hand and one below",
    "forward": "held level, pointing forward the way the character faces",
}
GRIP = {}   # {hand: grip}; set from the job (prep --grip-right/--grip-left); a hand not listed uses "up"


def grip_from_args(a, held):
    g = {h: getattr(a, f"grip_{h}", None) for h in held}
    return {h: v for h, v in g.items() if v}
TONES = {"leg": ((96, 96, 110), (118, 118, 132), (172, 172, 184)), "arm": ((112, 112, 126), (178, 178, 190), (198, 198, 208))}


# ---------- mannequin: a simple 3D figure turned to a direction and projected ----------

def _pose(name):
    near_leg, far_leg, near_arm, far_arm = gcanvas.POSES[name][:4]
    arm = lambda a: a if isinstance(a, tuple) else (a, a + 14)
    return near_leg, far_leg, arm(near_arm), arm(far_arm)


def _chain(root, angs, length):
    """Points of a limb in body space (l, up, f): angles in degrees from straight down, + = forward."""
    pts = [root]
    l, up, f = root
    for a in angs:
        r = math.radians(a)
        up, f = up - math.cos(r) * length / len(angs), f + math.sin(r) * length / len(angs)
        pts.append((l, up, f))
    return pts


def _figure(pose):
    """Body-space parts of the figure, the lowest foot on the ground (up = 0). Units: standing height = 1."""
    near_leg, far_leg, near_arm, far_arm = _pose(pose)
    hip, sh, leg, arm = 0.40, 0.70, 0.38, 0.32
    parts = {
        "leg_r": _chain((-0.085, hip, 0.0), near_leg, leg), "leg_l": _chain((0.085, hip, 0.0), far_leg, leg),
        "arm_r": _chain((-0.20, sh, 0.0), near_arm, arm), "arm_l": _chain((0.20, sh, 0.0), far_arm, arm),
    }
    low = min(parts["leg_r"][-1][1], parts["leg_l"][-1][1]) - 0.025
    parts = {k: [(l, up - low, f) for l, up, f in v] for k, v in parts.items()}
    return parts, hip - low, sh - low


def _proj(p, yaw):
    """Body space → (x right, y down, depth toward the viewer)."""
    l, up, f = p
    t, k = math.radians(yaw), math.radians(PITCH)
    x = l * math.cos(t) + f * math.sin(t)
    d = -l * math.sin(t) + f * math.cos(t)
    return x, -up * math.cos(k) + d * math.sin(k), d


def _lab(cols):
    return anim.rgb_to_oklab(np.asarray(cols, np.uint8))


def master_palette(ref, frames, de=12.0, max_colors=32):
    """One palette per character: every reference color, plus colors Gemini drew that the reference lacks
    (e.g. the back of a cape) when they are used on many pixels and are clearly different from the palette."""
    pal = [tuple(c) for c in np.unique(ref[ref[..., 3] > 0][:, :3], axis=0)]
    parts = [f[f[..., 3] > 0][:, :3] for f in frames if (f[..., 3] > 0).any()]
    if not parts:
        return np.array(pal, np.uint8)
    allpx = np.concatenate(parts)
    cols, cnt = np.unique(allpx, axis=0, return_counts=True)
    min_px = max(8, int(len(allpx) * 0.004))
    for i in np.argsort(-cnt):
        if cnt[i] < min_px or len(pal) >= max_colors:
            break
        if anim.delta_e(_lab([cols[i]])[:, None], _lab(pal)[None]).min() > de:
            # the group of near colors around it, weighted
            near = anim.delta_e(_lab(cols)[:, None], _lab([cols[i]])[None])[:, 0] <= de / 2
            w = cnt[near][:, None]
            pal.append(tuple(int(v) for v in (cols[near] * w).sum(0) / w.sum()))
    return np.array(pal, np.uint8)


def to_palette(fr, pal):
    """Every opaque pixel → the nearest palette color (OKLab). Alpha stays binary."""
    m = fr[..., 3] > 0
    if not m.any():
        return fr.copy()
    cols, inv = np.unique(fr[m][:, :3], axis=0, return_inverse=True)
    j = anim.delta_e(_lab(cols)[:, None], _lab(pal)[None]).argmin(1)
    out = fr.copy()
    out[m, :3] = pal[j][inv.ravel()]
    out[..., 3] = np.where(m, 255, 0)
    return out


# ---------- face: found by its skin color in the head; kept the same in every frame ----------

def _hex(c):
    return "#%02X%02X%02X" % tuple(int(v) for v in c[:3])


def _rgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def _head_rows(fr):
    b = bbox(fr)
    return (b[1], b[1] + max(4, int((b[3] - b[1]) * 0.4))) if b else None


def skin_of(fr):
    """The face's skin color: the most used light, warm (skin hue) color in the head (top 40%)."""
    hr = _head_rows(fr)
    if not hr:
        return None
    reg = fr[hr[0]:hr[1]]
    px = reg[reg[..., 3] > 0][:, :3]
    cols, cnt = np.unique(px, axis=0, return_counts=True)
    lab = _lab(cols)
    hue = np.degrees(np.arctan2(lab[:, 2], lab[:, 1]))
    ch = np.hypot(lab[:, 1], lab[:, 2])   # skin: light (not a red beard), moderately warm (not blonde hair, not gray metal)
    ok = (lab[:, 0] > 0.75) & (hue >= 25) & (hue <= 72) & (ch > 0.04) & (ch < 0.13)
    if not ok.any():
        return None
    return tuple(int(v) for v in cols[int(np.argmax(np.where(ok, cnt, -1)))])


def face_spans(fr, skin):
    """Per head row: (x0, x1) from the leftmost to the rightmost skin pixel. Together they are the face."""
    hr = _head_rows(fr)
    if not hr or skin is None:
        return {}
    m = np.zeros(fr.shape[:2], bool)
    m[hr[0]:hr[1]] = (fr[hr[0]:hr[1], :, 3] > 0) & (fr[hr[0]:hr[1], :, :3] == skin).all(-1)
    # the face = the largest connected patch of skin (stray pixels of that color, e.g. on horns or hair, are not the face)
    seen = np.zeros_like(m)
    best = []
    for y0, x0 in zip(*np.nonzero(m)):
        if seen[y0, x0]:
            continue
        comp, stack = [], [(y0, x0)]
        seen[y0, x0] = True
        while stack:
            y, x = stack.pop()
            comp.append((y, x))
            for yy, xx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1), (y + 1, x + 1), (y + 1, x - 1), (y - 1, x + 1), (y - 1, x - 1)):
                if 0 <= yy < m.shape[0] and 0 <= xx < m.shape[1] and m[yy, xx] and not seen[yy, xx]:
                    seen[yy, xx] = True
                    stack.append((yy, xx))
        if len(comp) > len(best):
            best = comp
    sp = {}
    for y, x in best:
        a, b = sp.get(int(y), (int(x), int(x)))
        sp[int(y)] = (min(a, int(x)), max(b, int(x)))
    return {y: v for y, v in sp.items() if v[1] > v[0]}


def face_info(ref):
    """Skin color and the dark face colors (eyes, brows) of the reference front view."""
    skin = skin_of(ref)
    if skin is None:
        return None
    px = [ref[y, x0:x1 + 1] for y, (x0, x1) in face_spans(ref, skin).items()]
    px = np.concatenate(px) if px else np.zeros((0, 4), np.uint8)
    px = px[px[:, 3] > 0][:, :3]
    cols = np.unique(px, axis=0) if len(px) else np.zeros((0, 3), np.uint8)
    dark = [c for c in cols if len(cols) and _lab([c])[0, 0] < 0.5]
    allc, cnt = np.unique(ref[ref[..., 3] > 0][:, :3], axis=0, return_counts=True)
    dk = _lab(allc)[:, 0] < 0.35
    outline = _hex(allc[int(np.argmax(np.where(dk, cnt, -1)))]) if dk.any() else None
    return {"skin": _hex(skin), "dark": [_hex(c) for c in dark], "colors": [_hex(c) for c in cols], "outline": outline}


def fix_face_colors(fr, face):
    """Dark pixels inside the face (eyes, brows) → the nearest of the reference's dark face colors. Returns (frame, pixels changed)."""
    if not face or not face.get("dark"):
        return fr, 0
    dark = np.array([_rgb(h) for h in face["dark"]], np.uint8)
    out = fr.copy()
    n = 0
    outline = np.array(_rgb(face["outline"]), np.uint8) if face.get("outline") else None
    isdark = lambda x, y: out[y, x, 3] > 0 and _lab(out[y, x, :3][None])[0, 0] < 0.5
    for y, (x0, x1) in face_spans(out, _rgb(face["skin"])).items():
        if outline is not None:   # an eye on the edge of the face (next to the hair): one cell past the skin, never the outline
            if x0 >= 2 and isdark(x0 - 1, y) and (out[y, x0 - 1, :3] != outline).any() and out[y, x0 - 2, 3] > 0 and not isdark(x0 - 2, y):
                x0 -= 1
            if x1 + 2 < out.shape[1] and isdark(x1 + 1, y) and (out[y, x1 + 1, :3] != outline).any() and out[y, x1 + 2, 3] > 0 and not isdark(x1 + 2, y):
                x1 += 1
        seg = out[y, x0:x1 + 1]
        m = seg[..., 3] > 0
        if not m.any():
            continue
        sel = m & (_lab(seg[..., :3])[:, 0] < 0.5)
        if sel.any():
            new = dark[anim.delta_e(_lab(seg[sel][:, :3])[:, None], _lab(dark)[None]).argmin(1)]
            n += int((new != seg[sel][:, :3]).any(1).sum())
            seg[sel, :3] = new
    return out, n


def lock_face(src, fr, face):
    """Copy the face of src (the direction's idle1) onto fr at fr's face position: the face is the same in every frame.
    Skipped (returns False) when the faces differ in size by more than one cell (a turned head)."""
    if not face:
        return fr, False
    skin = _rgb(face["skin"])
    a, b = face_spans(src, skin), face_spans(fr, skin)
    if not a or not b:
        return fr, False
    box = lambda sp: (min(v[0] for v in sp.values()), min(sp), max(v[1] for v in sp.values()) + 1, max(sp) + 1)
    A, B = box(a), box(b)
    if abs((A[2] - A[0]) - (B[2] - B[0])) > 1 or abs((A[3] - A[1]) - (B[3] - B[1])) > 1:
        return fr, False
    dx = int(round(((B[0] + B[2]) - (A[0] + A[2])) / 2))
    dy = B[1] - A[1]
    out = fr.copy()
    for y, (x0, x1) in a.items():
        ty = y + dy
        if not 0 <= ty < out.shape[0]:
            continue
        seg = src[y, x0:x1 + 1]
        tx0, tx1 = max(0, x0 + dx), min(out.shape[1], x1 + 1 + dx)
        seg = seg[tx0 - (x0 + dx):tx0 - (x0 + dx) + (tx1 - tx0)]
        m = seg[..., 3] > 0
        out[ty, tx0:tx1][m] = seg[m]
    return out, True


def palette_txt():
    return ("Use only the colors that the finished character already has (its palette): no new colors, no new shades, "
            "the same color for the same part in every frame. ")


def bob(fr, dip=1):
    """Idle breathing pose for the idle2 mannequin: everything above the waist moves down `dip` cells, the legs stay.
    (Only the mannequin is made this way; Gemini draws the character's idle2.)"""
    b = bbox(fr)
    if not b:
        return fr.copy()
    top, bot = b[1], b[3]
    h = bot - top
    lo, hi = top + int(h * 0.42), top + int(h * 0.64)
    cut = min(range(max(lo, top + 1), max(hi, lo + 1) + 1), key=lambda r: ((fr[r] != fr[r - 1]).any(-1).sum(), abs(r - (lo + hi) / 2)))
    out = fr.copy()
    for _ in range(dip):
        out[top + 1:cut + 1] = out[top:cut].copy()
        out[top] = 0
    return out


def mannequin8(h, direction, pose, prop=None):
    """Gray mannequin (RGBA, 1 cell = 1 px) for one of S, SE, E, NE, N (or SW, W, NW = mirrored) and a pose name.
    prop = 'right' / 'left' / 'both': a rod in that hand (the character's own side; brown right, blue left) marks a held item.
    idle2 = idle1 with the upper body one cell lower (the breathing dip Gemini draws for idle2).
    Returns (image, anchor): anchor = (x, y) of the point on the ground under the hips, in image cells."""
    if pose == "idle2":
        im, anc = mannequin8(h, direction, "idle1", prop)
        return bob(im), anc
    if direction in MIRROR:
        im, (ax, ay) = mannequin8(h, MIRROR[direction], pose, prop)
        return im[:, ::-1].copy(), (im.shape[1] - 1 - ax, ay)
    yaw = YAW[direction]
    S = 6
    u = h * S / (0.99 * math.cos(math.radians(PITCH)) + 0.05)     # standing figure ≈ h cells on screen
    W = H = int(h * 2.0) * S
    ox, oy = W / 2, H * 0.80
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    parts, hip, sh = _figure(pose)
    bx = BODY_SX if BODY else 1.0       # fitted: the body (not the head) widened or narrowed to the character's build
    Ph = lambda p: (lambda x, y, dd: (ox + x * u, oy + y * u, dd))(*_proj(p, yaw))
    P = lambda p: Ph((p[0] * bx, p[1], p[2]))
    head = (0.0, sh + 0.17, 0.0)
    draws = []

    def shade(dep, kind):   # limbs: lighter when nearer to the viewer; legs darker than the torso, arms lighter
        tones = TONES[kind]
        return tones[2] if dep > 0.03 else tones[0] if dep < -0.03 else tones[1]

    for name, pts in parts.items():
        width = (0.125 if name.startswith("leg") else 0.09) * u * bx
        q = [P(p) for p in pts]
        dep = sum(p[2] for p in q[1:]) / (len(q) - 1)
        foot = None
        if name.startswith("leg"):   # the foot points the way the figure faces
            l, up, f = pts[-1]
            foot = (P((l, up, f - 0.02)), P((l, up, f + 0.09)))
        draws.append((dep, name[:3], q, width, foot))
    rods = []
    for hand in (HANDS if prop == "both" else (prop,) if prop else ()):   # held item: a rod through the hand, in the grip's direction
        l, up, f = parts["arm_r" if hand == "right" else "arm_l"][-1]
        butt, tip = GRIPS[GRIP.get(hand, "up")](l, up, f, -1 if hand == "right" else 1)
        rods.append((hand, [P(butt), P(tip)]))   # drawn last, on top: a marker, visible even in the far hand
    tw =(0.34 * abs(math.cos(math.radians(yaw))) + 0.21 * abs(math.sin(math.radians(yaw)))) * u * bx
    draws.append((0.0, "torso", (P((0, hip - 0.03, 0)), P((0, sh + 0.04, 0))), tw, None))
    draws.sort(key=lambda t: t[0])
    for dep, kind, q, width, foot in draws:
        if kind == "torso":
            (x0, y0, _), (x1, y1, _) = q
            d.rounded_rectangle([x0 - width / 2, y1, x0 + width / 2, y0], radius=0.06 * u, fill=TORSO)
            continue
        col = PROP[kind[5:]] if kind.startswith("prop_") else shade(dep, kind)
        d.line([(x, y) for x, y, _ in q], fill=col, width=int(width), joint="curve")
        for x, y, _ in q:
            d.ellipse([x - width / 2, y - width / 2, x + width / 2, y + width / 2], fill=col)
        if foot:
            (fx0, fy0, _), (fx1, fy1, _) = foot
            d.line([(fx0, fy0), (fx1, fy1)], fill=col, width=int(width * 0.95))
            for x, y in ((fx0, fy0), (fx1, fy1)):
                d.ellipse([x - width * 0.47, y - width * 0.47, x + width * 0.47, y + width * 0.47], fill=col)
    hx, hy, _ = Ph(head)
    r = 0.155 * u
    back = math.cos(math.radians(yaw)) < -0.3
    d.ellipse([hx - r, hy - r, hx + r, hy + r], fill=TORSO)
    if back:   # back views: the back of the head is darker (hair), so N never reads as S
        d.ellipse([hx - r * 0.82, hy - r * 0.55, hx + r * 0.82, hy + r * 0.95], fill=HAIR)
    nx, ny, nd = Ph((0.0, head[1] - 0.03, 0.19))          # nose: shows the facing direction in side and 3/4 views
    if nd > -0.05 and abs(nx - hx) > 0.3 * r:
        d.ellipse([nx - 0.05 * u, ny - 0.05 * u, nx + 0.05 * u, ny + 0.05 * u], fill=TORSO)
    for side in (-1, 1):                                  # eyes, only where they face the viewer
        ex, ey, ed = Ph((side * 0.065, head[1] + 0.01, 0.135))
        if ed > 0.02:
            d.ellipse([ex - 0.032 * u, ey - 0.04 * u, ex + 0.032 * u, ey + 0.04 * u], fill=EYE)
    hb = bbox(np.array(im))   # the figure alone: a long rod (a staff above the head) never changes the figure's size
    for hand, q in rods:
        col, width = PROP[hand], 0.055 * u
        d.line([(x, y) for x, y, _ in q], fill=col, width=int(width))
        for x, y, _ in q:
            d.ellipse([x - width / 2, y - width / 2, x + width / 2, y + width / 2], fill=col)
    a = np.array(im)
    if BODY:   # fitted to the reference character: scaled evenly (no stretch) to the body height, the lowest foot on the floor
        ub = bbox(a)
        hw, hh = hb[2] - hb[0], hb[3] - hb[1]
        th = h - BODY[2]                       # the character's top rows above its head (horns, hat) stay free
        k = th / hh
        up_x, dn_x = int(round((hb[1] - ub[1]) * k)), int(round((ub[3] - hb[3]) * k))
        tw = max(3, int(round((ub[2] - ub[0]) * k)))
        out = np.array(Image.fromarray(a[ub[1]:ub[3], ub[0]:ub[2]]).resize((tw, up_x + th + dn_x), Image.NEAREST))
        out[..., 3] = np.where(out[..., 3] > 0, 255, 0)
        return out, (int(round((ox - ub[0]) * k)), up_x + th)   # anchor on the figure's bottom row: feet on the character's floor
    small = np.array(Image.fromarray(a).resize((W // S, H // S), Image.NEAREST))
    small[..., 3] = np.where(small[..., 3] > 0, 255, 0)
    b = bbox(small)
    out = small[b[1]:b[3], b[0]:b[2]]
    return out, (int(round(ox / S)) - b[0], int(round(oy / S)) - b[1])


BODY = None          # (width, height, top) of the reference character; set by set_body() from the job
BODY_SX = 1.0        # body width factor that gives the front standing mannequin the character's width


def head_extra(ref):
    """Rows at the top of the character above its head proper (horns, hat tips, a raised ear): rows much narrower than
    the head. The mannequin's head starts below them. At most 15% of the height."""
    rows = (ref[..., 3] > 0).sum(1)
    rows = rows[rows > 0]
    if not len(rows):
        return 0
    head = rows[: max(3, len(rows) // 3)].max()
    n = 0
    while n < len(rows) and rows[n] < 0.5 * head:
        n += 1
    return int(min(n, round(0.15 * len(rows))))


def set_body(w, h, top=0):
    """Mannequins are drawn fitted to the reference character: w = its front width, h = its height, top = rows above
    its head (horns, hat). The body is widened or narrowed (not the head) so the front standing mannequin is w wide."""
    global BODY, BODY_SX
    if not (w and h):
        BODY, BODY_SX = None, 1.0
        return
    BODY, BODY_SX = (int(w), int(h), int(top)), 1.0
    for _ in range(4):
        cur = mannequin8(int(h), "S", "idle1")[0].shape[1]
        if cur == BODY[0]:
            break
        BODY_SX = min(2.2, max(0.6, BODY_SX * BODY[0] / cur))


def extents(h, items):
    """Max reach of mannequins around their anchor: (left, right, up, down) in cells."""
    L = R = U = D = 0
    for it in items:
        im, (ax, ay) = mannequin8(h, *it)
        L, R = max(L, ax), max(R, im.shape[1] - ax)
        U, D = max(U, ay), max(D, im.shape[0] - ay)
    return L, R, U, D


# ---------- canvases ----------

def checker(w, h, a, b):
    return gcanvas.checker(w, h, a, b)


def fit(cols, rows, fw, fh, out_px=1024):
    w, h = cols * fw + (cols - 1) * GAP, rows * fh + (rows - 1) * GAP
    cells, px = pxcanvas.first_fit(out_px, lambda c: w <= c - 2 and h <= c - 2)
    return (cells, px) if cells else None


def plan_rows(out_px, tw, fh, nrows):
    """Canvas for nrows rows of tw x fh cells: canvases with >= 8 px result cells first, then the fewest canvases,
    then the smallest canvas (largest cells). Returns (cells, px, rows per canvas) or (None, None, None)."""
    best = None
    for cells, px in pxcanvas.choices(out_px):
        if tw > cells - 2 or fh > cells - 2:
            continue
        per = max(1, (cells - 2 + GAP) // (fh + GAP))
        key = (pxcanvas.cell_px(cells, out_px) < pxcanvas.GOOD, math.ceil(nrows / per), cells)
        if best is None or key < best[0]:
            best = (key, cells, px, per)
    return best[1:] if best else (None, None, None)


def make_canvas(name, cells, px, rects, items, H):
    """items: per rect (kind, data). kind 'man' = (direction, pose); 'png' = RGBA array placed bbox-centered on the floor."""
    img = checker(cells, cells, gcanvas.MAG_L, gcanvas.MAG_D)
    gray = checker(cells, cells, gcanvas.GRY_L, gcanvas.GRY_D)
    placed = []
    for (x0, y0, x1, y1), (kind, data) in zip(rects, items):
        img[y0:y1, x0:x1] = gray[y0:y1, x0:x1]
        if kind == "man":
            spr, (ax, ay) = mannequin8(H, *data)
            px0, py0 = (x0 + x1) // 2 - ax, y1 - FOOT - ay
        else:
            spr = crop(data)
            px0, py0 = (x0 + x1) // 2 - spr.shape[1] // 2, y1 - FOOT - spr.shape[0]
        sh, sw = spr.shape[:2]
        m = spr[..., 3] > 0
        sub = img[py0:py0 + sh, px0:px0 + sw]
        sub[m[:sub.shape[0], :sub.shape[1]]] = spr[..., :3][:sub.shape[0], :sub.shape[1]][m[:sub.shape[0], :sub.shape[1]]]
        placed.append([px0, py0, px0 + sw, py0 + sh])
    TPL.mkdir(parents=True, exist_ok=True)
    big = np.repeat(np.repeat(img, px, axis=0), px, axis=1)
    Image.fromarray(big).save(TPL / f"{name}.png", optimize=True)
    Image.fromarray(img).save(TPL / f"{name}_1x.png")
    fw = max(r[2] - r[0] for r in rects)
    fh = max(r[3] - r[1] for r in rects)
    spec = {"name": name, "cells": [cells, cells], "px": px, "size": [cells * px, cells * px], "layout": [1, 1], "gutter": GAP,
            "frame": [fw, fh], "frames": rects, "guides": [k for k, _ in items], "guide_h": H, "foot": FOOT, "placed": placed}
    (TPL / f"{name}.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")
    return spec


def grid_rects(cells, cols, rows, fw, fh, top_row=None):
    """rows of cols frames, centered; top_row = (w, h) of an extra single frame centered above them."""
    tw = cols * fw + (cols - 1) * GAP
    th = rows * fh + (rows - 1) * GAP + ((top_row[1] + GAP) if top_row else 0)
    x0, y0 = (cells - tw) // 2, (cells - th) // 2
    rects = []
    if top_row:
        w, h = top_row
        rx = (cells - w) // 2
        rects.append([rx, y0, rx + w, y0 + h])
        y0 += h + GAP
    for r in range(rows):
        for c in range(cols):
            x, y = x0 + c * (fw + GAP), y0 + r * (fh + GAP)
            rects.append([x, y, x + fw, y + fh])
    return rects


TAIL = ("Every art pixel is exactly ONE checker cell, aligned to the checkerboard, not smaller and not larger. "
        "In the result, the checkerboard, the gray frames and the mannequins are replaced by one flat solid magenta #FF00FF background. "
        "Same image size, nothing else: no text, labels, numbers, borders, floor or shadow. 1-cell dark outline, limited palette, no anti-aliasing, no gradients.")


def head_txt(cells, px):
    return (f"The attached image is a pixel art canvas: a {cells} x {cells} grid of square cells, each cell exactly {px} x {px} px, "
            "drawn as a magenta checkerboard so that every cell is visible. ")


def held_txt(held, src, walk=False):
    """held = {hand: item}; src = where the items' look comes from (e.g. 'the leftmost frame of the row')."""
    if not held:
        return ""
    items = " and ".join(f"{item} in its {hand} hand (marked by the {PROP_NAME[hand]} rod in the mannequin's {hand} hand)" for hand, item in held.items())
    both = len(held) == 2
    grips = " ".join(f"The {item} is {GRIP_TXT[GRIP[hand]]}, exactly as in {src}: it keeps this same direction and grip in every frame "
                     "and every facing direction, as its rod shows; it is never flipped, raised, lowered, turned around or held another way. "
                     for hand, item in held.items() if hand in GRIP)
    return (f"The character holds {items}. " + grips
            + ("It holds something in BOTH hands: check both hands in every frame and keep both items. " if both else
               f"Check both hands in every frame: the {next(iter(held))} hand holds the item, the other hand stays as in {src}. ")
            + "In every frame draw each held item complete and clearly visible in its own hand, gripped where its rod is and pointing the way the rod points "
            f"(the rods are only markers: each item keeps its own shape, length and colors, as in {src}); "
            + ("the items move with the hands as the arms swing but keep pointing the same way; " if walk else "")
            + "no item is ever dropped, hidden, shortened, swapped between the hands or moved to the other hand. ")


def face_txt(src, face=None):
    cols = ""
    if face:
        cols = (f"The face uses exactly the same colors in every frame and every direction: skin {face['skin']}"
                + (f"; eyes and other dark facial features {', '.join(face['dark'])}, never gray, never the helmet, hair or outline color"
                   if face.get("dark") else "") + ". ")
    return (f"The face never changes: in every frame keep exactly the same face as {src}, the same eyes (shape, size, color and spacing), "
            "eyebrows, nose, mouth, expression, face shape, skin color and hairstyle, copied pixel for pixel. " + cols +
            "Idle and walk move only the body: never redraw, restyle, recolor, "
            "resize or shift the facial features (in back views the face is hidden and the hair stays the same). ")


def size_txt(H):
    return (f"Size: the mannequins have exactly the character's size. Draw the character in every frame exactly {H} cells tall and as wide as "
            "its mannequin: never taller, wider or larger than the mannequin, and never smaller; a step only moves the legs, it never makes the character taller. ")


ORIG_TXT = ("The second attached image is the original picture of this character: follow it for the face and the details, "
            "simplified only as much as the cell size needs. ")


def turn_prompt(cells, px, dirs, H, subject, orig, held=None, top=True, face=None):
    """top=True: a pixel art reference in a top frame (character from a description). top=False: no top frame, the character
    comes only from the original picture attached as the second image. dirs = the columns' directions."""
    who = f" ({subject})" if subject else ""
    n = len(dirs)
    cols = "; ".join(f"{i + 1}. {DIR_TXT[d]}" for i, d in enumerate(dirs))
    src = "the top character" if top else "the original picture"
    mann = ("The columns are facing directions, from left to right: " + cols + ". "
            "The dark dots on a mannequin's head are its eyes and the bump is its nose: they show where it faces; the lighter limbs are nearer to the viewer. "
            "The upper row is a relaxed standing pose. The lower row is the next frame of a calm idle breathing loop: the same standing pose with the head, "
            "shoulders, arms and torso exactly one cell lower and the legs and feet unchanged. Draw each lower frame as a copy of the frame above it "
            "with only this one-cell dip: every color and detail, and the whole face, stay the same. ")
    if top:
        return (head_txt(cells, px) +
                f"It has {2 * n + 1} light gray frames: one at the top and two rows of {n} below it. "
                f"The top frame holds a finished pixel art game character{who}, {H} cells tall: each of its art pixels is one checker cell. "
                "Each frame below holds a flat gray placeholder mannequin. " + mann
                + held_txt(held, src) + face_txt(src, face) + size_txt(H)
                + ("The second attached image shows the same character in more detail. " if orig else "") +
                "Draw this canvas again as a sprite sheet: the same character in every frame that has a mannequin, turned to that column's direction, "
                "in that mannequin's pose, at the mannequin's place, at the same scale as the top character, with its feet on the same row as the mannequin's feet. "
                "Every frame shows exactly the same character: the same outfit, colors, proportions, outline, hair and equipment as the top character; "
                "only the direction and the pose change. " + palette_txt() +
                "The top frame shows the top character. The mannequins do not appear in the result. " + TAIL)
    return (head_txt(cells, px) +
            f"It has {2 * n} light gray frames in two rows of {n}, each holding a flat gray placeholder mannequin {H} cells tall. "
            f"The second attached image is the original picture of a game character{who}: it is the only reference for the character. " + mann
            + held_txt(held, src) + face_txt(src, face) + size_txt(H) +
            f"Draw this canvas again as a pixel art sprite sheet: in every frame, that character redrawn as pixel art {H} cells tall "
            "(each of its art pixels is one checker cell), turned to that column's direction, in that mannequin's pose, at the mannequin's place "
            "and as tall as the mannequin, with its feet on the same row as the mannequin's feet. "
            "Every frame shows exactly the same character as the original picture: the same outfit, colors, proportions, hair, face and equipment, "
            "simplified only as much as the cell size needs; only the direction and the pose change. "
            "Use one small palette taken from the original picture's colors, and the same color for the same part in every frame. "
            "The mannequins do not appear in the result. " + TAIL)


def walk_blocks_prompt(cells, px, dirs, H, subject, held=None, orig=False, face=None):
    """Walk canvas in blocks (one per direction, side by side): the character on top, the 4 walk poses below in 2 rows of 2."""
    who = f" ({subject})" if subject else ""
    nb = len(dirs)
    names = ["left", "right"] if nb == 2 else ["only"]
    parts = "; ".join(f"{names[i]} part: {DIR_TXT[d]}" for i, d in enumerate(dirs))
    src = "the top frame of its part"
    return (head_txt(cells, px) +
            (f"It is divided into {nb} parts side by side, one per facing direction: {parts}. " if nb > 1 else
             f"It shows one facing direction: {DIR_TXT[dirs[0]]}. ") +
            f"{'Each part has' if nb > 1 else 'It has'} 5 light gray frames: one at the top, and two rows of two below it. The top frame holds a finished "
            f"pixel art game character{who} facing {'that part' if nb > 1 else 'this'} direction, {H} cells tall: each of its art pixels is one checker cell. "
            "The four frames below it hold flat gray placeholder "
            "mannequins showing the four poses of a walk cycle in that direction, in reading order: upper row left then right, lower row left then right "
            "(the dark dots on a head are the eyes, the lighter limbs are nearer to the viewer). "
            + held_txt(held, src, walk=True) + face_txt(src, face) + size_txt(H) + (ORIG_TXT if orig else "") +
            "Draw this canvas again as a sprite sheet: in every frame that has a mannequin, the same character as the top frame of its part, facing the same "
            "direction, in that mannequin's pose, at the mannequin's place, at the same scale, with its feet on the same row as the mannequin's feet. "
            "Every frame shows exactly the same character: the same outfit, colors, proportions, outline, face, hair and equipment; only the pose changes. "
            + palette_txt() +
            "The top frame of each part shows its character. The mannequins do not appear in the result. " + TAIL)


def block_rects(cells, nb, fw, fh):
    """nb direction blocks side by side, each 2 frames wide and 3 high: per block [character, walk1, walk2, walk3, walk4]
    (the character top left, the walk poses in 2 rows of 2 below), so frame index = block * 5 + k as in the row layout."""
    g = grid_rects(cells, 2 * nb, 3, fw, fh)
    rects = []
    for b in range(nb):
        c = 2 * b
        top = g[c]
        x_mid = (g[c][0] + g[c + 1][2]) // 2      # the character centred over its two columns
        rects.append([x_mid - fw // 2, top[1], x_mid - fw // 2 + fw, top[3]])
        rects += [g[2 * nb + c], g[2 * nb + c + 1], g[4 * nb + c], g[4 * nb + c + 1]]
    return rects


def walk_prompt(cells, px, dirs, H, subject, held=None, orig=False, face=None):
    who = f" ({subject})" if subject else ""
    rows = "; ".join(f"row {i + 1}: {DIR_TXT[d]}" for i, d in enumerate(dirs))
    nr = len(dirs)
    src = "the leftmost frame of the row"
    return (head_txt(cells, px) +
            f"It has {nr * 5} light gray frames in {nr} row{'s' if nr > 1 else ''} of five. Each row is one facing direction: {rows}. "
            f"The leftmost frame of each row holds a finished pixel art game character{who} facing that row's direction, {H} cells tall: "
            "each of its art pixels is one checker cell. The other four frames of each row hold flat gray placeholder mannequins showing the four poses "
            "of a walk cycle in that direction, in order from left to right (the dark dots on a head are the eyes, the lighter limbs are nearer to the viewer). "
            + held_txt(held, src, walk=True) + face_txt(src, face) + size_txt(H) + (ORIG_TXT if orig else "") +
            "Draw this canvas again as a sprite sheet: in every frame that has a mannequin, the same character as the leftmost frame of its row, facing the same "
            "direction, in that mannequin's pose, at the mannequin's place, at the same scale, with its feet on the same row as the mannequin's feet. "
            "Every frame shows exactly the same character: the same outfit, colors, proportions, outline, face, hair and equipment; only the pose changes. "
            + palette_txt() +
            "The leftmost frame of each row shows its character. The mannequins do not appear in the result. " + TAIL)


POSE_TXT = {"idle1": "standing", "idle2": "idle breathing dip (upper body one cell lower)",
            "walk1": "walk contact pose", "walk2": "walk passing pose", "walk3": "walk contact pose with the other leg forward",
            "walk4": "walk passing pose on the other leg"}


def fix_prompt(cells, px, rows, H, subject, held=None, orig=False, face=None):
    """rows: [(direction, [pose, ...]), ...]; each row = the character + one mannequin per pose to redraw."""
    who = f" ({subject})" if subject else ""
    src = "the leftmost frame of the row"
    desc = "; ".join(f"row {i + 1} ({DIR_TXT[d]}): " + ", ".join(f"frame {k + 2} = {POSE_TXT[p]}" for k, p in enumerate(ps))
                     for i, (d, ps) in enumerate(rows))
    return (head_txt(cells, px) +
            f"It has {len(rows)} row{'s' if len(rows) > 1 else ''} of light gray frames: {desc}. "
            f"The leftmost frame of each row holds a finished pixel art game character{who}, {H} cells tall: each of its art pixels is one checker cell. "
            "The other frames of each row hold flat gray placeholder mannequins facing that row's direction (the dark dots on a head are the eyes, "
            "the lighter limbs are nearer to the viewer). "
            + held_txt(held, src, walk=True) + face_txt(src, face) + size_txt(H) + (ORIG_TXT if orig else "") +
            "Draw this canvas again as a sprite sheet: in every frame that has a mannequin, the same character as the leftmost frame of its row, facing the "
            "row's direction, in that mannequin's pose, at the mannequin's place, at the same scale, with its feet on the same row as the mannequin's feet. "
            "Every frame shows exactly the same character: the same outfit, colors, proportions, outline, face, hair and equipment; only the pose changes. "
            + palette_txt() +
            "The leftmost frame of each row shows its character. The mannequins do not appear in the result. " + TAIL)


# ---------- job state ----------

def job_path(name):
    return OUT / name / "job.json"


def load_job(name):
    p = job_path(name)
    if not p.exists():
        sys.exit(f"no job {name}: run prep first")
    job = json.loads(p.read_text(encoding="utf-8"))
    set_body(*(job.get("body") or (None, None)))   # older jobs: plain mannequins
    GRIP.clear()
    GRIP.update(job.get("grip") or {})              # older jobs: rods pointing up
    return job


def save_job(job):
    p = job_path(job["name"])
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(job, indent=1, ensure_ascii=False), encoding="utf-8")


def save_palette(job, pal):
    f = OUT / job["name"] / "palette.png"
    Image.fromarray(np.concatenate([pal[None], np.full((1, len(pal), 1), 255, np.uint8)], axis=2)).save(f)
    job["palette"] = str(f)


def load_palette(job, ref, frames):
    if job.get("palette") and Path(job["palette"]).exists():
        return np.array(Image.open(job["palette"]).convert("RGB"))[0]
    pal = master_palette(ref, frames)
    save_palette(job, pal)
    save_job(job)
    return pal


def print_stage(job, st):
    print(f"\n[{st['id']}] canvas: {TPL / (st['canvas'] + '.png')}")
    if st.get("orig"):
        print(f"[{st['id']}] second image: {st['orig']}")
    print(f"[{st['id']}] preview: {TPL / (st['canvas'] + '_1x.png')}")
    print(f"[{st['id']}] prompt: {PROMPTS / ('_' + st['canvas'] + '.txt')}")
    print("---\n" + (PROMPTS / f"_{st['canvas']}.txt").read_text(encoding="utf-8"))


# ---------- commands ----------

def new_mannequin(a):
    """No reference, fixed cell: a front mannequin exactly a.height cells tall, feet on the cell's floor, in a frame of
    a.frame x a.frame cells; the pixelbanana axe in a corner frame shows the pixel size and style. Gemini draws the
    character over the mannequin, so its size and feet are set by the mannequin, not by a number in the prompt."""
    H, F = a.height, a.frame
    if H > F - 2 * FOOT:
        sys.exit(f"--height {H} does not fit a {F}-cell frame with {FOOT} free rows at the bottom (max {F - 2 * FOOT})")
    held = held_from_args(a)
    prop = prop_of(held)
    set_body(None, None)
    plain = mannequin8(H, "S", "idle1")[0]
    w = a.width or int(round(plain.shape[1] * H / plain.shape[0]))
    set_body(w, H, 0)
    cells, px = pxcanvas.first_fit(a.out_px, lambda c: c >= 4 * F)
    if cells is None:
        sys.exit(f"no canvas for a {F}-cell frame with {a.out_px} px results")
    x0 = (cells - F) // 2
    axe = np.array(Image.open(PB / "templates" / "gemini" / "exemplars" / "axe_32.png").convert("RGBA"))
    sw = max(axe.shape[:2]) + 4
    FH = H + FOOT   # the frame is the character's own height: Gemini fills the frame it is given, whatever the mannequin
    x0 = (cells - FH) // 2   # square frames only: Gemini ignores the canvas for a non-square one
    rects = [[x0, x0, x0 + FH, x0 + FH], [4, 4, 4 + sw, 4 + sw]]
    items = [("man", ("S", "idle1", prop)), ("png", axe)]
    cname = f"{a.name}_new"
    make_canvas(cname, cells, px, rects, items, H)
    who = f": {a.subject}" if a.subject else ""
    hold = ""
    if held:
        hold = ("It holds " + " and ".join(f"{it} in its {h} hand (marked by the {PROP_NAME[h]} rod in the mannequin's {h} hand)"
                                           for h, it in held.items()) + "; draw each item complete in its own hand. ")
    prompt = (head_txt(cells, px) +
              f"It has two light gray frames. The small frame in the top left corner holds a sample axe that only shows the pixel size and "
              f"drawing style: each of its art pixels is one checker cell. The large frame of {FH} x {FH} cells holds a flat gray placeholder "
              f"mannequin {H} cells tall, its head at the top edge of the frame, standing and facing the viewer (the dark dots on its head are its eyes). "
              f"Draw this canvas again with one finished pixel art game character seen from the front{who}, standing relaxed, in the place of the "
              f"mannequin: exactly as tall as the mannequin ({H} cells from the top of the hat, hair or head to the soles, everything on the head "
              "included), about as wide as the mannequin's body (clothes and hair may stick out a little at the sides), centered on it; a tall hat or helmet does not make it taller: "
              "shorten the body under it so the top of the hat touches the top edge of the frame, with its feet "
              "on the same row as the mannequin's feet. Every part of the character stays inside the large frame. " + hold +
              "Clear readable face, simple shapes, a small palette. The axe and the mannequin do not appear in the result. " + TAIL)
    PROMPTS.mkdir(parents=True, exist_ok=True)
    (PROMPTS / f"_{cname}.txt").write_text(prompt, encoding="utf-8")
    d = WORK / "ref"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{a.name}_new.json").write_text(json.dumps({"height": H, "frame": F, "width": w, "held": held, "subject": a.subject},
                                                    indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"front mannequin {w}x{H} cells in a {H + FOOT}x{H + FOOT} frame (cell {F}x{F} in the sheet), feet {FOOT} rows above its floor; canvas {cells} cells "
          f"({px} px each uploaded, {pxcanvas.cell_px(cells, a.out_px):g} px in a {a.out_px} px result)")
    print_stage({"name": a.name}, {"id": "new", "canvas": cname})
    print(f"\nNext: draw it in Gemini, then  python tools/eight.py ref {a.name} --pb-image <PNG>")


def ref_from_mannequin(a, d, meta):
    """Read the `new --frame` canvas: the character drawn over the mannequin becomes the 1x reference."""
    if not a.pb_image:
        sys.exit("give the downloaded Gemini image:  ref <name> --pb-image <PNG>")
    frames, info, notes, spec = read_stage_image({"name": a.name}, {"id": "new", "canvas": f"{a.name}_new"}, a.pb_image)
    for n in notes:
        print("Note: " + n)
    if bbox(frames[0]) is None:
        sys.exit("the character frame is empty: resend the canvas")
    ref = crop(frames[0])
    (d / f"{a.name}.json").unlink(missing_ok=True)
    Image.fromarray(ref).save(d / f"{a.name}.png")
    preview(ref, 8).save(d / f"{a.name}_x8.png")
    h, w = ref.shape[:2]
    print(f"reference: {d / (a.name + '.png')}  {w}x{h} cells (target {meta['height']} tall in a {meta['frame']}x{meta['frame']} cell)\n"
          f"preview: {d / (a.name + '_x8.png')}")
    if abs(h - meta["height"]) > 1 or w > meta["frame"] - 2:
        print(f"Note: the character is {w}x{h}, not {meta['height']} tall within {meta['frame'] - 2} wide: resend the canvas "
              f"Test/templates/gemini/{a.name}_new.png with its prompt in a new chat")


def cmd_new(a):
    """No reference: make one with the pixelbanana axe canvas (front view)."""
    if a.frame:
        new_mannequin(a)
        return
    n = a.height
    out = subprocess.run([PY, str(PB / "tools" / "gemini_pixel.py"), "prep", a.name, str(n), a.subject, "--kind", "front",
                          "--out-px", str(a.out_px)],
                         capture_output=True, text=True, encoding="utf-8", cwd=PB)
    if out.returncode:
        sys.exit(out.stderr or out.stdout)
    print(out.stdout.strip())
    print(f"\nNext: draw it in Gemini, then  python tools/eight.py ref {a.name}   (reads the pixelbanana result)")


def cmd_ref(a):
    d = WORK / "ref"
    d.mkdir(parents=True, exist_ok=True)
    if a.image:
        ref_original(a, d)
        return
    meta_new = d / f"{a.name}_new.json"
    if meta_new.exists() and (TPL / f"{a.name}_new.json").exists():   # case B with a mannequin canvas (new --frame)
        ref_from_mannequin(a, d, json.loads(meta_new.read_text(encoding="utf-8")))
        return
    # case B: the pixelbanana result of `new` (already a small 1x pixel art front view): used as a pixel art reference
    (d / f"{a.name}.json").unlink(missing_ok=True)
    for old in d.glob(f"{a.name}.png"):   # a rejected read must not leave an earlier reference behind
        old.unlink()
    for old in d.glob(f"{a.name}_x*.png"):
        old.unlink()
    r = subprocess.run([PY, str(PB / "tools" / "gemini_pixel.py"), "read", a.name] + (["--image", a.pb_image] if a.pb_image else []),
                       capture_output=True, text=True, encoding="utf-8", cwd=PB)
    print(r.stdout.strip())
    if r.returncode:
        sys.exit((r.stderr or r.stdout).strip() + f"\nNo reference was made. Resend the same canvas in a new chat, then  python tools/eight.py ref {a.name} --pb-image <PNG>")
    res = json.loads((PB / "Test" / "out" / "gemini" / "pixel" / a.name / "result.json").read_text(encoding="utf-8"))
    # the drawing is used exactly as Gemini drew it on the canvas grid: never shrunk, enlarged or re-read on another grid
    if res.get("split", 1) != 1 or not res.get("grid_ok") or min(res.get("on_grid") or [0]) < ON_GRID_MIN:
        sys.exit(f"REJECTED: the image is not at the canvas resolution. Resend the same canvas in a new chat, then  python tools/eight.py ref {a.name} --pb-image <PNG>")
    img = str(PB / "Test" / "out" / "gemini" / "pixel" / a.name / f"{a.name}_{res['size'][0]}x{res['size'][1]}.png")
    arr = np.array(Image.open(img).convert("RGBA"))
    b = bbox(arr)
    if b is None:
        sys.exit("REJECTED: the frame is empty. Resend the same canvas in a new chat.")
    h1 = b[3] - b[1]
    if a.height and h1 > a.height:
        sys.exit(f"REJECTED: the character is {h1} cells tall, taller than the {a.height} cells asked; it is never shrunk. "
                 f"Resend the same canvas in a new chat (or make a new canvas with a smaller  new --height).")
    if a.height and h1 < a.height:
        print(f"Note: the character is {h1} cells tall (asked {a.height}); it is kept at its own size, never enlarged.")
    args = [PY, str(LAB / "tools" / "anim.py"), "ref", a.name, img]   # 1x pixel art: cropped only, kept at its drawn size
    r = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    print(r.stdout.strip())
    if r.returncode:
        sys.exit(r.stderr or r.stdout)


def ref_original(a, d):
    """Case A: keep the original image as the only reference (no pixel art shrink). Gemini gets it attached after every canvas
    and draws the pixel art character itself in the turn stage. Tiny images (1x pixel art) are enlarged with nearest neighbour
    so Gemini can read them; the target height defaults to 32 cells, or to the height of a small 1x pixel art image."""
    src = Path(a.image)
    im = Image.open(src).convert("RGBA")
    arr = np.array(im)
    transparent = (arr[..., 3] == 0).any()
    b = bbox(arr) if transparent else (0, 0, arr.shape[1], arr.shape[0])
    if b is None:
        sys.exit(f"{src} is empty")
    bw, bh = b[2] - b[0], b[3] - b[1]
    small_1x = max(arr.shape[:2]) <= 256 and transparent
    height = a.height or (bh if small_1x and 16 <= bh <= a.max_height else a.default_height)
    k = math.ceil(512 / max(im.size)) if max(im.size) < 512 else 1
    if k > 1:
        im = im.resize((im.width * k, im.height * k), Image.NEAREST)
    f = d / f"{a.name}_orig.png"
    im.save(f)
    (d / f"{a.name}.png").unlink(missing_ok=True)   # no 1x pixel art reference in this mode
    meta = {"orig": str(f.resolve()), "source": str(src.resolve()), "height": int(height), "aspect": round(bw / bh, 4)}
    (d / f"{a.name}.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"original reference: {f}  ({im.width}x{im.height} px{f', enlarged x{k}' if k > 1 else ''}; not shrunk to pixel art)\n"
          f"target height: {height} cells (prep --height to change); Gemini draws the pixel art from this image in the turn stage")


def cmd_prep(a):
    meta_f = WORK / "ref" / f"{a.name}.json"
    held = held_from_args(a)
    prop = prop_of(held)
    grip = grip_from_args(a, held)
    missing = [h for h in held if h not in grip]
    if missing:
        sys.exit("say how each held item is gripped in the character's first frame (the front reference): "
                 + " ".join(f"--grip-{h} {{{','.join(GRIPS)}}}" for h in missing)
                 + "\n  up: raised, pointing up | down: along the side, tip to the ground | down-out: low, tip down and away from the body"
                 + "\n  staff: upright, foot on the ground, top above the head | upright: vertical, held by its middle (a bow) | forward: level, pointing forward")
    GRIP.clear()
    GRIP.update(grip)
    if not a.ref and meta_f.exists():   # case A: the original image only
        meta = json.loads(meta_f.read_text(encoding="utf-8"))
        orig = Path(a.orig or meta["orig"]).resolve()
        H = a.height or meta["height"]
        ref, ref_f = None, None
        rw = min(max(4, round(H * meta["aspect"])), int(1.5 * H))
    else:                               # case B: a 1x pixel art reference in a top frame
        ref_f = Path(a.ref) if a.ref else WORK / "ref" / f"{a.name}.png"
        if not ref_f.exists():
            sys.exit(f"no reference for {a.name}: run  eight.py ref {a.name} <image>  first")
        ref = crop(np.array(Image.open(ref_f).convert("RGBA")))
        H, rw = ref.shape[0], ref.shape[1]
        orig = Path(a.orig).resolve() if a.orig else None
    if H < 16:
        sys.exit(f"the character is {H} cells tall; at least 16 is needed")
    top_extra = head_extra(ref) if ref is not None else 0
    mf = WORK / "ref" / f"{a.name}_new.json"
    F = a.frame or (json.loads(mf.read_text(encoding="utf-8")).get("frame") if mf.exists() and ref is not None else None)
    cell = [int(F), int(F)] if F else None
    if cell and (rw > F - 2 or H > F - 2):
        print(f"Note: the reference ({rw}x{H}) leaves almost no room in the {F}x{F} cell: walk frames may not fit")
    set_body(rw, H, top_extra)   # mannequins fitted to the character: its height (minus horns/hat rows), its build, feet on its floor
    face = face_info(ref) if ref is not None else None
    L, R, U, D = extents(H, [(d, p, prop) for d in DIRS for p in IDLE + WALK])
    fw = 2 * max(L, R, rw // 2 + 1) + 2
    fh = U + D + FOOT + 2
    top = (max(fw, rw + 4), max(fh, H + FOOT + 3)) if ref is not None else None
    th = 2 * fh + GAP + ((top[1] + GAP) if top else 0)

    def fit(ncols):
        tw = ncols * fw + (ncols - 1) * GAP
        return pxcanvas.first_fit(a.out_px, lambda c: tw <= c - 2 and th <= c - 2)
    cells, px = fit(5)
    groups = [DIRS]
    # 5 directions only fit a canvas with small result cells (e.g. 4 px: Gemini drew those off the grid again and again):
    # split the turn in two canvases (S SE E / NE N) with result cells of 8 px or more
    if cells is None or pxcanvas.cell_px(cells, a.out_px) < pxcanvas.GOOD:
        c3, p3 = fit(3)
        if c3 is not None and (cells is None or pxcanvas.cell_px(c3, a.out_px) > pxcanvas.cell_px(cells, a.out_px)):
            cells, px, groups = c3, p3, [DIRS[:3], DIRS[3:]]
    if cells is None:
        sys.exit(f"frames of {fw}x{fh} cells do not fit a canvas usable with {a.out_px} px results "
                 f"(result cells of {pxcanvas.MIN} px or more): use a smaller reference (ref --height 32)")
    PROMPTS.mkdir(parents=True, exist_ok=True)
    stages = []
    for gi, dirs in enumerate(groups):
        sid = "turn" if gi == 0 else f"turn{'ABCDE'[gi]}"
        rects = grid_rects(cells, len(dirs), 2, fw, fh, top_row=top)
        items = ([("png", ref)] if ref is not None else []) + [("man", (d, p, prop)) for p in IDLE for d in dirs]
        cname = f"{a.name}_{sid}"
        make_canvas(cname, cells, px, rects, items, H)
        (PROMPTS / f"_{cname}.txt").write_text(turn_prompt(cells, px, dirs, H, a.subject, bool(orig), held, top=ref is not None, face=face),
                                               encoding="utf-8")
        stages.append({"id": sid, "canvas": cname, "tdirs": dirs, "orig": str(orig) if orig else None, "done": False})
    job = {"name": a.name, "subject": a.subject or "", "ref": str(ref_f) if ref_f else "", "orig": str(orig) if orig else None,
           "top": ref is not None, "H": H, "body": [rw, H, top_extra], "cell": cell, "face": face, "frame": [fw, fh], "held": held, "grip": grip, "turn_rows": 2, "out_px": a.out_px,
           "stages": stages}
    save_job(job)
    if face:
        print(f"face: skin {face['skin']}, eyes/dark face colors {', '.join(face['dark']) or 'none'}")
    print(("reference: original image only (no pixel art top frame); " if ref is None else f"reference {rw}x{H} cells; ")
          + f"mannequins fitted to {rw}x{H} cells; frames {fw}x{fh} cells; canvas {cells} cells ({px} px each uploaded, "
          f"{pxcanvas.cell_px(cells, a.out_px):g} px each in a {a.out_px} px result)")
    if held:
        print("held: " + ", ".join(f"{h} hand = {it} ({PROP_NAME[h]} rod, grip {grip[h]})" for h, it in held.items()))
    w = pxcanvas.warn(cells, a.out_px)
    if w:
        print("Note: " + w)
    if len(stages) > 1:
        print(f"turn split in {len(stages)} canvases ({' / '.join(' '.join(s['tdirs']) for s in stages)}); they can be drawn in parallel tabs:")
    for s in stages:
        print_stage(job, s)


def cut_frames(sheet, rects):
    """All frames of the sheet, same-size windows (rect widened by half its size). Blobs go to the rect they overlap most;
    a blob spread over two rects is split by the nearest rect."""
    fw = max(r[2] - r[0] for r in rects)
    fh = max(r[3] - r[1] for r in rects)
    # same window size for every frame: anim.split_frames sizes windows by the first rect, so put the largest first
    big = max(range(len(rects)), key=lambda i: (rects[i][2] - rects[i][0]) * (rects[i][3] - rects[i][1]))
    order = [big] + [i for i in range(len(rects)) if i != big]
    frames, notes = anim.split_frames(sheet, [rects[i] for i in order], [], first=0)
    out = [None] * len(rects)
    for k, i in enumerate(order):
        out[i] = frames[k]
    notes = [n for n in notes]
    return out, notes


HELD_OUT_MIN = 0.45   # share of the rod outside the mannequin's body that the drawn character must cover
HELD_COL_MIN = 0.6  # share of the whole rod (over the body too) that must have the item's own colors nearby
HELD_TOL = (3, 2)    # cells (for a 64-cell character) around the moved rod that count as drawn over: outside check, item colors
HELD_SHIFT = 6        # cells (for a 64-cell character) the rod may be moved as a whole to meet the drawn item
HELD_TRIES = 3       # a frame rejected this many times is accepted with a note to check it by eye
# Tested on the Dec 2026 sheets (64-cell knight, mage, cleric, archer): frames with the item where the rod points scored
# 0.65-1.0 on item colors, raised swords and canes held across the body 0.0-0.45.


def stage_items(job, st):
    """Per canvas frame of the stage: None (a picture of the character) or (direction, pose) of its mannequin."""
    sid = st["id"]
    if sid.startswith("turnR") or sid.startswith("fix"):
        return [it for d, ps in st["rows"] for it in [None] + [(d, p) for p in ps]]
    if sid.startswith("turn"):
        return ([None] if job.get("top", True) else []) + [(d, p) for p in IDLE for d in st.get("tdirs", DIRS)]
    return [it for d in st["dirs"] for it in [None] + [(d, p) for p in WALK]]


def _dilate(m, r):
    out = m.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            out |= np.roll(np.roll(m, dy, 0), dx, 1)
    return out


def _rod_masks(job, st, spec, shape):
    """Per mannequin frame: (d, pose, {hand: rod mask}, body mask grown by one cell, frame mask), in sheet cells."""
    H = job["H"]
    held = held_of(job)
    prop = prop_of(held)
    for rect, it in zip(spec["frames"], stage_items(job, st)):
        if it is None:
            continue
        d, p = it
        x0, y0, x1, y1 = rect
        spr, (ax, ay) = mannequin8(H, d, p, prop)
        body, (bx, by) = mannequin8(H, d, p, None)
        mb = np.zeros(shape, bool)
        X, Y = (x0 + x1) // 2 - bx, y1 - FOOT - by
        mb[Y:Y + body.shape[0], X:X + body.shape[1]] = body[..., 3] > 0
        X, Y = (x0 + x1) // 2 - ax, y1 - FOOT - ay
        rods = {}
        for hand in held:
            rod = np.zeros(shape, bool)
            rod[Y:Y + spr.shape[0], X:X + spr.shape[1]] = (spr[..., :3] == PROP[hand]).all(-1) & (spr[..., 3] > 0)
            rods[hand] = rod
        fm = np.zeros(shape, bool)
        fm[y0:y1, x0:x1] = True
        yield d, p, rods, _dilate(mb, 1), fm


def held_check(job, st, spec, sheet):
    """Is each held item drawn where its rod is, pointing the grip's way? Returns ({(d, pose): [problems]}, [unchecked]).
    Two measures per frame and hand: (1) the rod part outside the mannequin's body must be covered by the drawing;
    (2) the whole rod, over the body too, must have the item's own colors nearby. The item colors are learned in the turn
    from frames whose rod is clearly covered (colors much more common next to the rod than in the whole character)."""
    held = held_of(job)
    if not held:
        return {}, []
    H = job["H"]
    t_out, t_col = max(1, round(HELD_TOL[0] * H / 64)), max(1, round(HELD_TOL[1] * H / 64))
    shift = max(1, round(HELD_SHIFT * H / 64))
    have = sheet[..., 3] > 0
    near = _dilate(have, t_out)
    hy, hx = have.shape
    frames = list(_rod_masks(job, st, spec, have.shape))
    need_out = max(4, H // 10)

    def best(rod, mb, score):
        """The rod moved as a whole (never bent or turned) by up to `shift` cells: the drawn item may lie a little off its
        rod (the character's hand is not exactly the mannequin's), but an item pointing another way never fits it.
        Returns (dy, dx, outside cells, outside coverage)."""
        ys, xs = np.nonzero(rod)
        top = None
        for dy in range(-shift, shift + 1):
            for dx in range(-shift, shift + 1):
                y, x = np.clip(ys + dy, 0, hy - 1), np.clip(xs + dx, 0, hx - 1)
                o = ~mb[y, x]
                s = score(y, x, o)
                if top is None or s > top[0]:
                    top = (s, dy, dx, int(o.sum()), float(near[y[o], x[o]].mean()) if o.any() else 0.0)
        return top[1:]

    cols = job.setdefault("item_colors", {})
    if st["id"].startswith("turn"):   # learn the item colors where the rod is clearly drawn over
        key = (sheet[..., 0].astype(np.int64) << 16) | (sheet[..., 1].astype(np.int64) << 8) | sheet[..., 2]
        for hand in held:
            if cols.get(hand):
                continue
            item, allc = {}, {}
            for d, p, rods, mb, fm in frames:
                dy, dx, n_out, c_out = best(rods[hand], mb, lambda y, x, o: near[y[o], x[o]].mean() if o.sum() >= need_out else 0)
                if n_out < 8 or c_out < 0.85:
                    continue
                out = np.roll(np.roll(rods[hand], dy, 0), dx, 1) & ~mb
                for k, n in zip(*np.unique(key[_dilate(out, 2) & have & ~mb], return_counts=True)):
                    item[k] = item.get(k, 0) + n
                for k, n in zip(*np.unique(key[fm & have], return_counts=True)):
                    allc[k] = allc.get(k, 0) + n
            ni, na = sum(item.values()), sum(allc.values())
            if ni >= 20:
                cols[hand] = ["#%06X" % k for k, v in item.items() if v / ni >= 0.03 and v / ni >= 2.5 * allc.get(k, 1) / na]
    is_item = {}
    if any(cols.get(h) for h in held):
        uc, inv = np.unique(sheet[..., :3].reshape(-1, 3), axis=0, return_inverse=True)
        ul = _lab(uc)
        for hand in held:
            if cols.get(hand):
                dmin = anim.delta_e(ul[:, None], _lab(np.array([_rgb(c) for c in cols[hand]], np.uint8))[None]).min(1)
                is_item[hand] = _dilate(have & (dmin[inv.reshape(have.shape)] < 8), t_col)
    bad, unchecked = {}, []
    for d, p, rods, mb, fm in frames:
        for hand, rod in rods.items():
            if not rod.any():
                continue
            why = []
            if hand in is_item:   # fit the rod to the item's colors, then check both measures there
                it = is_item[hand]
                dy, dx, n_out, c_out = best(rod, mb, lambda y, x, o: it[y, x].mean())
                ys, xs = np.nonzero(rod)
                c = float(it[np.clip(ys + dy, 0, hy - 1), np.clip(xs + dx, 0, hx - 1)].mean())
                if c < HELD_COL_MIN:
                    why.append(f"item colors along the rod {c:.0%} (need {HELD_COL_MIN:.0%})")
            else:
                dy, dx, n_out, c_out = best(rod, mb, lambda y, x, o: near[y[o], x[o]].mean() if o.sum() >= need_out else 0)
            if n_out >= need_out:
                if c_out < HELD_OUT_MIN:
                    why.append(f"rod outside the body {c_out:.0%} covered (need {HELD_OUT_MIN:.0%})")
            elif hand not in is_item:
                unchecked.append(f"{d}:{p}")
            if why:
                bad.setdefault((d, p), []).append(f"{hand}-hand {held[hand]} not held the way its rod points: " + ", ".join(why))
    return bad, unchecked


def make_fix_stages(job, want, kind="fix", replace=False):
    """Canvases to redraw single frames: per direction the character + one mannequin per frame. want = {dir: [poses]}.
    kind 'turnR': idle frames of directions rejected in the turn (the row's character is then the main reference)."""
    H = job["H"]
    base = OUT / job["name"]
    ref = crop(np.array(Image.open(job["ref"]).convert("RGBA"))) if job.get("ref") else None
    rows = [(d, want[d]) for d in DIRS if d in want]
    if ref is not None:
        pal = load_palette(job, ref, []) if (base / "palette.png").exists() else None
        rref = to_palette(ref, pal) if pal is not None else ref
    else:   # original-only job before the turn is done: the front idle1 Gemini drew
        rref = crop(np.array(Image.open(base / "turn" / "idle_S_0.png").convert("RGBA")))
    rimg = {d: (rref if "idle1" in ps or not (base / "turn" / f"ref_{d}.png").exists()
                else np.array(Image.open(base / "turn" / f"ref_{d}.png").convert("RGBA"))) for d, ps in rows}
    held = held_of(job)
    orig = job.get("orig")
    prop = prop_of(held)
    L, R, U, D = extents(H, [(d, p, prop) for d, ps in rows for p in ps])
    fw = 2 * max(L, R, max(v.shape[1] for v in rimg.values()) // 2 + 1) + 2
    fh = max(U + D, max(v.shape[0] for v in rimg.values())) + FOOT + 2
    cols = 1 + max(len(ps) for _, ps in rows)
    tw = cols * fw + (cols - 1) * GAP
    out_px = job.get("out_px", 1024)
    cells, px, per = plan_rows(out_px, tw, fh, len(rows))
    if cells is None:
        sys.exit("too many frames in one direction for one canvas: redo them in two calls")
    if pxcanvas.cell_px(cells, out_px) < pxcanvas.GOOD:   # small result cells drift: fewer rows per canvas
        for n in range(len(rows) - 1, 0, -1):
            c2, p2 = pxcanvas.first_fit(out_px, lambda c: tw <= c - 2 and n * fh + (n - 1) * GAP <= c - 2)
            if c2 is not None and pxcanvas.cell_px(c2, out_px) >= pxcanvas.GOOD:
                cells, px, per = c2, p2, n
                break
    w = pxcanvas.warn(cells, out_px)
    if w:
        print("Note: " + w)
    if replace:   # a redo asked by hand replaces pending ones; automatic redos (rejected frames) add to them
        job["stages"] = [s for s in job["stages"] if not (s["id"].startswith(kind) and not s["done"])]
    n = sum(1 for s in job["stages"] if s["id"].startswith(kind))
    made = []
    for gi in range(0, len(rows), per):
        grp = rows[gi:gi + per]
        n += 1
        sid = f"{kind}{n}"
        cname = f"{job['name']}_{sid}"
        allr = grid_rects(cells, cols, len(grp), fw, fh)
        rects, items, index = [], [], []
        for r, (d, ps) in enumerate(grp):
            idx = []
            for c, it in enumerate([("png", rimg[d])] + [("man", (d, p, prop)) for p in ps]):
                idx.append(len(rects))
                rects.append(allr[r * cols + c])
                items.append(it)
            index.append(idx)
        make_canvas(cname, cells, px, rects, items, H)
        (PROMPTS / f"_{cname}.txt").write_text(fix_prompt(cells, px, grp, H, job["subject"], held, bool(orig), job.get("face")), encoding="utf-8")
        st = {"id": sid, "canvas": cname, "rows": grp, "index": index, "orig": orig, "done": False}
        if kind == "turnR":
            st["tdirs"] = [d for d, _ in grp]
        job["stages"].append(st)
        made.append(st)
    return made


def reject_held(job, st, frames_bad):
    """Count tries per frame; returns (frames to redraw {dir: [poses]}, notes for frames accepted after HELD_TRIES tries)."""
    tries = job.setdefault("held_tries", {})
    redo, notes = {}, []
    for (d, p), why in frames_bad.items():
        k = f"{d}:{p}"
        tries[k] = tries.get(k, 0) + 1
        if tries[k] >= HELD_TRIES:
            notes.append(f"{k} rejected {tries[k]} times ({'; '.join(why)}): accepted, CHECK IT BY EYE")
        else:
            redo.setdefault(d, []).append(p)
            print(f"REJECTED {k}: " + "; ".join(why))
    return redo, notes


def head_x(fr):
    """x centre of the top 30% of the drawing (the head): a steady horizontal anchor."""
    b = bbox(fr)
    if not b:
        return None
    y1 = b[1] + max(2, int((b[3] - b[1]) * 0.3))
    ys, xs = np.where(fr[b[1]:y1, :, 3] > 0)
    return float(xs.mean()) if len(xs) else (b[0] + b[2]) / 2


def read_stage_image(job, st, image):
    cname = st["canvas"]
    spec_f = TPL / f"{cname}.json"
    img = Path(image) if image else WORK / "gen" / "gemini" / f"{cname}.png"
    if image and os.path.getmtime(image) < os.path.getmtime(TPL / f"{cname}.png"):
        sys.exit(f"{image} is older than the {cname} canvas: it is not this stage's result (the download may not have landed yet)")
    if image:
        Image.open(image).convert("RGB").save(WORK / "gen" / "gemini" / f"{cname}.png") if Path(image).resolve() != (WORK / "gen" / "gemini" / f"{cname}.png").resolve() else None
    else:
        print(anim.run([PY, str(PB / "tools" / "gemini_import.py"), cname, "--magenta"]))
    d = OUT / job["name"] / st["id"]
    print(anim.run([PY, str(PB / "tools" / "gcanvas.py"), "read", str(img), "--spec", str(spec_f), "--out", str(d), "--keep-dots", "--colors", "32"]))
    info = json.loads((d / "info.json").read_text(encoding="utf-8"))
    # an image that is not at the canvas resolution is never used (never shrunk or re-read on another grid): resend until it is
    resend = f"Resend the same canvas in a new chat:  python tools/eight.py show {job['name']} {st['id']}"
    if info.get("split", 1) != 1:
        sys.exit("REJECTED: Gemini split the cells in half (drawn at another resolution than the canvas). " + resend)
    ap, pp = info.get("auto_pitch"), info.get("pitch")
    if not info.get("grid_ok") or min(info.get("on_grid") or [0]) < ON_GRID_MIN:
        scale = (f" (cells of {ap[0]:g} px instead of {pp[0]:g} px)" if ap and pp and abs(ap[0] / pp[0] - 1) > 0.02
                 else f" (pixels not aligned to the canvas cells: on-grid edges {info.get('on_grid')}, need {ON_GRID_MIN})")
        sys.exit(f"REJECTED: off grid, not drawn at the canvas resolution{scale}. " + resend)
    sheet = np.array(Image.open(d / "sheet.png").convert("RGBA"))
    spec = json.loads(spec_f.read_text(encoding="utf-8"))
    frames, notes = cut_frames(sheet, spec["frames"])
    for i, fr in enumerate(frames):
        Image.fromarray(fr).save(d / f"f{i:02d}.png")
    return frames, info, notes, spec


def cmd_read(a):
    job = load_job(a.name)
    st = next((s for s in job["stages"] if s["id"] == a.stage), None)
    if st is None:
        sys.exit(f"no stage {a.stage}; stages: {', '.join(s['id'] for s in job['stages'])}")
    frames, info, notes, spec = read_stage_image(job, st, a.image)
    H = job["H"]
    top = job.get("top", True)
    ref = crop(np.array(Image.open(job["ref"]).convert("RGBA"))) if job.get("ref") else None
    held = held_of(job)
    orig = job.get("orig")
    bad = []
    got_px = info["image"][0]
    w = pxcanvas.check_result(got_px, job.get("out_px"), spec["cells"][0])
    if w:
        notes.append(w)
    sheet = np.array(Image.open(OUT / job["name"] / st["id"] / "sheet.png").convert("RGBA"))
    held_bad, unchecked = held_check(job, st, spec, sheet)
    if unchecked:
        notes.append("held item not checkable (rod hidden by the body): " + " ".join(unchecked))
    if st["id"].startswith("turn"):
        tdirs = st.get("tdirs", DIRS)
        nd = len(tdirs)
        redraw = st["id"].startswith("turnR")
        part = {d: [None, None] for d in tdirs}
        if redraw:   # per row: the character, then idle1 and idle2 of that direction
            for r, (d, ps) in enumerate(st["rows"]):
                for k, p in enumerate(ps):
                    part[d][IDLE.index(p)] = frames[st["index"][r][k + 1]]
        else:
            got = frames[1:] if top else frames  # top: frame 0 = the reference; then row idle1, row idle2 (one frame per direction)
            for k, fr in enumerate(got[:2 * nd]):
                row, col = divmod(k, nd)
                part[tdirs[col]][row] = fr
        for d in tdirs:
            for r, fr in enumerate(part[d]):
                b = bbox(fr) if fr is not None else None
                if b is None:
                    bad.append(f"{d} idle{r + 1} empty")
                elif not 0.5 * H <= b[3] - b[1] <= 1.5 * H:   # Gemini drew another layout than the canvas: frames merged or cut
                    bad.append(f"{d} idle{r + 1} is {b[3] - b[1]} cells tall (reference {H}): not drawn in its frame")
                elif not 0.75 * H <= b[3] - b[1] <= 1.3 * H:
                    notes.append(f"{d} idle{r + 1} is {b[3] - b[1]} cells tall (reference {H})")
        iou = None
        if top and not redraw:
            iou, same = anim.ref_match(np.array(Image.open(OUT / job["name"] / st["id"] / "sheet.png").convert("RGBA")), spec, ref)
            print(f"reference redrawn in the top frame: silhouette {iou:.0%}, same colors {same:.0%}")
        st.update(done=not bad, notes=notes, bad=bad, iou=round(iou, 3) if iou is not None else None)
        if bad:
            save_job(job)
            sys.exit(f"{st['id']} failed: " + "; ".join(bad) + f". Resend the same canvas:  python tools/eight.py show {a.name} {st['id']}")
        tdir = OUT / job["name"] / "turn"
        tdir.mkdir(parents=True, exist_ok=True)
        for d in tdirs:
            for r, fr in enumerate(part[d]):
                Image.fromarray(fr).save(tdir / f"idle_{d}_{r}.png")
        # direction check: a direction whose held item does not point the way of its rod is drawn again (both idle frames)
        redo, acc = reject_held(job, st, held_bad)
        notes += acc
        if redo:
            made = make_fix_stages(job, {d: list(IDLE) for d in redo}, "turnR")
            print(f"direction(s) {' '.join(redo)} rejected: drawn again in {', '.join(s['id'] for s in made)}")
        else:
            print(f"direction check OK ({' '.join(tdirs)})")
        waiting =[s["id"] for s in job["stages"] if s["id"].startswith("turn") and not s["done"]]
        if waiting:
            save_job(job)
            for n in notes:
                print("Note: " + n)
            print(f"{st['id']} OK ({' '.join(tdirs)}). Still to draw: {', '.join(waiting)}")
            for s in job["stages"]:
                if s["id"] in waiting:
                    print_stage(job, s)
            return
        idle = {d: [np.array(Image.open(tdir / f"idle_{d}_{r}.png").convert("RGBA")) for r in range(2)] for d in DIRS}
        # one palette for the character: the reference colors (original-only jobs: the front idle1 Gemini drew)
        # + clearly new colors Gemini needed for other sides
        base_ref = ref if ref is not None else crop(idle["S"][0])
        pal = master_palette(base_ref, [fr for d in DIRS for fr in idle[d]])
        save_palette(job, pal)
        print(f"palette: {len(pal)} colors (base {len(np.unique(base_ref[base_ref[..., 3] > 0][:, :3], axis=0))})")
        # walk stages: per row the direction's character (idle1, cropped, on the palette) + 4 mannequins
        dref = {d: to_palette(crop(idle[d][0]), pal) for d in DIRS}
        for d in DIRS:
            Image.fromarray(dref[d]).save(OUT / job["name"] / "turn" / f"ref_{d}.png")
        if ref is None:   # original-only job: the front view Gemini drew becomes the pixel art reference for redo/build
            job["ref"] = str(OUT / job["name"] / "turn" / "ref_S.png")
            job["body"] = [int(dref["S"].shape[1]), H, head_extra(dref["S"])]
            job["face"] = face_info(dref["S"])
            set_body(*job["body"])
        if job.get("face") is None:
            job["face"] = face_info(crop(np.array(Image.open(job["ref"]).convert("RGBA"))))
        face = job.get("face")
        if face:   # the directions that show the face: eye colors as in the front reference
            for d in ("S", "SE", "E"):
                dref[d], n = fix_face_colors(dref[d], face)
                if n:
                    notes.append(f"{d}: {n} face pixels drawn in other colors were set back to the reference eye colors")
                    Image.fromarray(dref[d]).save(OUT / job["name"] / "turn" / f"ref_{d}.png")
        tall = [f"{d}:idle{r + 1}" for d in DIRS for r, fr in enumerate(idle[d]) if bbox(fr) and bbox(fr)[3] - bbox(fr)[1] > H + 1]
        if tall:
            notes.append(f"taller than the reference ({H} cells): {' '.join(tall)}; redraw them:  python tools/eight.py redo {job['name']} {' '.join(tall)}")
        prop = prop_of(held)
        L, R, U, D = extents(H, [(d, p, prop) for d in DIRS for p in WALK])
        fw = 2 * max(L, R, max(v.shape[1] for v in dref.values()) // 2 + 1) + 2
        fh = max(U + D, max(v.shape[0] for v in dref.values())) + FOOT + 2
        tw = 5 * fw + 4 * GAP
        job["out_px"] = got_px          # plan the walk canvases for the size Gemini actually returned
        cells, px, per = plan_rows(got_px, tw, fh, 5)
        blocks = False
        # rows of 5 frames only fit a canvas with small result cells (4 px: drawn off the grid again and again):
        # use blocks instead (per direction the character on top, the 4 walk poses in 2 rows of 2; 2 directions per canvas)
        if cells is None or pxcanvas.cell_px(cells, got_px) < pxcanvas.GOOD:
            bw, bh = 4 * fw + 3 * GAP, 3 * fh + 2 * GAP
            cb, pb = pxcanvas.first_fit(got_px, lambda c: bw <= c - 2 and bh <= c - 2)
            if cb is not None and (cells is None or pxcanvas.cell_px(cb, got_px) > pxcanvas.cell_px(cells, got_px)):
                cells, px, blocks = cb, pb, True
        if cells is None:
            sys.exit(f"walk frames of {fw}x{fh} cells do not fit a canvas usable with {got_px} px results")
        w = pxcanvas.warn(cells, got_px)
        if w:
            notes.append(w)
        if blocks:
            groups = [DIRS[0:2], DIRS[2:4], DIRS[4:5]]
        else:
            groups = [DIRS[i:i + per] for i in range(0, 5, per)]
            if len(groups) > 1 and len(groups[-1]) == 1 and per >= 3:     # 3+1+1 → 3+2
                groups = [DIRS[:3], DIRS[3:]]
        job["stages"] = [s for s in job["stages"] if s["id"].startswith("turn")]
        job["fixes"] = {}
        for gi, dirs in enumerate(groups):
            sid = f"walk{'ABCDE'[gi]}"
            cname = f"{job['name']}_{sid}"
            rects = block_rects(cells, len(dirs), fw, fh) if blocks else grid_rects(cells, 5, len(dirs), fw, fh)
            items = []
            for d in dirs:
                items += [("png", dref[d])] + [("man", (d, p, prop)) for p in WALK]
            make_canvas(cname, cells, px, rects, items, H)
            make_prompt = walk_blocks_prompt if blocks else walk_prompt
            (PROMPTS / f"_{cname}.txt").write_text(make_prompt(cells, px, dirs, H, job["subject"], held, bool(orig), face), encoding="utf-8")
            job["stages"].append({"id": sid, "canvas": cname, "dirs": dirs, "orig": orig, "done": False, "blocks": blocks})
        save_job(job)
        for n in notes:
            print("Note: " + n)
        print(f"\nturn OK. {len(groups)} walk canvas(es), {cells} cells ({px} px each uploaded, "
              f"{pxcanvas.cell_px(cells, got_px):g} px in a {got_px} px result); they can be drawn in parallel tabs:")
        for s in job["stages"]:
            if s["id"].startswith("walk"):
                print_stage(job, s)
        return
    if st["id"].startswith("fix"):   # redrawn frames replace the old ones
        fixed = []
        redo, acc = reject_held(job, st, held_bad)
        notes += acc
        for r, (d, poses) in enumerate(st["rows"]):
            for k, p in enumerate(poses):
                fr = frames[st["index"][r][k + 1]]
                if bbox(fr) is None:
                    bad.append(f"{d} {p} empty")
                    continue
                if p in redo.get(d, []):
                    continue
                f = OUT / job["name"] / st["id"] / f"{d}_{p}.png"
                Image.fromarray(fr).save(f)
                job.setdefault("fixes", {})[f"{d}:{p}"] = str(f)
                fixed.append(f"{d}:{p}")
        st.update(done=not bad, notes=notes, bad=bad)
        made = make_fix_stages(job, redo, "fix") if redo and not bad else []
        save_job(job)
        for n in notes:
            print("Note: " + n)
        print(f"replaced: {', '.join(fixed) or 'none'}")
        if bad:
            sys.exit(f"{st['id']} failed: " + "; ".join(bad) + f". Resend:  python tools/eight.py show {a.name} {st['id']}")
        if made:
            print("frame check: rejected frames are drawn again; draw these:")
            for s in made:
                print_stage(job, s)
            return
        if all(s["done"] for s in job["stages"]):
            build(job, a.ms_idle, a.ms_walk)
        return
    # walk stage
    dirs = st["dirs"]
    tall = []
    for r, d in enumerate(dirs):
        for k in range(1, 5):
            fr = frames[r * 5 + k]
            b = bbox(fr)
            if b is None:
                bad.append(f"{d} walk{k} empty")
            elif not 0.5 * H <= b[3] - b[1] <= 1.5 * H:   # Gemini drew another layout than the canvas
                bad.append(f"{d} walk{k} is {b[3] - b[1]} cells tall (reference {H}): not drawn in its frame")
            elif b[3] - b[1] > H + 1:
                tall.append(f"{d}:walk{k}")
            elif b[3] - b[1] < 0.75 * H:
                notes.append(f"{d} walk{k} is {b[3] - b[1]} cells tall (reference {H})")
    if tall:
        notes.append(f"taller than the reference ({H} cells): {' '.join(tall)}; after the build, redraw them:  "
                     f"python tools/eight.py redo {job['name']} {' '.join(tall)}")
    # frame check: a walk frame whose held item does not point the way of its rod is drawn again
    redo, acc = reject_held(job, st, {k: v for k, v in held_bad.items() if k[1] in WALK})
    notes += acc
    st.update(done=not bad, notes=notes, bad=bad)
    made = make_fix_stages(job, redo, "fix") if redo and not bad else []
    save_job(job)
    for n in notes:
        print("Note: " + n)
    if bad:
        sys.exit(f"{st['id']} failed: " + "; ".join(bad) + f". Resend the same canvas:  python tools/eight.py show {a.name} {st['id']}")
    print(f"frame check: {'rejected frames drawn again in ' + ', '.join(s['id'] for s in made) if made else 'OK'}")
    for s in made:
        print_stage(job, s)
    left = [s["id"] for s in job["stages"] if not s["done"]]
    if left:
        print(f"\n{st['id']} OK. Still to draw: {', '.join(left)}")
    else:
        print(f"\n{st['id']} OK. All stages done: building")
        build(job, a.ms_idle, a.ms_walk)


def cmd_redo(a):
    """Canvas to redraw single frames (e.g. a walk frame that lost the held item): per direction, the character + one mannequin per frame."""
    job = load_job(a.name)
    if not all(s["done"] for s in job["stages"] if s["id"].startswith("turn")):
        sys.exit("the turn stage is not done yet")
    H = job["H"]
    base = OUT / job["name"]
    want = {}
    for spec in a.frames:
        try:
            d, p = spec.split(":")
        except ValueError:
            sys.exit(f"frame '{spec}': use DIR:pose, e.g. N:walk2 or SW:idle1")
        d, p = d.upper(), p.lower()
        if p not in IDLE + WALK or (d not in DIRS and d not in MIRROR):
            sys.exit(f"frame '{spec}': directions {', '.join(ORDER8)}; poses {', '.join(IDLE + WALK)}")
        d = MIRROR.get(d, d)          # mirrored rows come from SE / E / NE
        if p not in want.setdefault(d, []):
            want[d].append(p)
    for st in make_fix_stages(job, want, "fix", replace=True):
        save_job(job)
        print_stage(job, st)
    print(f"\nAfter Gemini:  python tools/eight.py read {a.name} fix<N> --image <PNG>   (replaces those frames and rebuilds)")


def cmd_show(a):
    job = load_job(a.name)
    for s in job["stages"]:
        if (a.stage and s["id"] == a.stage) or (not a.stage and not s["done"]):
            print_stage(job, s)


# ---------- build ----------

def label_font(size):
    for f in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def build(job, ms_idle=400, ms_walk=140):
    name = job["name"]
    base = OUT / name
    ref = crop(np.array(Image.open(job["ref"]).convert("RGBA")))
    raw = {}   # (dir, anim index 0..5) → frame
    rows = job.get("turn_rows", 2)
    off = 1 if job.get("top", True) else 0   # turn frame 0 is the pixel art reference only when there is a top frame
    for i, d in enumerate(DIRS):   # idle1, idle2 per direction, both drawn by Gemini (one-row jobs: idle2 made from idle1)
        for r in range(rows):
            f = base / "turn" / f"idle_{d}_{r}.png"
            if not f.exists():   # jobs read before the turn could be split
                f = base / "turn" / f"f{off + r * 5 + i:02d}.png"
            raw[(d, r)] = np.array(Image.open(f).convert("RGBA"))
    for st in job["stages"]:
        if "dirs" not in st:
            continue
        for r, d in enumerate(st["dirs"]):
            for k in range(1, 5):
                raw[(d, 1 + k)] = np.array(Image.open(base / st["id"] / f"f{r * 5 + k:02d}.png").convert("RGBA"))
    names0 = IDLE + WALK
    for key, f in job.get("fixes", {}).items():   # redrawn frames
        d, p = key.split(":")
        raw[(d, names0.index(p))] = np.array(Image.open(f).convert("RGBA"))
    # same window size for all frames
    Hm = max(f.shape[0] for f in raw.values())
    Wm = max(f.shape[1] for f in raw.values())
    pad = lambda f: np.pad(f, ((Hm - f.shape[0], 0), ((Wm - f.shape[1]) // 2, Wm - f.shape[1] - (Wm - f.shape[1]) // 2), (0, 0)))
    raw = {k: pad(v) for k, v in raw.items()}
    # align: lowest pixel on one ground row, head centre on the window centre
    ground = max(bbox(f)[3] for f in raw.values() if bbox(f))
    al = {}
    for k, f in raw.items():
        b = bbox(f)
        if not b:
            al[k] = f
            continue
        f = anim.shift_y(f, ground - b[3])
        dx = int(round(Wm / 2 - head_x(f)))
        g = np.zeros_like(f)
        if dx >= 0:
            g[:, dx:] = f[:, :Wm - dx]
        else:
            g[:, :dx] = f[:, -dx:]
        al[k] = g
    keys = list(al)
    cell = job.get("cell")
    if cell:   # fixed cell (e.g. 32x32): every frame's lowest pixel on the cell's floor row, the head centred
        CW, CH = cell
        floor = CH - 1 - FOOT
        over = []
        for k in keys:
            f = al[k]
            out = np.zeros((CH, CW, 4), np.uint8)
            ys, xs = np.nonzero(f[..., 3] > 0)
            ty, tx = ys + floor - (ground - 1), xs + CW // 2 - Wm // 2
            ok = (ty >= 0) & (ty < CH) & (tx >= 0) & (tx < CW)
            out[ty[ok], tx[ok]] = f[ys[ok], xs[ok]]
            if (~ok).any():
                over.append(f"{k[0]}:{(IDLE + WALK)[k[1]]} ({int((~ok).sum())} px cut)")
            al[k] = out
        if over:
            print(f"Note: frames larger than the {CW}x{CH} cell: {', '.join(over)} → redo them")
    else:
        trimmed = anim.trim_common([al[k] for k in keys])
        al = dict(zip(keys, trimmed))
    # one palette for every frame of the character
    pal = load_palette(job, ref, [raw[(d, 0)] for d in DIRS])
    before = len({tuple(c) for k in keys for c in al[k][al[k][..., 3] > 0][:, :3]})
    for k in keys:
        al[k] = to_palette(al[k], pal)
    if rows == 1:
        for d in DIRS:
            al[(d, 1)] = bob(al[(d, 0)])
    # the face: eye colors as in the reference, then each direction's idle1 face copied onto its other frames
    face = job.get("face") or face_info(ref)
    if face:
        locked, skipped, recol = 0, [], []
        for d in ("S", "SE", "E"):
            al[(d, 0)], n = fix_face_colors(al[(d, 0)], face)
            if n:
                recol.append(f"{d}:idle1 ({n} px)")
            for i in range(1, 6):
                al[(d, i)], ok = lock_face(al[(d, 0)], al[(d, i)], face)
                al[(d, i)], n = fix_face_colors(al[(d, i)], face)   # also the eyes on the edge of the face
                if ok:
                    locked += 1
                else:
                    skipped.append(f"{d}:{(IDLE + WALK)[i]}")
        print(f"face: skin {face['skin']}, eyes {', '.join(face['dark']) or '-'}; idle1 face copied onto {locked} frames"
              + (f"; eye colors set back in {', '.join(recol)}" if recol else "")
              + (f"; not copied (head turned or face not found, colors fixed only): {', '.join(skipped)}" if skipped else ""))
    else:
        print("face: no skin color found in the reference head; face not locked")
    snapped = before
    for m, src in MIRROR.items():
        for i in range(6):
            al[(m, i)] = al[(src, i)][:, ::-1].copy()
    fh, fw = al[keys[0]].shape[:2]
    big = [f"{k[0]}:{(IDLE + WALK)[k[1]]}" for k in keys if k[0] in DIRS and bbox(raw[k]) and bbox(raw[k])[3] - bbox(raw[k])[1] > job["H"] + 1]
    print(f"frame {fw}x{fh} cells (reference {ref.shape[1]}x{ref.shape[0]})"
          + (f"; taller than the reference: {' '.join(big)} → python tools/eight.py redo {name} {' '.join(big)}" if big else ""))
    names = IDLE + WALK
    fdir = base / "frames"
    fdir.mkdir(parents=True, exist_ok=True)
    sheet = np.zeros((8 * fh, 6 * fw, 4), np.uint8)
    for r, d in enumerate(ORDER8):
        for c in range(6):
            sheet[r * fh:(r + 1) * fh, c * fw:(c + 1) * fw] = al[(d, c)]
            Image.fromarray(al[(d, c)]).save(fdir / f"{name}_{d}_{names[c]}.png")
    sheet_f = base / f"{name}_sheet.png"
    Image.fromarray(sheet).save(sheet_f)
    k = max(1, min(8, 1400 // max(sheet.shape[1], 1)))
    preview(sheet, k).save(base / f"{name}_sheet_x{k}.png")
    # labeled check sheet
    sc = max(3, min(8, 96 // fh + 1))
    font = label_font(max(12, sc * 4))
    lw = 60
    chk = Image.new("RGB", (lw + 6 * (fw * sc + 4), 30 + 8 * (fh * sc + 4)), (60, 63, 74))
    dr = ImageDraw.Draw(chk)
    for c, nm in enumerate(names):
        dr.text((lw + c * (fw * sc + 4) + 4, 6), nm, fill=(230, 230, 230), font=font)
    for r, d in enumerate(ORDER8):
        y = 30 + r * (fh * sc + 4)
        dr.text((8, y + fh * sc // 2 - 8), d + (" *" if d in MIRROR else ""), fill=(230, 230, 230), font=font)
        for c in range(6):
            chk.paste(preview(al[(d, c)], sc), (lw + c * (fw * sc + 4), y))
    chk.save(base / f"{name}_check.png")
    # GIF: idle (front) then the walk in each of the 8 directions, labeled
    gs = max(3, min(8, 240 // max(fw, fh)))
    seq = []
    for _ in range(3):
        seq += [(("S", 0), "idle S", ms_idle), (("S", 1), "idle S", ms_idle)]
    for d in ORDER8:
        for _ in range(2):
            seq += [((d, 2 + i), f"walk {d}", ms_walk) for i in range(4)]
    gfont = label_font(max(12, gs * 3))
    ims, durs = [], []
    for key, text, ms in seq:
        p = preview(al[key], gs)
        canvas = Image.new("RGB", (p.width, p.height + gs * 6), (112, 118, 136))
        canvas.paste(p, (0, gs * 6))
        ImageDraw.Draw(canvas).text((4, 2), text, fill=(255, 255, 255), font=gfont)
        ims.append(canvas.convert("P", palette=Image.ADAPTIVE, colors=255))
        durs.append(ms)
    gif_f = base / f"{name}.gif"
    ims[0].save(gif_f, save_all=True, append_images=ims[1:], duration=durs, loop=0, disposal=2)
    meta = {"name": name, "frame_size": [fw, fh], "rows": ORDER8, "cols": names, "mirrored": MIRROR,
            "anims": {"idle": [0, 1], "walk": [2, 3, 4, 5]}, "ms": {"idle": ms_idle, "walk": ms_walk},
            "palette": [list(map(int, c)) for c in pal], "colors_before_palette": snapped,
            "fixes": sorted(job.get("fixes", {})), "stages": {s["id"]: {"notes": s.get("notes", []), "iou": s.get("iou")} for s in job["stages"]}}
    (base / "sheet.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"palette: {len(pal)} colors for every frame ({snapped} colors before)")
    print(f"\nsheet: {sheet_f}  (8 rows {', '.join(ORDER8)} x 6 cols idle1, idle2, walk1-4; frames {fw}x{fh} cells)")
    print(f"check: {base / (name + '_check.png')}\ngif: {gif_f}  (idle front, then walk in 8 directions)\nframes: {fdir}")


def cmd_build(a):
    build(load_job(a.name), a.ms_idle, a.ms_walk)


def cmd_mannequins(a):
    H = a.height
    GRIP.clear()
    tag = (f"_prop{a.prop}" + (f"_{a.grip}" if a.grip != "up" else "")) if a.prop else ""
    if a.job:
        job = load_job(a.job)
        H, a.prop, tag = job["H"], prop_of(held_of(job)), f"_{a.job}"
    elif a.prop:
        GRIP.update({h: a.grip for h in HANDS})
    L, R, U, D = extents(H, [(d, p, a.prop) for d in ORDER8 for p in IDLE + WALK])
    fw, fh = L + R + 2, U + D + 2
    sheet = np.zeros((8 * fh, 6 * fw, 4), np.uint8)
    for r, d in enumerate(ORDER8):
        for c, p in enumerate(IDLE + WALK):
            im, (ax, ay) = mannequin8(H, d, p, a.prop)
            x0, y0 = c * fw + fw // 2 - ax, r * fh + U + 1 - ay
            m = im[..., 3] > 0
            sheet[y0:y0 + im.shape[0], x0:x0 + im.shape[1]][m] = im[m]
    SAMPLES.mkdir(parents=True, exist_ok=True)
    f = SAMPLES / f"mannequin_8dir_h{H}{tag}.png"
    Image.fromarray(sheet).save(f)
    sc = max(2, 480 // (8 * fh) + 1)
    font = label_font(max(12, sc * 4))
    lw = 50
    names = IDLE + WALK
    chk = Image.new("RGB", (lw + 6 * (fw * sc + 4), 30 + 8 * (fh * sc + 4)), (60, 63, 74))
    dr = ImageDraw.Draw(chk)
    for c, nm in enumerate(names):
        dr.text((lw + c * (fw * sc + 4) + 4, 6), nm, fill=(230, 230, 230), font=font)
    for r, d in enumerate(ORDER8):
        y = 30 + r * (fh * sc + 4)
        dr.text((8, y + fh * sc // 2 - 8), d, fill=(230, 230, 230), font=font)
        for c in range(6):
            chk.paste(preview(sheet[r * fh:(r + 1) * fh, c * fw:(c + 1) * fw], sc), (lw + c * (fw * sc + 4), y))
    chk.save(SAMPLES / f"mannequin_8dir_h{H}{tag}_preview.png")
    print(f"{f}  ({fw}x{fh} cells per frame)\npreview: {SAMPLES / f'mannequin_8dir_h{H}{tag}_preview.png'}")


OUT_PX_HELP = ("size of the images Gemini returns on the account in use: 1024 (default) or 2048 (Google membership account). "
               "Sets the canvas size; read plans the walk canvases from the size actually returned.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("new", help="no reference: pixelbanana axe canvas for a front-view character")
    s.add_argument("name")
    s.add_argument("subject")
    s.add_argument("--height", type=int, default=32, help="N of the pixelbanana canvas (character about 0.9 N tall); with --frame: the character height")
    s.add_argument("--frame", type=int, help="fixed cell size, e.g. 32: a front mannequin --height tall (e.g. 28) in a frame x frame cell "
                   "instead of the axe canvas; the sheet is built on this cell")
    s.add_argument("--width", type=int, help="with --frame: mannequin body width in cells (default: natural build)")
    s.add_argument("--held-right", help="with --frame: item in the character's own right hand")
    s.add_argument("--held-left", help="with --frame: item in the character's own left hand")
    s.add_argument("--out-px", type=pxcanvas.out_px_arg, default=1024, help=OUT_PX_HELP)
    s.set_defaults(fn=cmd_new)
    s = sub.add_parser("ref", help="1x reference from an image, or from the `new` result")
    s.add_argument("name")
    s.add_argument("image", nargs="?")
    s.add_argument("--pb-image", help="with no image: a Gemini download to read for the `new` canvas")
    s.add_argument("--height", type=int, help="target character height in cells (the image itself is not shrunk)")
    s.add_argument("--default-height", type=int, default=32, help="target height for images that are not small 1x pixel art")
    s.add_argument("--max-height", type=int, default=40, help="small 1x pixel art up to this height keeps its own height as the target")
    s.set_defaults(fn=cmd_ref)
    s = sub.add_parser("prep", help="turn canvas + prompt")
    s.add_argument("name")
    s.add_argument("--ref", help="1x reference PNG (default Test/ref/<name>.png)")
    s.add_argument("--subject", default="")
    s.add_argument("--orig", help="original image to attach as the second image (default: the one saved by ref)")
    s.add_argument("--height", type=int, help="character height in cells for an original-only reference (default: from ref)")
    s.add_argument("--held-right", help='item in the character\'s own RIGHT hand, e.g. "a long steel sword" (brown rod)')
    s.add_argument("--held-left", help='item in the character\'s own LEFT hand, e.g. "a round wooden shield" (blue rod)')
    s.add_argument("--held", help="one held item (old form; use with --hand)")
    s.add_argument("--hand", choices=["right", "left"], default="right", help="hand for --held (default right)")
    for h in HANDS:
        s.add_argument(f"--grip-{h}", choices=list(GRIPS),
                       help=f"how the {h}-hand item is held in the first frame (front reference); required with a {h}-hand item: " + ", ".join(GRIPS))
    s.add_argument("--frame", type=int, help="fixed sheet cell (frame x frame cells; default: the one given to new --frame)")
    s.add_argument("--out-px", type=pxcanvas.out_px_arg, default=1024, help=OUT_PX_HELP)
    s.set_defaults(fn=cmd_prep)
    s = sub.add_parser("read", help="read a stage's Gemini image")
    s.add_argument("name")
    s.add_argument("stage")
    s.add_argument("--image")
    s.add_argument("--ms-idle", type=int, default=400)
    s.add_argument("--ms-walk", type=int, default=140)
    s.set_defaults(fn=cmd_read)
    s = sub.add_parser("redo", help="redraw single frames, e.g. N:walk2 SW:walk3 (mirrored rows redo their source SE/E/NE)")
    s.add_argument("name")
    s.add_argument("frames", nargs="+")
    s.set_defaults(fn=cmd_redo)
    s = sub.add_parser("show")
    s.add_argument("name")
    s.add_argument("stage", nargs="?")
    s.set_defaults(fn=cmd_show)
    s = sub.add_parser("build")
    s.add_argument("name")
    s.add_argument("--ms-idle", type=int, default=400)
    s.add_argument("--ms-walk", type=int, default=140)
    s.set_defaults(fn=cmd_build)
    s = sub.add_parser("mannequins")
    s.add_argument("--height", type=int, default=32)
    s.add_argument("--prop", choices=["right", "left", "both"], help="draw the held-item rod(s) in this hand / both hands")
    s.add_argument("--grip", choices=list(GRIPS), default="up", help="rod direction (grip) for the hand(s) in --prop")
    s.add_argument("--job", help="draw the mannequins of this job instead (its fitted body, held items and grips)")
    s.set_defaults(fn=cmd_mannequins)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
