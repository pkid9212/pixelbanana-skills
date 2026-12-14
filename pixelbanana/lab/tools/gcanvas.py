"""Gemini "canvas" method: upload a checkerboard canvas whose cells are visible, have Gemini draw on it, and read the result cell by cell.

Gemini cannot be told a cell size in text, but if you attach a checkerboard canvas with 16 px (128 cells) or 8 px (256 cells) cells
and ask it to redraw the image, it draws on that grid. The wanted size is set by frames (gray checker) or a mannequin on the canvas.

  # make a canvas → Test/templates/gemini/<name>.png + <name>.json
  python tools/gcanvas.py make walk64 --cells 128x128 --px 16 --layout 2x2 --frame 62x62 --gutter 2 \
      --guide walk1,walk2,walk3,walk4 --guide-h 54 --foot 3
  # mannequin poses: stand, front, back, walk1-4, atk1-4, idle1-2, jump1-4, cycle<n>_<k> (walk), run<n>_<k>, fwalk1-4, bwalk1-4; suffix _L = facing left
  python tools/gcanvas.py make hero128 --guide stand --guide-h 116 --foot 4      # one frame = the whole canvas
  python tools/gcanvas.py make icons32 --layout 4x4 --frame 30x30 --gutter 2     # frames only (no mannequin)

  # read the returned image → <out>/sheet.png (1x), frame_NN.png, _x?.png, info.json
  python tools/gcanvas.py read Test/gen/gemini/g12_walk64.png --spec Test/templates/gemini/walk64.json --out Test/out/gemini/canvas/walk64
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

LAB = Path(__file__).resolve().parent.parent
WORK = Path(os.environ.get("PIXELBANANA_WORK") or LAB / "Test")   # run outputs go under lab/Test (pixelbanana-anim points this at its own folder)
sys.path.insert(0, str(LAB))
from pxlab import bg as bgmod  # noqa: E402
from pxlab import cleanup, metrics  # noqa: E402
from pxlab.grid import Grid, detect_grid, edge_profiles, line_share  # noqa: E402
from pxlab.palette import reduce_colors, render_indexed  # noqa: E402
from pxlab.pixelize import sample_cells  # noqa: E402

MAG_L, MAG_D = (255, 64, 255), (200, 0, 200)
GRY_L, GRY_D = (235, 235, 235), (205, 205, 205)
BODY, NEAR, FAR = (150, 150, 160), (188, 188, 198), (112, 112, 124)
GRAY_BG = (112, 118, 136)

# side-view (facing right) mannequin poses: (near leg [thigh, shin], far leg, near arm, far arm) angles in degrees (0 = down, + = forward)
POSES = {
    "stand": ((4, 0), (-6, 0), 6, -6),
    "walk1": ((28, 12), (-24, -34), -26, 26),      # near leg forward (contact)
    "walk2": ((2, 0), (14, -52), -6, 8),            # standing on the near leg, far leg passing
    "walk3": ((-24, -34), (28, 12), 26, -26),      # far leg forward (contact)
    "walk4": ((14, -52), (2, 0), 8, -6),            # standing on the far leg, near leg passing
    "atk1": ((8, 0), (-14, -10), -150, 30),         # slash: sword raised behind the head
    "atk2": ((24, 8), (-24, -20), 110, 40),         # step forward and strike (arm forward and up)
    "atk3": ((30, 14), (-30, -24), 45, -20),        # follow-through (arm forward and down)
    "atk4": ((12, 4), (-12, -8), 12, -10),          # recover
    "idle1": ((4, 0), (-6, 0), 6, -6),              # idle: upright
    "idle2": ((14, -16), (4, -18), 10, -2),         # idle: knees slightly bent (the body bobs down)
    "jump1": ((48, -40), (38, -50), -40, -30),      # crouch before the jump
    "jump2": ((6, 0), (-8, -6), 160, 150),          # take-off, arms up
    "jump3": ((70, -20), (55, -60), 120, 100),      # airborne, legs tucked
    "jump4": ((36, -30), (26, -40), 50, 40),        # landing
}


# Low iaido dash, facing right (the right side faces the camera; the sword hangs on the far, left hip). Lengths are fractions of the standing height.
LOWRUN = {
    "lean": 32.0,                  # upper body tilted forward (degrees)
    "swing": 40.0, "knee": 38.0, "fold": 78.0,   # thigh swing; knee bend kept in every frame; extra fold of the swinging leg
    "mouth": (0.24, -0.04),        # scabbard mouth (koiguchi) relative to the hip, in front of the belly: the left hand holds it
    "hilt_up": 25.0,               # hilt rises forward this many degrees above horizontal
    "grip": 0.17,                  # the right hand holds the hilt this far from the mouth (clearly ahead of the left hand)
    "hilt": 0.25, "scabbard": 0.62, "scabbard_down": 14.0,  # hilt length; scabbard length and droop behind the hip
    "key_front": (58.0, 12.0),     # key pose: near leg reaching far forward, knee bent, foot planted ahead
    "key_back": (-42.0, -82.0),    # key pose: far leg stretched back, the foot pushing off behind
}
SWORD = (66, 66, 78)
BLADE = (70, 120, 190)   # the bare (drawn) blade: blue so it never reads as the scabbard

# Iaido draw with a horizontal cut (nukitsuke), facing right. grip = right-hand target relative to the hip (heights, y down);
# blade = (degrees, 0 = pointing forward, + = up; length in heights). Seen from the side, a blade pointing across the body looks short.
IAI = {
    1: {"stage": "sheathed", "lean": 30.0, "mouth": (0.22, -0.04), "grip": None, "legs": ((60.0, -25.0), (-40.0, -50.0))},
    2: {"stage": "half", "behind": True, "lean": 28.0, "mouth": (0.08, -0.02), "grip": (0.44, -0.14), "legs": ((60.0, -25.0), (-40.0, -50.0))},
    3: {"stage": "drawn", "behind": True, "lean": 24.0, "mouth": (0.10, -0.02), "grip": (0.44, -0.22), "blade": (-8.0, 0.34), "legs": ((68.0, -12.0), (-42.0, -54.0))},
    4: {"stage": "drawn", "lean": 22.0, "mouth": (0.08, -0.02), "grip": (0.52, -0.24), "blade": (2.0, 0.64), "legs": ((70.0, -5.0), (-42.0, -52.0))},
    5: {"stage": "drawn", "lean": 20.0, "mouth": (0.08, -0.02), "grip": (0.42, -0.16), "blade": (176.0, 0.58), "legs": ((70.0, -5.0), (-42.0, -52.0))},
}
DEBUG_MARKS = False   # set True to dot the hand targets of lowrun poses (inspection sheets only, never for Gemini)


def two_bone(sx, sy, tx, ty, l1, l2):
    """Arm angles (degrees, 0 = down, + = forward) that put the hand on (tx, ty), the elbow bent back."""
    dx, dy = tx - sx, ty - sy
    dist = min(math.hypot(dx, dy), (l1 + l2) * 0.999)
    base = math.atan2(dx, dy)
    alpha = math.acos(max(-1.0, min(1.0, (l1 * l1 + dist * dist - l2 * l2) / (2 * l1 * dist))))
    a1 = base - alpha
    ex, ey = sx + math.sin(a1) * l1, sy + math.cos(a1) * l1
    return math.degrees(a1), math.degrees(math.atan2(tx - ex, ty - ey))


def cycle_pose(k: int, n: int, swing: float = 26.0, bend: float = 46.0, arm: float = 22.0):
    """Pose k of a walk cycle split into n frames. 0 = the near leg just planted forward."""
    t = 2 * math.pi * k / n

    def leg(ph):
        th = swing * math.cos(ph)
        b = bend * max(0.0, -math.sin(ph))  # bend the knee while swinging from back to front
        return (th, th - b)

    return (leg(t), leg(t + math.pi), -arm * math.cos(t), arm * math.cos(t))


def pose_of(name: str):
    if name.startswith("cycle"):  # cycle8_3 = frame 3 of an 8-frame walk
        n, k = name[5:].split("_")
        return cycle_pose(int(k), int(n))
    if name.startswith("run"):  # run6_2 = frame 2 of a 6-frame run (wider stride, higher knees, bigger arm swing)
        n, k = name[3:].split("_")
        return cycle_pose(int(k), int(n), swing=42.0, bend=90.0, arm=50.0)
    if name.startswith("lowrunkey"):  # lowrunkey[_sword]: key pose of the low dash, widest stride (front leg planted far ahead)
        return {"near_leg": LOWRUN["key_front"], "far_leg": LOWRUN["key_back"], "sword": name.endswith("_sword")}
    if name.startswith("iai") and name[3:].isdigit():  # iai1..iai5: draw and horizontal cut, see IAI
        f = IAI[int(name[3:])]
        return {"near_leg": f["legs"][0], "far_leg": f["legs"][1], "sword": True, "iai": f}
    if name.startswith("lowrunlegs_"):  # lowrunlegs_<near thigh>_<near shin>_<far thigh>_<far shin>[_sword]: explicit leg angles, m = minus
        parts = name.removesuffix("_sword").split("_")[1:5]
        a = [float(v.replace("m", "-")) for v in parts]
        return {"near_leg": (a[0], a[1]), "far_leg": (a[2], a[3]), "sword": name.endswith("_sword")}
    if name.startswith("lowrun"):  # lowrun6_2[_sword]: low iaido dash, see LOWRUN; _sword also draws the sheathed sword
        spec, sword = name[6:].removesuffix("_sword"), name.endswith("_sword")
        n, k = spec.split("_")
        t = 2 * math.pi * int(k) / int(n)

        def leg(ph):   # knees stay bent through the stance (low hips); the swing leg folds high
            th = LOWRUN["swing"] * math.cos(ph)
            return (th, th - LOWRUN["knee"] - LOWRUN["fold"] * max(0.0, -math.sin(ph)))
        return {"near_leg": leg(t), "far_leg": leg(t + math.pi), "sword": sword}
    if name.startswith("sprint"):  # sprint6_2: a run leaning forward, arms held still at the hip (hands on a sheathed sword)
        n, k = name[6:].split("_")
        near_leg, far_leg, _, _ = cycle_pose(int(k), int(n), swing=44.0, bend=95.0)
        # near (left) arm holds the scabbard at the hip; far (right) arm reaches across to the hilt in front of the hip
        return near_leg, far_leg, (-6, 60), (28, 95), 26.0
    return POSES[name]


def wh(s):
    a, b = s.lower().split("x")
    return int(a), int(b)


FRONT_WALK = {"fwalk1": (-1, 1), "fwalk2": (0, 0), "fwalk3": (1, -1), "fwalk4": (0, 0)}   # (raised leg: -1 left, 1 right, 0 none; reaching arm)


def mannequin(h: int, pose: str = "stand", front: bool = False, _ref: bool = False) -> np.ndarray:
    """Gray mannequin (RGBA, 1 cell = 1 px). front=True draws a front-facing pose.

    Every pose uses the scale at which the standing pose is exactly h cells tall, so crouches are shorter and raised arms reach higher.
    The image keeps the standing ground line at its bottom (lifted feet leave a gap) and is centered on the body, so poses line up in frames."""
    S = 4  # draw large, then shrink (edges land on whole cells)
    W = int(h * 2.0) * S   # wide enough for a drawn blade held at arm's length (the result is cropped to the drawing)
    H = int(h * 1.15) * S
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    u = h * S  # height
    cx, top = W / 2, 0.02 * u
    head_r = 0.15 * u
    neck = top + 2 * head_r
    hip = top + 0.64 * u
    leg = 0.36 * u

    def limb(x, y, angs, length, width, color, foot=False):
        pts = [(x, y)]
        for a in angs:
            r = math.radians(a)
            x, y = x + math.sin(r) * length / len(angs), y + math.cos(r) * length / len(angs)
            pts.append((x, y))
        d.line(pts, fill=color, width=int(width), joint="curve")
        for p in pts:
            d.ellipse([p[0] - width / 2, p[1] - width / 2, p[0] + width / 2, p[1] + width / 2], fill=color)
        if foot:
            d.rounded_rectangle([x - width * 0.5, y - width * 0.35, x + width * 1.2, y + width * 0.45], radius=width * 0.3, fill=color)
        return x, y

    if front:
        tw = 0.34 * u
        lift, reach = FRONT_WALK.get(pose, (0, 0))
        for sx, col in ((-1, BODY), (1, BODY)):
            ll = leg * (0.80 if sx == lift else 1.0)          # the raised leg is shorter
            limb(cx + sx * 0.10 * u, hip, (0,), ll, 0.12 * u, NEAR if sx == lift else col, foot=False)
            d.rounded_rectangle([cx + sx * 0.10 * u - 0.08 * u, hip + ll - 0.03 * u, cx + sx * 0.10 * u + 0.08 * u, hip + ll + 0.04 * u],
                                radius=0.02 * u, fill=NEAR if sx == lift else col)
            al = 0.34 * u * (0.82 if sx == reach else 1.0)    # the reaching arm is shorter
            limb(cx + sx * (tw / 2 + 0.04 * u), neck + 0.06 * u, (sx * 3,), al, 0.085 * u, NEAR if sx == reach else col)
        d.rounded_rectangle([cx - tw / 2, neck, cx + tw / 2, hip + 0.03 * u], radius=0.05 * u, fill=BODY)
    elif isinstance(pose_of(pose), dict):
        p = pose_of(pose)
        iai = p.get("iai")   # sword-draw poses: lean, scabbard mouth, right-hand target and blade per frame
        lean = math.radians(iai["lean"] if iai else LOWRUN["lean"])
        tw = 0.24 * u
        trunk = hip - neck
        sx, sy = cx + math.sin(lean) * trunk, hip - math.cos(lean) * trunk
        hx, hy = cx + math.sin(lean) * (trunk + head_r), hip - math.cos(lean) * (trunk + head_r)
        mouth = iai["mouth"] if iai else LOWRUN["mouth"]
        mx, my = cx + mouth[0] * u, hip + mouth[1] * u          # scabbard mouth: left hand
        hu = math.radians(LOWRUN["hilt_up"])
        gx, gy = mx + math.cos(hu) * LOWRUN["grip"] * u, my - math.sin(hu) * LOWRUN["grip"] * u   # right hand on the hilt
        stage = iai["stage"] if iai else "sheathed"
        if iai and iai.get("grip"):
            gx, gy = cx + iai["grip"][0] * u, hip + iai["grip"][1] * u
        arm = 0.16 * u
        sd, sw = math.radians(LOWRUN["scabbard_down"]), int(0.04 * u)
        limb(cx, hip, p["far_leg"], leg, 0.115 * u, FAR, foot=True)
        if p["sword"]:   # the scabbard runs behind the body: the torso and the near leg cover it
            d.line([(mx, my), (mx - math.cos(sd) * LOWRUN["scabbard"] * u, my + math.sin(sd) * LOWRUN["scabbard"] * u)], fill=SWORD, width=sw)
        behind = bool(iai and iai.get("behind"))
        if behind:   # the blade still on the far (left) side: drawn before the torso so the body covers it
            rx0, ry0 = sx - 0.01 * u, sy + 0.07 * u
            a1, a2 = (math.radians(v) for v in two_bone(rx0, ry0, gx, gy, arm, arm))
            hxb, hyb = rx0 + (math.sin(a1) + math.sin(a2)) * arm, ry0 + (math.cos(a1) + math.cos(a2)) * arm
            if stage == "half":
                d.line([(hxb, hyb), (mx, my)], fill=BLADE, width=max(1, int(sw * 0.7)))
            else:
                ba, bl = math.radians(iai["blade"][0]), iai["blade"][1] * u
                d.line([(hxb, hyb), (hxb + math.cos(ba) * bl, hyb - math.sin(ba) * bl)], fill=BLADE, width=max(1, int(sw * 0.7)))
        d.line([(cx, hip + 0.02 * u), (sx, sy + 0.04 * u)], fill=BODY, width=int(tw))
        for px, py in ((cx, hip + 0.02 * u), (sx, sy + 0.04 * u)):
            d.ellipse([px - tw / 2, py - tw / 2, px + tw / 2, py + tw / 2], fill=BODY)
        limb(cx, hip, p["near_leg"], leg, 0.125 * u, NEAR, foot=True)
        if p["sword"]:   # the mouth sticks out in front of the belly
            d.line([(mx, my), (mx - math.cos(sd) * 0.05 * u, my + math.sin(sd) * 0.05 * u)], fill=SWORD, width=sw)
            if stage == "sheathed":   # the hilt sticks out of the mouth
                d.line([(mx, my), (mx + math.cos(hu) * LOWRUN["hilt"] * u, my - math.sin(hu) * LOWRUN["hilt"] * u)], fill=SWORD, width=int(sw * 0.8))
        # facing right, the character's right side faces the camera: the near (light) arm is the right arm
        lx, ly = sx + 0.01 * u, sy + 0.07 * u
        limb(lx, ly, two_bone(lx, ly, mx, my, arm, arm), 2 * arm, 0.08 * u, FAR)          # left arm, far side: scabbard mouth
        rx, ry = sx - 0.01 * u, sy + 0.07 * u
        if stage == "half" and not behind:   # half drawn: the bare blade runs from the right hand back into the scabbard mouth
            ex, ey = gx, gy
            d.line([(ex, ey), (mx, my)], fill=BLADE, width=max(1, int(sw * 0.7)))
        hx2, hy2 = limb(rx, ry, two_bone(rx, ry, gx, gy, arm, arm), 2 * arm, 0.085 * u, NEAR)   # right arm, near side: hilt
        if stage == "half":   # the hilt sticks out ahead of the hand
            d.line([(hx2, hy2), (hx2 + (hx2 - mx) / max(1e-6, math.hypot(hx2 - mx, hy2 - my)) * 0.09 * u,
                                 hy2 + (hy2 - my) / max(1e-6, math.hypot(hx2 - mx, hy2 - my)) * 0.09 * u)], fill=SWORD, width=int(sw * 0.8))
        if stage == "drawn":   # the bare blade leaves the hand at iai["blade"] = (degrees, 0 = forward, + = up; length in heights)
            ba, bl = math.radians(iai["blade"][0]), iai["blade"][1] * u
            d.line([(hx2, hy2), (hx2 - math.cos(ba) * 0.12 * u, hy2 + math.sin(ba) * 0.12 * u)], fill=SWORD, width=int(sw * 0.8))   # hilt behind the hand
            if not behind:
                d.line([(hx2, hy2), (hx2 + math.cos(ba) * bl, hy2 - math.sin(ba) * bl)], fill=BLADE, width=max(1, int(sw * 0.7)))
        if DEBUG_MARKS:   # inspection only: red = left hand on the scabbard mouth, cyan = right hand on the hilt
            for (px, py), col in (((mx, my), (230, 60, 60)), ((gx, gy), (60, 210, 230))):
                d.ellipse([px - 0.03 * u, py - 0.03 * u, px + 0.03 * u, py + 0.03 * u], fill=col)
        top = hy - head_r
        cx_head = hx
    else:
        near_leg, far_leg, near_arm, far_arm, *rest = pose_of(pose)
        lean = math.radians(rest[0]) if rest else 0.0    # forward lean of the upper body (0 = upright)
        arm_angles = lambda a: a if isinstance(a, tuple) else (a, a + 14)
        tw = 0.24 * u
        trunk = hip - neck
        sx, sy = cx + math.sin(lean) * trunk, hip - math.cos(lean) * trunk           # shoulders
        hx, hy = cx + math.sin(lean) * (trunk + head_r), hip - math.cos(lean) * (trunk + head_r)  # head centre
        limb(cx, hip, far_leg, leg, 0.115 * u, FAR, foot=True)
        limb(sx + 0.01 * u, sy + 0.07 * u, arm_angles(far_arm), 0.32 * u, 0.08 * u, FAR)
        if lean:
            d.line([(cx, hip + 0.02 * u), (sx, sy + 0.04 * u)], fill=BODY, width=int(tw))
            for px, py in ((cx, hip + 0.02 * u), (sx, sy + 0.04 * u)):
                d.ellipse([px - tw / 2, py - tw / 2, px + tw / 2, py + tw / 2], fill=BODY)
        else:
            d.rounded_rectangle([cx - tw / 2, neck, cx + tw / 2, hip + 0.04 * u], radius=0.06 * u, fill=BODY)
        limb(cx, hip, near_leg, leg, 0.125 * u, NEAR, foot=True)
        limb(sx - 0.01 * u, sy + 0.07 * u, arm_angles(near_arm), 0.32 * u, 0.085 * u, NEAR)
        top = hy - head_r
        cx_head = hx
    if front:
        cx_head = cx
    d.ellipse([cx_head - head_r, top, cx_head + head_r, top + 2 * head_r], fill=BODY)
    if not front:
        d.polygon([(cx_head + head_r * 0.9, top + head_r * 0.9), (cx_head + head_r * 1.25, top + head_r * 1.15), (cx_head + head_r * 0.9, top + head_r * 1.35)], fill=BODY)  # nose = facing direction
    a = np.array(im)
    ys, xs = np.where(a[..., 3] > 0)
    if _ref:
        return int(ys.min()), int(ys.max()) + 1
    s0, s1 = mannequin(h, "stand", front, _ref=True)       # standing pose: top of the head and ground line
    k = h / (s1 - s0)
    r = max(cx - xs.min(), xs.max() + 1 - cx)              # crop symmetrically around the body
    grounded = not front and isinstance(pose_of(pose), dict)   # low poses: the lowest foot stands on the ground line
    bottom = int(ys.max()) + 1 if grounded else max(int(ys.max()) + 1, s1)
    if not front and isinstance(pose_of(pose), dict) and pose_of(pose).get("iai"):
        # sword-draw poses reach far forward only: crop the left edge at a fixed distance behind the hips (the same in every frame)
        a = a[ys.min():bottom, max(0, int(min(xs.min(), cx - 0.55 * u))):int(xs.max()) + 1]
    else:
        a = a[ys.min():bottom, max(0, int(cx - r)):int(math.ceil(cx + r))]
    small = Image.fromarray(a).resize((max(1, round(a.shape[1] * k)), max(1, round(a.shape[0] * k))), Image.NEAREST)
    out = np.array(small)
    out[..., 3] = np.where(out[..., 3] > 0, 255, 0)
    return out


def checker(w, h, light, dark):
    yy, xx = np.mgrid[0:h, 0:w]
    return np.where(((xx + yy) % 2 == 0)[..., None], np.array(light, np.uint8), np.array(dark, np.uint8)).astype(np.uint8)


def layout_frames(cells, layout, frame, gutter):
    """Place cols x rows frames in the middle of the canvas. Returns: list of [x0, y0, x1, y1] (cells)."""
    cols, rows = layout
    fw, fh = frame
    tw, th = cols * fw + (cols - 1) * gutter, rows * fh + (rows - 1) * gutter
    if tw > cells[0] or th > cells[1]:
        sys.exit(f"frames {cols}x{rows} x {fw}x{fh} (+gutter {gutter}) are larger than the {cells[0]}x{cells[1]} cell canvas")
    ox, oy = (cells[0] - tw) // 2, (cells[1] - th) // 2
    return [[ox + c * (fw + gutter), oy + r * (fh + gutter), ox + c * (fw + gutter) + fw, oy + r * (fh + gutter) + fh]
            for r in range(rows) for c in range(cols)]


def cmd_make(a):
    cells = wh(a.cells)
    layout = wh(a.layout)
    frame = wh(a.frame) if a.frame else (cells[0] // layout[0] - (a.gutter if layout[0] > 1 else 0), cells[1] // layout[1] - (a.gutter if layout[1] > 1 else 0))
    if a.rects:   # place frames of different sizes directly: "x,y,w,h;x,y,w,h" (cells)
        frames = []
        for r in a.rects.split(";"):
            x, y, w, h = [int(v) for v in r.split(",")]
            frames.append([x, y, x + w, y + h])
        frame = (max(f[2] - f[0] for f in frames), max(f[3] - f[1] for f in frames))
    else:
        frames = layout_frames(cells, layout, frame, a.gutter)
    img = checker(cells[0], cells[1], MAG_L, MAG_D)
    gray = checker(cells[0], cells[1], GRY_L, GRY_D)
    whole = len(frames) == 1 and frame == cells
    if not whole or a.box:
        for x0, y0, x1, y1 in frames:
            img[y0:y1, x0:x1] = gray[y0:y1, x0:x1]
    guides = (a.guide.split(",") if a.guide else [])
    placed = []
    for i, (x0, y0, x1, y1) in enumerate(frames):
        if not guides:
            break
        g = guides[i % len(guides)]
        if g in ("none", "-"):
            placed.append(None)
            continue
        if Path(g).suffix.lower() == ".png":
            spr = np.array(Image.open(g).convert("RGBA"))
            ys, xs = np.where(spr[..., 3] > 0)
            spr = spr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
            if a.silhouette and a.guide_h and spr.shape[0] != a.guide_h:
                k = a.guide_h / spr.shape[0]
                spr = np.array(Image.fromarray(spr).resize((max(1, round(spr.shape[1] * k)), a.guide_h), Image.NEAREST))
            if a.silhouette:
                spr[..., :3] = np.where(spr[..., 3:4] > 0, np.array(BODY, np.uint8), 0)
        elif g.startswith("rect:"):  # gray box marking an object's position and size (rect:112x96)
            rw, rh = wh(g[5:])
            spr = np.zeros((rh, rw, 4), np.uint8)
            spr[...] = (*BODY, 255)
        elif g.startswith("house:"):  # building spot: gray roof (trapezoid) + walls (box) silhouette; the stepped eaves show the cell size (house:112x96)
            rw, rh = wh(g[6:])
            im = Image.new("RGBA", (rw, rh), (0, 0, 0, 0))
            dd = ImageDraw.Draw(im)
            roof_h = int(rh * 0.56)
            dd.polygon([(int(rw * 0.16), 0), (int(rw * 0.84), 0), (rw - 1, roof_h), (0, roof_h)], fill=(*FAR, 255))
            dd.rectangle([int(rw * 0.07), roof_h, int(rw * 0.93), rh - 1], fill=(*BODY, 255))
            spr = np.array(im)
        elif g == "disc":  # icon size guide: gray circle guide_h cells across (its stepped edge shows the cell size)
            n = a.guide_h
            yy, xx = np.mgrid[0:n, 0:n]
            m = (xx + 0.5 - n / 2) ** 2 + (yy + 0.5 - n / 2) ** 2 <= (n / 2) ** 2
            spr = np.zeros((n, n, 4), np.uint8)
            spr[m] = (*BODY, 255)
        else:
            flip = g.endswith("_L")  # left-facing pose = mirrored right-facing pose
            base = g[:-2] if flip else g
            is_front = base in ("front", "back") or base.startswith("fwalk") or base.startswith("bwalk")
            pose = "stand" if base in ("front", "back") else ("fwalk" + base[5:] if base.startswith("bwalk") else base)
            spr = mannequin(getattr(a, "mannequin_h", 0) or a.guide_h, pose, front=is_front)
            if flip:
                spr = spr[:, ::-1].copy()
        sh, sw = spr.shape[:2]
        px = (x0 + x1) // 2 - sw // 2
        py = y1 - a.foot - sh
        m = spr[..., 3] > 0
        yy0, xx0 = max(py, 0), max(px, 0)
        sub = spr[yy0 - py:cells[1] - py, xx0 - px:cells[0] - px]
        mm = sub[..., 3] > 0
        img[yy0:yy0 + sub.shape[0], xx0:xx0 + sub.shape[1]][mm] = sub[..., :3][mm]
        placed.append([px, py, px + sw, py + sh])
    out = WORK / "templates" / "gemini"
    out.mkdir(parents=True, exist_ok=True)
    big = np.repeat(np.repeat(img, a.px, axis=0), a.px, axis=1)
    Image.fromarray(big).save(out / f"{a.name}.png", optimize=True)
    Image.fromarray(img).save(out / f"{a.name}_1x.png")
    spec = {"name": a.name, "cells": list(cells), "px": a.px, "size": [cells[0] * a.px, cells[1] * a.px], "layout": list(layout),
            "gutter": 0 if a.rects else a.gutter,
            "frame": list(frame), "frames": frames, "guides": guides, "guide_h": a.guide_h, "foot": a.foot, "placed": placed}
    (out / f"{a.name}.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")
    print(f"{out / (a.name + '.png')}  {big.shape[1]}x{big.shape[0]} px, {cells[0]}x{cells[1]} cells ({a.px} px each), {len(frames)} frame(s) of {frame[0]}x{frame[1]} cells")
    for i, (f, p) in enumerate(zip(frames, placed or [None] * len(frames))):
        print(f"  frame {i}: cells x {f[0]}–{f[2]}, y {f[1]}–{f[3]}" + (f", guide {p[2] - p[0]}x{p[3] - p[1]} cells (bottom y={p[3]})" if p else ""))


def key_mask(rgb: np.ndarray) -> np.ndarray:
    """Magenta background mask. Keeps magenta-tinted colors inside the drawing, like pink clothes:
    only blobs of magenta-tinted area (score > 60) that contain pure magenta (score > 170) count as background."""
    weak = bgmod.magenta_bg_mask(rgb)
    strong = weak & (bgmod.magenta_score(rgb) > 170)
    lab, n = ndi.label(weak)
    if n == 0:
        return weak
    has = ndi.sum(strong, lab, index=np.arange(1, n + 1)) > 0
    keep = np.zeros(n + 1, bool)
    keep[1:] = has
    return keep[lab]


def ambiguous_share(rgb, rgba_cells, grid, de_thr=6.0, inset=0.2, share=0.25) -> float:
    """Share of ambiguous cells: cells where at least a quarter of the interior pixels (excluding the outer 20%)
    differ clearly (ΔE > 6) from the read cell color. Rises when bleeding reaches inside cells or patterns are smaller than a cell."""
    from pxlab.color import delta_e, rgb_to_oklab
    rec = metrics.reconstruct(rgba_cells, grid, rgb.shape[:2])
    bad = (delta_e(rgb_to_oklab(rgb[..., :3]), rgb_to_oklab(rec[..., :3])) > de_thr).astype(np.float64)
    integ = np.pad(bad.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    xs, ys = grid.xs, grid.ys
    fgc = rgba_cells[..., 3] > 0
    n = amb = 0
    for r, c in zip(*np.where(fgc)):
        y0, y1, x0, x1 = int(ys[r]), int(ys[r + 1]), int(xs[c]), int(xs[c + 1])
        iy, ix = int(round((y1 - y0) * inset)), int(round((x1 - x0) * inset))
        ya, yb, xa, xb = y0 + iy, max(y0 + iy + 1, y1 - iy), x0 + ix, max(x0 + ix + 1, x1 - ix)
        tot = integ[yb, xb] - integ[ya, xb] - integ[yb, xa] + integ[ya, xa]
        n += 1
        amb += tot / ((yb - ya) * (xb - xa)) >= share
    return amb / max(1, n)


def read_stability(rgb, rgba_mode, grid, bgm) -> dict:
    """Do different read methods give the same color: compare the cell's majority color (used), center pixel and mean color,
    and return the share of cells where any pair differs by ΔE > 6 (slightly) / ΔE > 12 (clearly)."""
    from pxlab.color import delta_e, rgb_to_oklab
    b, _ = sample_cells(rgb, grid, bgm, method="center")
    c, _ = sample_cells(rgb, grid, bgm, method="mean")
    fg = (rgba_mode[..., 3] > 0) & (b[..., 3] > 0)
    if not fg.any():
        return {"read_diff6": 0.0, "read_diff12": 0.0}
    la, lb, lc = [rgb_to_oklab(v[..., :3]) for v in (rgba_mode, b, c)]
    d = np.maximum(delta_e(la, lb), delta_e(la, lc))[fg]
    return {"read_diff6": round(float((d > 6).mean()), 4), "read_diff12": round(float((d > 12).mean()), 4)}


def defringe(rgba: np.ndarray, window: int = 2, max_local: int = 2):
    """Fix edge cells where the magenta background mixed with the outline. Returns: (fixed cell image, number of fixed cells).

    Gemini paints a few edge cells of a sprite in colors mixed with the background (dark red-purple, reddish brown). After color reduction
    they remain as floating red dots at toes, hat brims and staff tips. Such cells are
      (1) on an edge touching transparency, and
      (2) dark reddish (hue 290°–12°, saturation ≥ 0.35, chroma ≥ 0.18, lightness ≤ 0.62) or clearly magenta-tinted (min(R,B)−G > 0.2), and
      (3) have at most 2 reddish cells, themselves included, in the surrounding 5×5 (clustered colors like red clothes or berries are left alone).
    Protruding cells (≤ 1 neighbor) and bright magenta are removed; cells on the outline take the darkest neighbor color."""
    out = rgba.copy()
    k4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool)
    total = 0
    for _ in range(3):
        fg = out[..., 3] > 0
        if not fg.any():
            break
        edge = fg & ~ndi.binary_erosion(fg, structure=k4, border_value=0)
        c = out[..., :3].astype(np.float64) / 255.0
        r, g, b = c[..., 0], c[..., 1], c[..., 2]
        mx, mn = c.max(-1), c.min(-1)
        d = np.maximum(mx - mn, 1e-6)
        hue = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60.0
        sat = (mx - mn) / np.maximum(mx, 1e-6)
        redband = fg & ((hue >= 290) | (hue <= 12)) & (sat >= 0.35) & (mx - mn >= 0.18)   # exclude near-black outlines
        keyish = fg & (np.minimum(r, b) - g > 0.2)
        cand = edge & ((redband & (mx <= 0.62)) | keyish)
        if not cand.any():
            break
        k = 2 * window + 1
        local = ndi.uniform_filter((redband | keyish).astype(np.float64), size=k, mode="constant") * k * k
        cand &= local <= max_local + 0.5
        H, W = fg.shape
        lum = c @ np.array([0.299, 0.587, 0.114])
        todo = []
        for y, x in zip(*np.where(cand)):
            n4 = [(yy, xx) for yy, xx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)) if 0 <= yy < H and 0 <= xx < W and fg[yy, xx] and not cand[yy, xx]]
            bright_key = mx[y, x] > 0.7 and min(r[y, x], b[y, x]) - g[y, x] > 0.25
            todo.append((y, x, None if (bright_key or len(n4) <= 1) else min(n4, key=lambda q: lum[q])))
        for y, x, src in todo:
            out[y, x] = 0 if src is None else out[src]
        total += len(todo)
        if not todo:
            break
    return out, total


def read_image(path, spec, colors=24, clean=True, dots=False):
    """Read the returned image on the canvas grid as is. Returns: (1x RGBA sheet, info)."""
    rgb = np.array(Image.open(path).convert("RGB"))
    H, W = rgb.shape[:2]
    cw, ch = spec["cells"]
    pitch = (W / cw, H / ch)
    bgm = key_mask(rgb)
    weight = ndi.binary_dilation(~bgm, iterations=2).astype(np.float64)
    # (1) cell size found without knowing the grid: check that it matches the canvas grid
    auto = detect_grid(rgb, weight, pmin=3.0, pmax=80.0)
    # (2) share of color edges on the canvas grid (even spacing). Gemini sometimes draws the whole grid shifted by part of a cell:
    # try every whole-pixel offset and keep the best one when it is clearly better than offset 0
    px, py = edge_profiles(rgb, weight)

    def phased(prof, n, p, size):
        base = np.rint(np.arange(n + 1) * p).astype(np.int64)
        scores = [line_share(prof, np.clip(base + o, 0, size), p) for o in range(max(1, int(round(p))))]
        o = int(np.argmax(scores)) if max(scores) > scores[0] + 0.15 else 0
        return np.clip(base + o, 0, size), o

    xs, ox = phased(px, cw, pitch[0], W)
    ys, oy = phased(py, ch, pitch[1], H)
    share = (line_share(px, xs, pitch[0]), line_share(py, ys, pitch[1]))
    # compare with a grid shifted by half a cell (the right grid should score much higher)
    half = (line_share(px, np.clip(xs + int(round(pitch[0] / 2)), 0, W), pitch[0]), line_share(py, np.clip(ys + int(round(pitch[1] / 2)), 0, H), pitch[1]))
    grid = Grid(xs, ys, pitch[0], pitch[1], share[0], share[1])
    rgba, purity = sample_cells(rgb, grid, bgm, method="mode")
    rgba, n_fringe = defringe(rgba)
    fg = rgba[..., 3] > 0
    src = metrics.source_metrics(rgb, bgm, grid, rgba, purity)  # read loss: how much the source changes when each cell becomes one color
    pal, idx = reduce_colors(rgba[..., :3], fg, max_colors=colors, merge_de=5.0)
    if clean:
        idx = cleanup.clean(idx, pal, orphans=not dots)
    sheet = render_indexed(idx, pal)
    fgc = sheet[..., 3] > 0
    info = {"image": [W, H], "cells": [cw, ch], "pitch": [round(pitch[0], 3), round(pitch[1], 3)],
            "auto_pitch": [round(auto.pitch_x, 2), round(auto.pitch_y, 2)], "on_grid": [round(share[0], 3), round(share[1], 3)],
            "half_shift": [round(half[0], 3), round(half[1], 3)], "phase": [ox, oy], "purity": round(float(purity[fg].mean()) if fg.any() else 0.0, 3),
            "colors": int(len(pal)), "offcolor": round(src["offcolor"], 4), "sil_mismatch": round(src["sil_mismatch"], 4),
            "ambiguous": round(ambiguous_share(rgb, rgba, grid), 4),
            **read_stability(rgb, rgba, grid, bgm),
            "loss_de": round(src["loss_de"], 3), "defringed": int(n_fringe), "frames": []}
    inside = np.zeros_like(fgc)
    for (x0, y0, x1, y1) in cut_rects(spec):
        inside[y0:y1, x0:x1] = True
    for i, (x0, y0, x1, y1) in enumerate(spec["frames"]):
        m = fgc[y0:y1, x0:x1]
        if m.any():
            bx0, by0, bx1, by1 = bgmod.bbox(m)
            info["frames"].append({"i": i, "size": [int(bx1 - bx0), int(by1 - by0)], "top": int(by0), "foot_gap": int((y1 - y0) - by1),
                                   "left": int(bx0), "right_gap": int((x1 - x0) - bx1), "pixels": int(m.sum())})
        else:
            info["frames"].append({"i": i, "size": [0, 0], "pixels": 0})
    info["outside_frames"] = int((fgc & ~inside).sum())
    # size per blob (connected drawing): the blobs overlapping a frame most are that frame's drawing; measure their full extent.
    # this gives the uncut size even when a drawing (e.g. a building) spills slightly past its frame.
    lab, n = ndi.label(ndi.binary_dilation(fgc, iterations=1))
    lab = np.where(fgc, lab, 0)
    owner = {}
    for i, (x0, y0, x1, y1) in enumerate(spec["frames"]):
        ids, cnt = np.unique(lab[y0:y1, x0:x1], return_counts=True)
        for k, c in zip(ids, cnt):
            if k and c > owner.get(int(k), (None, 0))[1]:
                owner[int(k)] = (i, int(c))
    for f in info["frames"]:
        mine = [k for k, (i, _) in owner.items() if i == f["i"]]
        if not mine:
            continue
        m = np.isin(lab, mine)
        bx0, by0, bx1, by1 = bgmod.bbox(m)
        f["content"] = [int(bx0), int(by0), int(bx1), int(by1)]
        f["content_size"] = [int(bx1 - bx0), int(by1 - by0)]
    return sheet, info


def preview(rgba, scale, bg=GRAY_BG):
    im = Image.fromarray(rgba).resize((rgba.shape[1] * scale, rgba.shape[0] * scale), Image.NEAREST)
    out = Image.new("RGB", im.size, bg)
    out.paste(im, (0, 0), im)
    return out


def cut_rects(spec):
    """Area to cut per frame: the frame widened by half the gutter (gutter 2, frame 62 cells → 64x64 frame)."""
    g = spec.get("gutter")
    fr = spec["frames"]
    if g is None:   # older specs: infer from the gap between neighboring frames
        g = 0
        if len(fr) > 1:
            gaps = [b[0] - a[2] for a in fr for b in fr if b[0] >= a[2] and a[1] == b[1]] + [b[1] - a[3] for a in fr for b in fr if b[1] >= a[3] and a[0] == b[0]]
            g = min(gaps) if gaps else 0
    e = max(0, int(g) // 2)
    W, H = spec["cells"]
    return [[max(0, x0 - e), max(0, y0 - e), min(W, x1 + e), min(H, y1 + e)] for x0, y0, x1, y1 in fr]


def halved(spec):
    """Spec with cells split in half (128 cells, 16 px → 256 cells, 8 px). Frame coordinates are doubled too."""
    out = dict(spec, cells=[v * 2 for v in spec["cells"]], px=spec["px"] / 2, frame=[v * 2 for v in spec["frame"]],
               frames=[[v * 2 for v in f] for f in spec["frames"]])
    if spec.get("gutter") is not None:
        out["gutter"] = spec["gutter"] * 2
    return out


def cmd_read(a):
    spec = json.loads(Path(a.spec).read_text(encoding="utf-8"))
    sheet, info = read_image(a.image, spec, colors=a.colors, clean=not a.raw, dots=a.keep_dots)
    exp0 = spec["px"] * info["image"][0] / spec["size"][0]
    if abs(info["auto_pitch"][0] - exp0 / 2) / (exp0 / 2) < 0.04 and not a.no_split:
        # Gemini split the cells in half. The grid is clean, so read on the half-cell grid (the size is twice the request)
        print(f"Note: cells were split in half (asked {exp0:.1f}px → got {info['auto_pitch'][0]}px). Reading on the half-cell grid: the size is twice the request")
        spec = halved(spec)
        sheet, info = read_image(a.image, spec, colors=a.colors, clean=not a.raw, dots=a.keep_dots)
        info["split"] = 2
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(sheet).save(out / "sheet.png")
    k = max(1, min(8, 1024 // max(sheet.shape[:2])))
    preview(sheet, k).save(out / f"sheet_x{k}.png")
    for i, (x0, y0, x1, y1) in enumerate(cut_rects(spec)):
        f = info["frames"][i] if i < len(info["frames"]) else {}
        if a.cut == "content" and f.get("content"):      # cut by the drawing's bounds, not the frame (buildings, props)
            x0, y0, x1, y1 = f["content"]
        Image.fromarray(sheet[y0:y1, x0:x1]).save(out / f"frame_{i:02d}.png")
    (out / "info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    exp = info["pitch"][0]
    # verdict: the detected cell size matches the canvas, and edges do not fit a half-cell-shifted grid. Under 8% off-color pixels = clean
    ok = (abs(info["auto_pitch"][0] - exp) / exp < 0.03 and abs(info["auto_pitch"][1] - exp) / exp < 0.03
          and min(info["on_grid"]) > max(info["half_shift"]) + 0.3)
    info["grid_ok"] = bool(ok)
    info["clean"] = bool(ok and info["offcolor"] < 0.08)   # is each cell one clean color (little noise or bleeding)
    (out / "info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(f"{Path(a.image).name}: image {info['image'][0]}x{info['image'][1]}, canvas cell {info['pitch'][0]}px / detected cell {info['auto_pitch'][0]}x{info['auto_pitch'][1]}px, "
          f"on-grid edges {info['on_grid'][0]:.2f}/{info['on_grid'][1]:.2f} (half-cell shift {info['half_shift'][0]:.2f}/{info['half_shift'][1]:.2f}), "
          f"off-color pixels {info['offcolor'] * 100:.1f}%, cells that differ by read method {info['read_diff6'] * 100:.1f}% (clearly {info['read_diff12'] * 100:.1f}%), {info['colors']} colors → {('ON GRID' if info['clean'] else 'ON GRID (noisy cells)') if ok else 'OFF GRID'}")
    for f in info["frames"]:
        if f["pixels"]:
            cs = f.get("content_size")
            extra = f" (including outside the frame {cs[0]}x{cs[1]} cells)" if cs and cs != f["size"] else ""
            print(f"  frame {f['i']}: drawing {f['size'][0]}x{f['size'][1]} cells{extra}, margins top {f['top']}, bottom {f['foot_gap']}, left {f['left']}, right {f['right_gap']}")
        else:
            print(f"  frame {f['i']}: empty")
    if info["outside_frames"]:
        print(f"  cells drawn outside the frames: {info['outside_frames']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("make")
    s.add_argument("name")
    s.add_argument("--cells", default="128x128")
    s.add_argument("--px", type=int, default=16)
    s.add_argument("--layout", default="1x1")
    s.add_argument("--frame")
    s.add_argument("--gutter", type=int, default=2)
    s.add_argument("--guide", help="guide per frame: stand|front|walk1..4|none|<1x PNG> (comma-separated, cycled over the frames)")
    s.add_argument("--guide-h", type=int, default=0)
    s.add_argument("--mannequin-h", type=int, default=0, help="standing height of mannequin guides (default: --guide-h)")
    s.add_argument("--foot", type=int, default=3, help="margin below the feet (cells)")
    s.add_argument("--silhouette", action="store_true", help="draw PNG guides as gray silhouettes")
    s.add_argument("--box", action="store_true", help="paint the frame gray even when it is the whole canvas")
    s.add_argument("--rects", help='frames of different sizes: "x,y,w,h;x,y,w,h" (cells). Use instead of --layout/--frame')
    s.set_defaults(fn=cmd_make)
    s = sub.add_parser("read")
    s.add_argument("image")
    s.add_argument("--spec", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--colors", type=int, default=24)
    s.add_argument("--raw", action="store_true", help="no cleanup (stray dots etc.)")
    s.add_argument("--keep-dots", action="store_true", help="keep single-cell dots (eyes, buttons, highlights)")
    s.add_argument("--no-split", action="store_true", help="read split-cell images on the original grid")
    s.add_argument("--cut", choices=["frame", "content"], default="frame", help="cut frame_NN.png by frame (frame) or by drawing bounds (content)")
    s.set_defaults(fn=cmd_read)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
