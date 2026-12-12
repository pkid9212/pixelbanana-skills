"""Draw a 512-cell image by having Gemini redraw it in 256-cell windows (8 px cells). Step 2 of /pixelbanana 512.

  python tools/gemini_pixel.py prep <name> 512 "<subject>" --kind <kind>     # step 1: 256-cell canvas <name>_256
  python tools/tile512.py next <name>      # read and merge the image just downloaded, then print the next window's canvas and prompt; repeat until done
  python tools/tile512.py fix  <name>      # redraw an off-grid 129–256 cell image (for 512: the step 1 image) using it as a draft
  python tools/tile512.py show <name>      # print the current window's canvas and prompt again (to resend)

  next --image <png>: use an image you already have.   next --force: use it even if a check fails.

Method:
- The 256-cell image is enlarged to a 512-cell draft with Scale2x. A plain 2x draft (2×2-cell pixels) makes Gemini copy that pixel size.
- Windows overlap by 40+ cells; overlaps take the new tile (except the last 12 cells of a window and outlines already finished). Gemini returns finished areas 95–99.9% unchanged.
- Attaching a detailed sample (templates/gemini/sample_axe_detail.png, a 256-cell axe) as the second image makes the detail denser.
- Finally colors closer than 9 are merged so tiles do not show seams.
"""
import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

L = Path(__file__).resolve().parent.parent
WORK = Path(os.environ.get("PIXELBANANA_WORK") or L / "Test")   # run outputs go under lab/Test (PIXELBANANA_WORK overrides it)
T = WORK / "templates" / "gemini"        # canvases and specs
P = WORK / "out" / "gemini" / "pixel"    # read results and tile job state
PROMPTS = WORK / "prompts" / "canvas"
SAMPLE = L / "templates" / "gemini" / "sample_axe_detail.png"   # bundled second image
CHECKER = ((255, 64, 255), (200, 0, 200))   # the two magenta checker colors of the 256-cell canvas (same as gcanvas)
W, OVER = 256, 40
TEXTURE = {
    "object": "with many fine 1-cell lines of surface texture, 1-cell highlights, engraved lines, small scratches and dents added inside every plain area",
    "character": "with many fine 1-cell folds, seams, stitches, strands of hair, fabric texture and 1-cell highlights added inside every plain area, and a clean face",
}
TEXTURE["front"] = TEXTURE["character"]
TEXTURE["free"] = TEXTURE["object"]
TEXTURE["scene"] = ("with many fine 1-cell blades of grass, leaf clusters, bark lines, stone cracks and moss, sand grains, wood grain, "
                    "water ripples and foam, and 1-cell highlights added inside every plain area")


def scale2x(s):
    v = s.astype(np.int64)
    v = (v[..., 0] << 24 | v[..., 1] << 16 | v[..., 2] << 8 | v[..., 3]) * (s[..., 3] > 0)
    q = np.pad(v, 1, mode="edge")
    b, h, d, f = q[:-2, 1:-1], q[2:, 1:-1], q[1:-1, :-2], q[1:-1, 2:]
    ok = (b != h) & (d != f)
    o = np.zeros((2 * s.shape[0], 2 * s.shape[1]), np.int64)
    o[::2, ::2], o[::2, 1::2] = np.where(ok & (d == b), d, v), np.where(ok & (b == f), f, v)
    o[1::2, ::2], o[1::2, 1::2] = np.where(ok & (d == h), d, v), np.where(ok & (h == f), f, v)
    return np.stack([o >> 24 & 255, o >> 16 & 255, o >> 8 & 255, o & 255], -1).astype("uint8")


def starts(lo, hi):
    """Window start cells covering the range lo..hi along one axis."""
    span = hi - lo
    if span <= W - 8:
        return [min(max((lo + hi - W) // 2, 0), 512 - W)]
    if span <= 2 * W - OVER:
        m = min(10, (2 * W - OVER - span) // 2)
        return [max(lo - m, 0), min(hi + m - W, 512 - W)]
    return [0, 128, 256]


def windows(alpha):
    ys = np.where(alpha)[0]
    seen, out = np.zeros_like(alpha), []
    for y in starts(int(ys.min()), int(ys.max()) + 1):
        left = np.where((alpha & ~seen)[y:y + W].any(0))[0]      # cover only the x range not yet drawn in this row (fewer empty windows for diagonal drawings)
        for x in (starts(int(left.min()), int(left.max()) + 1) if len(left) else []):
            new = alpha[y:y + W, x:x + W] & ~seen[y:y + W, x:x + W]
            if new.sum() >= 50:         # skip windows with nothing new to draw
                out.append([x, y])
                seen[y:y + W, x:x + W] = True
    return out


def read(name, image):
    cmd = [sys.executable, str(L / "tools" / "gemini_pixel.py"), "read", name] + (["--image", image] if image else [])
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", cwd=L)
    if r.returncode:
        sys.exit((r.stderr or r.stdout).strip())
    f = P / name / f"{name}_256x256.png"
    res = json.loads((P / name / "result.json").read_text(encoding="utf-8"))
    print(f"{name}: {'on grid' if res['grid_ok'] else 'off grid'} {res['on_grid']}, drawing {res['content']} cells, {res['colors']} colors")
    if res["split"] != 1 or not f.exists():
        sys.exit("Not read as 256×256 cells. Resend the same canvas.")
    return np.array(Image.open(f).convert("RGBA")), res


def stop(msg, force, cure=None):
    if not force and cure:
        sys.exit(f"{msg} Redraw it using this image as a draft: python tools/{cure}")
    if not force:
        sys.exit(f"{msg} Resend the same canvas and run next again (to use it anyway: --image and --force).")
    print(f"{msg} Using it anyway because of --force.")


def job_dir(name):
    return P / name


def load(name):
    d = job_dir(name)
    return json.loads((d / "job.json").read_text(encoding="utf-8")), np.array(Image.open(d / "state.png").convert("RGBA")), np.array(Image.open(d / "done.png").convert("L")) > 0


def save(name, job, st, done):
    d = job_dir(name)
    d.mkdir(parents=True, exist_ok=True)
    Image.fromarray(st).save(d / "state.png")
    Image.fromarray((done * 255).astype("uint8")).save(d / "done.png")
    (d / "job.json").write_text(json.dumps(job, indent=1, ensure_ascii=False), encoding="utf-8")


def win_name(name, i):
    return f"{name}_w{i + 1}"


def part(x, y, wins):
    xs, ys = sorted({w[0] for w in wins if w[1] == y}), sorted({w[1] for w in wins})
    v = "" if len(ys) == 1 else "upper" if y == ys[0] else "lower" if y == ys[-1] else "middle"
    h = "" if len(xs) == 1 else "left" if x == xs[0] else "right" if x == xs[-1] else "center"
    return " ".join(t for t in (v, h) if t)


HEAD = "The first attached image is a pixel art canvas: a 256 x 256 grid of square cells, each cell exactly 8 x 8 px, drawn as a magenta checkerboard so that every cell is visible. "
TAIL = ("Every art pixel is exactly ONE checker cell, aligned to the checkerboard, not smaller and not larger. "
        "In the result, the checkerboard is replaced by one flat solid magenta #FF00FF background. Same image size, nothing else: no text, labels, borders, floor or shadow. "
        "1-cell dark outline, limited palette, no anti-aliasing, no gradients.")


SCENE_TAIL = ("Every art pixel is exactly ONE checker cell, aligned to the checkerboard, not smaller and not larger. "
              "Same image size, the scene covers every cell edge to edge with no empty background, and nothing else: no text, labels, borders or people. "
              "Crisp hand-placed pixels, limited palette, no anti-aliasing, no blur, no gradients.")


def tail(kind):
    """kind = scene (a scene filling the canvas, like a background) drops the magenta background and outline phrases."""
    return SCENE_TAIL if kind == "scene" else TAIL


def canvas(n, q, spec, text):
    """Canvas and prompt with the 256×256-cell image q on the magenta checker."""
    yy, xx = np.mgrid[0:W, 0:W]
    chk = np.where(((xx + yy) % 2 == 0)[..., None], CHECKER[0], CHECKER[1]).astype("uint8")
    im = Image.fromarray(np.where(q[..., 3:] > 0, q[..., :3], chk).astype("uint8"))
    T.mkdir(parents=True, exist_ok=True)
    PROMPTS.mkdir(parents=True, exist_ok=True)
    im.save(T / f"{n}_1x.png")
    im.resize((2048, 2048), Image.NEAREST).save(T / f"{n}.png")
    (T / f"{n}.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")
    (PROMPTS / f"_{n}.txt").write_text(text, encoding="utf-8")
    print(f"first image: {T / (n + '.png')}\nsecond image: {SAMPLE}\n---\n{text}")


def fix(name):
    big = (T / f"{name}_256.json").exists()
    src = f"{name}_256" if big else name
    spec = json.loads((T / f"{src}.json").read_text(encoding="utf-8"))
    job = spec["pixel_job"]
    if spec["cells"] != [W, W]:
        sys.exit("fix only handles 129–256 cell images. For smaller ones, resend the same canvas.")
    f = P / src / f"{src}_{job['n']}x{job['n']}.png"
    if not f.exists():
        sys.exit(f"No read result: {f}")
    x0, y0 = spec["frames"][job["target_frame"]][:2]
    q = np.zeros((W, W, 4), "uint8")
    q[y0:y0 + job["n"], x0:x0 + job["n"]] = np.array(Image.open(f).convert("RGBA"))
    n = f"{src}_fix"
    spec.update(name=n, pixel_job=dict(job, place="fix"))
    canvas(n, q, spec, HEAD + f"On it is a rough draft of this drawing: {job['subject']}. Each of its art pixels is one checker cell, but the draft has stray and ragged pixels. "
           "The second attached image, a detailed axe, is only a sample on the same grid: it shows how crisp and dense the 1-cell pixels must be. "
           "Draw the first canvas again as the finished pixel art: the same shapes, outline, position, size and colors, with clean lines, clear clusters of pixels and crisp 1-cell detail. "
           "The axe of the second image does not appear in the result. " + TAIL)
    print(f"\nAfter downloading: python tools/" + (f"tile512.py next {name}" if big else f"gemini_pixel.py read {n}"))


def make(name):
    """Canvas and prompt for the current window."""
    job, st, done = load(name)
    i, wins = job["i"], job["windows"]
    x, y = wins[i]
    q = st[y:y + W, x:x + W]
    spec = json.loads((T / f"{name}_256.json").read_text(encoding="utf-8"))
    n = win_name(name, i)
    spec.update(name=n, frames=[[0, 0, W, W]], frame=[W, W], pixel_job={"n": W, "kind": job["kind"], "subject": job["subject"], "target_frame": 0, "exemplar": True, "place": "draft", "xy": [x, y]})
    where = part(x, y, wins)
    begun = (" One part of it is already finished, with rich 1-cell detail; the rest is still a plain draft."
             if (done[y:y + W, x:x + W] & (q[..., 3] > 0)).any() else "")
    t = (HEAD + f"On it is {'a close-up of the ' + where + ' part of this drawing' if where else 'this drawing'}: {job['subject']}. Each of its art pixels is one checker cell.{begun} "
         "The second attached image, a detailed axe, is only a sample on the same grid: it shows how dense the 1-cell detail must be. "
         "Draw the first canvas again as the finished high resolution pixel art, with twice as much detail as now, as dense as on the axe sample: "
         f"the same shapes, outline, position and colors, {TEXTURE[job['kind']]}. "
         f"The axe of the second image does not appear in the result.{' The drawing continues past the edges of the image.' if where else ''} " + tail(job["kind"]))
    print(f"\n[tile {i + 1}/{len(wins)}]")
    canvas(n, q, spec, t)


def finish(name):
    job, st, _ = load(name)
    b, fg = st.copy(), st[..., 3] > 0
    count, keep = Counter(map(tuple, b[fg][:, :3].tolist())), []
    for k, _n in count.most_common():
        t = next((p for p in keep if max(abs(u - v) for u, v in zip(p, k)) <= 9), None)
        if t is None:
            keep.append(k)
        else:
            b[fg & (b[..., :3] == k).all(2), :3] = t
    d = job_dir(name)
    im = Image.fromarray(b)
    im.save(d / f"{name}_512x512.png")
    prev = Image.new("RGB", (1024, 1024), (112, 118, 136))
    big = im.resize(prev.size, Image.NEAREST)
    prev.paste(big, (0, 0), big)
    prev.save(d / f"{name}_x2.png")
    x0, y0, x1, y1 = im.getchannel("A").getbbox()
    print(f"\ndone: {d / f'{name}_512x512.png'}  (512x512 cells, drawing {x1 - x0}x{y1 - y0} cells, colors {len(count)} → {len(keep)})\npreview: {d / f'{name}_x2.png'}")


def accept(wins, i):
    """Cells to take from window i's result. The last 12 cells of a window are skipped where another window covers them more deeply: Gemini drew thin objects at window edges wrongly (a merchant's staff)."""
    def depth(w):
        yy, xx = np.mgrid[0:512, 0:512]
        return np.minimum.reduce([xx - w[0], w[0] + W - 1 - xx, yy - w[1], w[1] + W - 1 - yy])
    me = depth(wins[i])
    other = np.maximum.reduce([depth(w) for j, w in enumerate(wins) if j != i] or [np.full((512, 512), -1)])
    x, y = wins[i]
    return ((me >= 12) | (other <= me))[y:y + W, x:x + W]


def step(a):
    name = a.name
    if not (job_dir(name) / "job.json").exists():
        if not (T / f"{name}_256.json").exists():
            sys.exit(f"No {name}_256 canvas. First run gemini_pixel.py prep {name} 512 \"<subject>\"")
        img, res = read(f"{name}_256_fix" if (T / f"{name}_256_fix.json").exists() else f"{name}_256", a.image)
        if not res["grid_ok"]:
            stop("The 256-cell image is off grid.", a.force, f"tile512.py fix {name}")
        elif min(res.get("even", [0])) > 0.62:
            stop("The 256-cell image has pixels clumped 2×2.", a.force)
        src = json.loads((T / f"{name}_256.json").read_text(encoding="utf-8"))["pixel_job"]
        st = scale2x(img)
        job = {"subject": src["subject"], "kind": src["kind"], "i": 0, "windows": windows(st[..., 3] > 0)}
        save(name, job, st, np.zeros((512, 512), bool))
        print(f"Made the 512-cell draft. {len(job['windows'])} tiles: {job['windows']}")
        return make(name)
    job, st, done = load(name)
    i, wins = job["i"], job["windows"]
    if i >= len(wins):
        return finish(name)
    x, y = wins[i]
    img, res = read(win_name(name, i), a.image)
    s, k = st[y:y + W, x:x + W], done[y:y + W, x:x + W]
    same = float(((img[..., 3] > 0) == (s[..., 3] > 0)).mean())
    print(f"outline match with the draft: {same:.1%}")
    if not res["grid_ok"]:
        stop("The tile is off grid.", a.force)
    if same < 0.98:
        stop("The tile's outline differs from the draft.", a.force)
    use = accept(wins, i)
    use &= ~(k & ((img[..., 3] > 0) != (s[..., 3] > 0)))      # do not change outlines of already finished areas
    s[use] = img[use]
    k[use] = True
    job["i"] = i + 1
    save(name, job, st, done)
    finish(name) if i + 1 == len(wins) else make(name)


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
sub = p.add_subparsers(dest="cmd", required=True)
s = sub.add_parser("next")
s.add_argument("name")
s.add_argument("--image")
s.add_argument("--force", action="store_true")
for c in ("show", "fix"):
    s = sub.add_parser(c)
    s.add_argument("name")
a = p.parse_args()
{"next": step, "show": lambda a: make(a.name), "fix": lambda a: fix(a.name)}[a.cmd](a)
