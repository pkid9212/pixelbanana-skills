---
name: pixelbanana-anim
description: Turn one character image into a pixel art sprite sheet (walk, run, attack, jump, idle, front/back walk) with Nano Banana (Gemini image generation) in Chrome, and return the sheet, frames and a GIF. Use for requests like "/pixelbanana-anim walk cycle for hero.png" or "make an attack animation of this character". Needs the pixelbanana skill.
---

# pixelbanana-anim: sprite sheets from one character image

Builds on the `pixelbanana` skill (installed next to this one): same checkerboard canvas, same Gemini steps, same grid reader. The canvas holds the reference character in its top-left frame and a gray mannequin in each other frame, posed for one animation frame. Gemini redraws the canvas with the character in every pose; the result is read cell by cell, aligned and packed into a sheet.

Flow: **pre-checks** → **ref** (1x reference) → **prep** (canvas + prompt) → **Gemini web** → **read** (sheet, frames, GIF).

`ANIM` below means this skill folder's `lab` and `PB` the pixelbanana skill's `lab` (for example `~/.claude/skills/pixelbanana-anim/lab` and `~/.claude/skills/pixelbanana/lab`). Run outputs go to `$ANIM/Test/` (git-ignored):

| Path under `$ANIM/Test/` | What |
|---|---|
| `ref/<name>.png` | 1x reference made by `ref` |
| `templates/gemini/<name>.png` (+ `_1x.png`, `.json`) | canvas to upload, its 1x preview and spec |
| `prompts/canvas/_<name>.txt` | one-line prompt |
| `gen/gemini/<name>.png` | Gemini image imported from the Downloads folder |
| `out/anim/<name>/` | `<name>_sheet.png` (1x sheet, transparent), `<name>_sheet_x<k>.png` (preview), `<name>_NN.png` (frames), `<name>.gif`, `<name>_check.png` (reference + frames), `sheet.json` |

## Pre-checks

Do the pixelbanana pre-checks (Python packages, Claude in Chrome); skip any that already passed in this conversation. Also check that `$PB/tools/gcanvas.py` exists; if not, stop: the pixelbanana skill must be installed next to this one.

## 0. Inputs

| Item | Value | Default |
|---|---|---|
| reference | the character image the user gave (path) | (required) |
| `--action` | `walk` · `run` · `attack` · `jump` · `idle` · `walk-front` · `walk-back` | `walk` |
| `--frames` | walk 4/6/8, run 4–8, idle 2–4; attack, jump, walk-front, walk-back are 4 | walk 4, run 6, idle 2 |
| facing | side actions are drawn facing right; `read --left` mirrors the result | right |
| `--subject` | short English description of the character (outfit, weapon) | describe what you see in the reference |
| name | lowercase letters, digits, underscores; do not reuse one | `<character>_<action>` |

- Custom sequences: `--poses` with a comma list of mannequin poses instead of `--action`: `stand`, `walk1-4`, `atk1-4`, `idle1-2`, `jump1-4`, `cycle<n>_<k>` (walk), `run<n>_<k>`, `fwalk1-4`, `bwalk1-4`; add `_L` to face left.
- If the user has no character yet, make one first with `/pixelbanana` (`--kind character`, 32–64 cells), then use its 1x PNG.

## 1. Reference (1x)

```bash
python "$ANIM/tools/anim.py" ref <name> "<image>" [--height H]
```
- A transparent 1x PNG of 256 px or less (for example a pixelbanana result) is used as is (cropped).
- Upscaled pixel art: the pixel size is detected and the image read back to 1x.
- An illustration or photo: pass `--height` (cells, 32–64 recommended) to shrink it; the result is rough. Better: make a pixel version with `/pixelbanana` first.
- Open the preview with Read: is it clean pixel art, facing right for side actions? A character facing left: mirror it first (any image tool, or ask the user).

Height guide: about 32–64 cells. Taller characters only fit a few frames on the canvas.

## 2. Make the canvas and prompt

```bash
python "$ANIM/tools/anim.py" prep <name> "$ANIM/Test/ref/<ref>.png" --action <action> [--frames n] --subject "<subject>"
```
Picks a 64-, 128- or 256-cell canvas that fits the reference frame plus one frame per pose. Open the `_1x.png` preview once with Read to check the reference and the mannequins.

## 3. Draw it in Gemini

Do **step 2 of the pixelbanana SKILL.md** (open a tab, turn on image creation, upload the canvas, insert the prompt, wait, download), with this skill's canvas and prompt. All its rules apply: one tab per image, close tabs after downloading, image limits, retries.

## 4. Read the sheet

```bash
python "$ANIM/tools/anim.py" read <name> [--image <downloaded PNG>] [--left] [--cols c] [--ms m]
```
- Imports the newest Gemini image from Downloads (or `--image`), reads it on the grid, takes frames 1..n (the reference frame is dropped), puts grounded poses on the same ground row, and snaps colors close to the reference palette onto it.
- `--left` mirrors every frame. `--cols` wraps the sheet into rows. `--no-align` / `--no-snap` keep positions / colors as drawn.

## 5. Check and report

- Open `<name>_check.png` with Read: the reference first, then the frames. Look for: the same character in every frame (outfit, colors, weapon, hair), each pose matching the action, nothing cut off at frame edges, no leftover mannequin gray.
- Printed numbers: `ON GRID` (required); "reference redrawn ... silhouette" (below 60% means Gemini restyled the character); qa `head width` spread over 2 or `area ratio` far below the others means a frame changed shape.
- Bad frames or a drifted character → resend the same canvas once in a new tab and chat. Still wrong → tell the user which frames fail; a custom `--poses` run can redo only those poses.
- Tell the user, in their language: sheet path, frame count and size (cells), GIF path, and show the check image. On failure, say which step stopped and why.

## Notes

- Tested with a clean 55-cell character (walk and attack, 4 frames each: on grid, character kept). Other actions and much smaller or larger characters are untested; check the result closely.
- Weapons swung past a frame edge stay with their frame (frames are cut by connected drawing, not by the box). If two frames' drawings touch, they are split at the frame border and `read` prints a note; check those frames.
- Frames are packed left to right in pose order; `sheet.json` lists frame size, poses and the GIF frame time for game engines.
- The tools print in English; Gemini UI labels in pixelbanana step 2 are Korean.
