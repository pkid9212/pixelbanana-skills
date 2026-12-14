---
name: pixelbanana-video-anim
description: Turn one pixel art character into 8-direction idle + walk animation GIFs with a single Gemini video. pixelbanana draws the character (resent until it is at the asked resolution), Nano Banana draws all 8 directions at once in a 3x3 grid (2048 px result), Gemini video (Veo) animates the 8 directions laid out 4x2 (every direction breathes in place for 4 s, then walks in place for 4 s), and both parts are read back onto the pixel grid as idle and walk sprite sheets + GIFs. Use for requests like "/pixelbanana-video-anim 32 cute girl mage" or "make an 8-direction walk GIF from a video". Needs the pixelbanana and pixelbanana-anim skills.
---

# pixelbanana-video-anim: 8 directions from one video

Steps (what the user asked for):
1. **pixelbanana** draws the character as N×N pixel art. An image that is not at the canvas resolution (split cells, off grid, larger than N) is refused, and the same canvas is sent again until it is.
2. **One Gemini image draws all 8 directions at once**: a 3x3 canvas, the step 1 character in the centre, a gray mannequin turned to each of the 8 directions around it. The canvas is planned for a **2048 px (2K) result**.
3. The 8 directions are laid out **4x2** on a flat key colour (16:9 start image, 8–9 video px per cell). **Gemini video** animates it in two parts: **0–4 s idle** (every direction only breathes, with an occasional blink: no head turn, no looking around), **4–8 s walk** in place toward its own direction.
4. Both parts (0–4 s idle, 4–8 s walk, 12 fps = 48 frames each) are read back cell by cell onto the same pixel grid (key colour removed, colours snapped to the character's palette, every frame aligned) → idle and walk sprite sheets, frames and **pixel GIFs**, plus one idle→walk GIF.

`VA` = this skill's `lab` (`~/.claude/skills/pixelbanana-video-anim/lab`), `PB` = the pixelbanana skill's `lab`. Tool: `python "$VA/tools/vanim.py"`. It imports pixelbanana-anim's `eight.py` (mannequins, canvas, grid reader): both skills must be installed next to this one. Outputs go to `$VA/Test/` (git-ignored):

| Path under `$VA/Test/` | What |
|---|---|
| `upload/` | copies of every file to upload (canvas, start image, prompt `.txt`) |
| `out/vanim/<name>/ref.png` | step 1: 1x character |
| `templates/gemini/<name>_grid.png` (+ `_1x.png`, `.json`) | step 2 canvas |
| `out/vanim/<name>/dirs/<DIR>.png`, `grid_1x.png`, `grid_x6.png`, `palette.png` | step 2 read: each direction, the video start sheet (4x2), the palette |
| `out/vanim/<name>/video_start.png`, `video_prompt.txt` | step 3 upload |
| `out/vanim/<name>/<name>_idle_walk.gif` (+ `_x4`) | step 4: all 8 directions, idle then walk |

Directions: `S` front, `SE`, `E` right, `NE`, `N` back, `NW`, `W` left, `SW` (`C` = the step 1 character, centre of the 3x3 drawing canvas). Video layout 4x2: `S SE E NE / N NW W SW`; sheet rows in the same order.

## Pre-checks

Do the pixelbanana pre-checks (Python packages, Claude in Chrome, Gemini sign-in and plan). This skill assumes **`OUT_PX=2048`** (a Google AI plan account); on a 1024 px account the 3x3 canvas gets 4 px cells and usually comes back off the grid: tell the user and use a 2048 account. Also check ffmpeg: `python -c "import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())"` (or `ffmpeg` on PATH); if missing, ask before `python -m pip install imageio-ffmpeg`.

## 0. Inputs

| Item | Default |
|---|---|
| N (character size in cells) | 32 |
| subject (short English description) | required |
| name (lowercase, digits, `_`; not reused) | `v<character>` |
| video | 4x2, idle 4 s then walk 4 s (`read --idle-walk 4`); read at `--fps 12` |

## 1. Character (pixelbanana)

```bash
python "$PB/tools/gemini_pixel.py" prep <name> <N> "<subject>" --kind front --out-px 2048
```
Draw it in Gemini (pixelbanana step 2; copy the canvas and the prompt as `<name>.prompt.txt` into the scratchpad and use the upload-and-send script below). Then:
```bash
python "$VA/tools/vanim.py" ref <name> --height <N> --subject "<subject>" [--image <PNG>]
```
`REJECTED` (split cells, off grid, larger than N×N, empty) → **resend the same canvas in a new tab and chat**, then run `ref` again with the new download, until it passes. Split cells twice in a row → make the canvas again with `--exemplar proven` (a finished sample beside the frame) and send that (Dec 2026, 32-cell mage: the axe canvas came back split, at 64 cells, twice; the `proven` canvas came back ON GRID, 27x32, on the first try). Never shrink, enlarge or re-read a refused image. Open `out/vanim/<name>/ref_x8.png` with Read: one whole character, front view, no leftover axe; otherwise resend. (An existing 1x pixel art PNG can be used instead: `ref <name> --pixel <PNG>`.)

## 2. All 8 directions in one image

```bash
python "$VA/tools/vanim.py" grid <name> --subject "<subject>" --out-px 2048
```
Prints the canvas and prompt file (already copied to `Test/upload/`). Upload the canvas + prompt file, send, wait, download (step "Gemini" below), then:
```bash
python "$VA/tools/vanim.py" read <name> [--image <PNG>]
```
`read` uses pixelbanana-anim's grid reader: an image off the grid, with split cells, an empty frame, or several directions much taller than the character is `REJECTED` → `vanim.py show <name> grid` and resend in a new tab and chat. It also checks facing: each right-column frame (NE, E, SE) must match the **mirror** of its left-column partner (`facing E/W: difference as drawn 0.78, mirrored 0.04` is right; drawn < mirrored = both face the same way → `REJECTED`). On success it maps every direction onto one palette and makes the 4x2 video start image and prompt (`--layout 3x3` makes the old 3x3 one instead: centre idle, 8 directions walk, no idle per direction). Open `grid_x6.png` with Read: same outfit and colours as the centre, N a back view, S a front view. Trust the facing numbers over a glance at the small preview (a 6x preview of 23-cell side views was misread once; a side-by-side render of `dirs/W.png` and `dirs/E.png` settled it). A different character → resend the grid stage.

## 3. Video (Gemini 동영상 만들기 / Create video)

`read` prints `[video] start image` and `[video] prompt file` (in `Test/upload/`). In a **new tab** at `https://gemini.google.com/u/<N>/app`:
1. Turn on video creation: open `업로드 및 도구` (Upload & tools) and click `동영상 만들기` (Create video) (script below). The prompt box then shows `동영상을 설명하세요.` (Describe your video) with a `동영상` (Videos) chip and a `가로` (Landscape) aspect button: keep `가로` / Landscape. `no button` → the account cannot make videos: tell the user.
2. Add the file input (after turning on video mode), upload the start image + prompt file, run the send script with the video `MARK`/`END`.
3. Wait: "I'm generating your video…" then "Your video is ready!" (about 1.5 minutes in the Dec 2026 run). Status check:
   ```js
   const v=[...document.querySelectorAll('model-response video')];const lt=([...document.querySelectorAll('model-response')].pop()||{}).innerText||'';v.length?'VIDEO '+v.map(x=>x.videoWidth+'x'+x.videoHeight+' '+x.duration).join(','):'busy: '+lt.slice(0,150)
   ```
   Daily video limits are small: on a limit message, stop and tell the user when it resets; never resend in a loop.
4. Download the MP4 (`gemini_generated_video_*.mp4`):
   ```js
   const b=[...document.querySelectorAll('model-response button')].find(b=>/^(동영상 다운로드|Download video)$/.test(b.getAttribute('aria-label')||''));b?(b.click(),'clicked'):'none'
   ```
   Check that a new `.mp4` is in Downloads within ~15 s.

The default start image (from `read`) is the 4x2 idle→walk one: 8 characters, the largest whole scale that fits (32-cell character: 13 px per cell = 8.7 px in the 720p video), prompt in two timed parts. The idle part asks for breathing only (chest and shoulders rise and fall, a very small bob, an occasional blink; the head does not turn, the character keeps looking straight ahead and never looks around, arms and held items stay put): in the first test, whose prompt said nothing against looking around, one direction turned its head in the idle.

**Fewer directions, bigger cells:** `python "$VA/tools/vanim.py" video <name> --dirs C,S` makes a start image with only those directions in one row (C = idle), at the largest whole scale (C,S on a 32-cell character: 28 px per cell, 18.7 px in the 720p video instead of 6), its prompt, and uploads `Test/upload/c_s_*`; then `pixel <name> --tag c_s`. Outputs go to `out/vanim/<name>/c_s/`. Tested Dec 2026 (Gemini Veo, C+S): framing IoU 0.99, on grid 0.88 / 0.90 after snapping, no weak frame, versus 0.74 / 0.78 with 8 weak frames for the 3x3 at 6 px cells. Bigger cells keep the grid much better; make the directions in a few videos (e.g. C,S / E,N / SE,NE) when the grid matters.

The same idle→walk video for a chosen set of directions: `video <name> --dirs ... --cols 4 --idle-walk 4 --tag <tag>`, then `pixel <name> --tag <tag>`.

```bash
python "$VA/tools/vanim.py" pixel <name> [--video <MP4>] [--fps 12]
```
Without `--video` it takes the newest video in Downloads newer than the start image. For the idle→walk video it reads both parts (`idle/` = 0–4 s, `walk/` = 4–8 s) and joins them in `<name>_idle_walk.gif`; `--start`/`--dur` (with `--label`) read one window only (the 3x3 video: default `--start 0 --dur 2`). The ✦ watermark lands in the bottom-right slot: `pixel` paints small blobs that touch no character with the key colour before reading.

## 4. Check and report

- `pixel` finds the sheet in the first video frame by matching the characters' shapes with the start image (`framing match (IoU …)`, searched over scale and offset; the ✦ watermark and specks are ignored) and prints the cell size (`cell … px (planned …)`). IoU 0.9+ → the video kept the framing (Dec 2026: 0.98, 6.00 px cells exactly as planned). Below 0.5 → Veo zoomed, cropped or redrew: look at the check image; if the characters are cut or misread, resend the video stage (`vanim.py show <name> video`).
- **Pixel grid check (printed by every `pixel` run):** `on grid (edges on cell borders, x / y …): sheet grid … -> snapped per character …`. Veo moves each character by fractions of a cell (walk bob, about 1–3 px of a 6 px cell), so one grid for the whole sheet fits only the first frame (Dec 2026 mage: 0.73 / 0.35 on the sheet grid). `pixel` therefore snaps every character in every frame to its own sub-cell offset, x and y separately, to the offset that puts the most of its colour edges on cell borders (same video: 0.74 / 0.78; random placement 0.33, the start image 1.00). Character frames that stay under 0.5 on an axis are listed (`Note: … N#4 0.42/0.68`): Veo redrew them off any grid; look at them in the check image, or try another `--start`. `--no-snap` turns the snap off (one grid for the sheet).
- Open `idle/<name>_check.png` and `walk/<name>_check.png` with Read (rows `S, SE, E, NE, N, NW, W, SW` × 8 sampled frames): the same character in every frame; in the idle, only breathing and blinks (no head turn, no other change of the face); in the walk, legs alternating; nothing cut off, no key colour left. A note `X has … pixels per frame` means that direction changed size or was keyed badly. An idle that looks around or a switch to walking far from 4 s → resend the video stage (`vanim.py show <name> video`).
- Rerunning `pixel` is free (no Gemini request).
- Tell the user, in their language: `<name>_idle_walk.gif` (`_x4` enlarged), the per-direction GIFs in `idle/gif/` and `walk/gif/`, the two sheets (8 rows × 48 frames, frame size in cells, 12 fps), and show both check images. On failure, say which step stopped and why.

## Gemini (Claude in Chrome)

Follow pixelbanana step 2 for tabs, file input, waiting and downloads (one tab per image or video; up to 4 tabs; never close tabs while work remains; never pass Google's unusual-traffic check for the user).

Upload-and-send (images in order, then the `.txt` as the prompt). `MARK`/`END` = `attached image is a pixel art canvas` / `no gradients.` for image stages, `Animate this image` / `no music.` for the video:
```js
const MARK='attached image is a pixel art canvas', END='no gradients.';
const w=ms=>new Promise(r=>setTimeout(r,ms));const fs=[...document.getElementById('lab-file-input').files];const ed=document.querySelector('div.ql-editor[contenteditable="true"]')||document.querySelector('[contenteditable="true"]');
const imgs=fs.filter(f=>f.type.startsWith('image/'));const txt=fs.find(f=>f.name.endsWith('.txt'));
for(const f of imgs){const dt=new DataTransfer();dt.items.add(f);ed.focus();ed.dispatchEvent(new ClipboardEvent('paste',{clipboardData:dt,bubbles:true,cancelable:true}));await w(5000);}
document.getElementById('lab-file-input').style.display='none';const P=(await txt.text()).trim();ed.focus();document.execCommand('selectAll');document.execCommand('insertText',false,P);await w(800);
const t=ed.innerText.trim();const ok=t.includes(MARK)&&t.endsWith(END);
if(ok){[...document.querySelectorAll('button')].find(b=>/보내기|Send message/.test(b.getAttribute('aria-label')||'')).click()}(ok?'sent ':'check ')+imgs.map(f=>f.name).join(',')
```
Video mode on:
```js
const w=ms=>new Promise(r=>setTimeout(r,ms));
[...document.querySelectorAll('button')].find(b=>/업로드 및 도구|Upload & tools/.test(b.getAttribute('aria-label')||'')).click();await w(1500);
const b=[...document.querySelectorAll('button,[role=menuitem],[role=menuitemcheckbox]')].find(e=>/동영상 만들기|Create video/.test(e.innerText)&&e.offsetParent);b&&b.click();await w(1500);b?b.innerText:'no button'
```
Image download: pixelbanana-anim's download script (`옵션 더보기` → `다운로드`/`이미지 다운로드`, or `Download full size image` in English).

## Notes

- Why one 4x2 video: one Veo request animates all 8 directions at once with the same timing, idle and walk included, and the start image fixes where every character is, so the video can be read back on the known pixel grid (cell = start scale × video width / 1920; `pixel` measures it again from the first frame). The 3x3 video (`read --layout 3x3`) has only one idle (the centre).
- The reader removes small camera drift (whole-frame shift), keys the background by its colour, fixes edge cells that are a mix of the key and the outline, snaps every pixel to the character's palette (from step 2), and aligns every frame (lowest pixel on one ground row, head centred) so walkers stay in place even if the video slid them.
- The key colour is chosen as far as possible from the character's colours (green, cyan, magenta, white or dark gray).
- Mirrors are not used: Gemini draws all 8 directions in step 2, as asked.
- Gaps inside the character (between a staff and the body) stay transparent; only 1-cell pinholes are closed. (Filling all holes once put the key green into frames.)
- Tested (Dec 2026, 2048 px account, 32-cell cute girl mage): ref ON GRID on the 3rd try (`--exemplar proven`), 3x3 directions ON GRID on the 1st try (16 px cells, frames 31x37), one Veo video 1280x720 10 s (started from the exact start image, camera still), 2 s at 12 fps → 9 rows × 24 frames of 31x35 cells, 23 colours; the centre idled with a blink, the 8 directions walked in place. 5 Gemini requests in all (3 ref images, 2 of them refused; 1 grid image; 1 video), about 15 minutes.
- Tested (Dec 2026, same mage, 4x2 idle→walk at 8 px video cells, 10 s Veo video): framing IoU 0.98–0.99, the switch to walking happened at 4 s, 8 rows × 48 frames per part; on grid after snapping about 0.7–0.8 on both axes. That run's idle prompt did not forbid looking around: one direction (SE) turned its head during the idle, which led to the breathing-only idle prompt (blinks allowed; not yet tested against Veo).
