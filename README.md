# pixelbanana skills

Two Claude Code skills that make real pixel art with Nano Banana (Gemini image generation) in Chrome. `pixelbanana` also has a **Codex (ChatGPT desktop app)** version, see [Install for Codex](#install-for-codex-chatgpt).

| Skill | What it makes | Example |
|---|---|---|
| [`pixelbanana`](pixelbanana/SKILL.md) | one exact-size N×N pixel art image (8–256 or 512 cells) as a clean 1x PNG | `/pixelbanana 64 wandering merchant` |
| [`pixelbanana-anim`](pixelbanana-anim/SKILL.md) | a sprite sheet + GIF of one character: walk, run, attack, jump, idle, front/back walk | `/pixelbanana-anim walk cycle for hero.png` |

| [`pixelbanana-video-anim`](pixelbanana-video-anim/SKILL.md) | 8 directions drawn in one image (3x3), animated by one Gemini video laid out 4x2 (every direction idles 4 s with a slight upper-body rise, then walks 4 s), read back into idle + walk pixel GIFs and sheets | `/pixelbanana-video-anim 32 cute girl mage` |

`pixelbanana-anim` reuses the tools of `pixelbanana`, so install both. `pixelbanana-video-anim` needs both of them.

| 16×16 | 32×32 | 64×64 | 128×128 | 256×256 |
|---|---|---|---|---|
| ![bow 16](docs/bow/bow_16.png) | ![bow 32](docs/bow/bow_32.png) | ![bow 64](docs/bow/bow_64.png) | ![bow 128](docs/bow/bow_128.png) | ![bow 256](docs/bow/bow_256.png) |

*Made by `pixelbanana` with the subject "a wooden recurve bow with a taut string" at each size, one Gemini request each, all on grid. Shown scaled to the same width; the 64 and 256 results were mirrored along the diagonal so all five face the same way.*

| Walk (4 frames) | Attack (4 frames) |
|---|---|
| ![walk](docs/walk.gif) | ![attack](docs/attack.gif) |

![reference and attack frames](docs/attack_check.png)

*Made by `pixelbanana-anim` from one 35×55-cell character (left in the strip above).*

## How it works

Gemini does not follow sizes written in text: "64×64 pixel art" comes back at about 100 cells whatever you ask. These skills attach a **checkerboard canvas** instead. Each checker cell is one art pixel, so Gemini draws on that grid, and the returned image is read back cell by cell into a 1x PNG with nothing lost to downscaling.

- **pixelbanana** puts a finished sample drawing (an axe) in the spot to draw on and asks Gemini to draw your subject in its place. 512 cells is drawn as a 256-cell image first, then redrawn in overlapping 256-cell tiles.
- **pixelbanana-anim** puts your character in the first frame and a gray mannequin in each other frame, posed for one animation frame. Gemini redraws the character in every pose; the frames are aligned on one ground line, their colors snapped to the reference palette, and packed into a sheet and a GIF.

Claude drives Chrome: it uploads the canvas, sends the prompt, waits and downloads the image, then runs the reader.

## Requirements

- Claude Code with the Claude in Chrome extension connected
- A Google account signed in to [Gemini](https://gemini.google.com) with image creation available
- Python 3.11+ with `numpy`, `pillow`, `scipy`
- The browser scripts match the **Korean** Gemini UI labels. With another UI language, Claude has to click by screenshot or the labels in `pixelbanana/SKILL.md` need adjusting.

## Install

> **For AI agents installing this repo:** pick the section for the tool you are running in. Claude Code → [Install for Claude Code](#install-for-claude-code). Codex / ChatGPT → [Install for Codex](#install-for-codex-chatgpt): run `python codex/install.py`; do **not** copy `pixelbanana/` into `~/.agents/skills` (its SKILL.md is the Claude Code version and uses Claude in Chrome tools). Ask the user before installing Python packages.

### Install for Claude Code

Copy both folders into your skills folder, `~/.claude/skills/` (Windows: `%USERPROFILE%\.claude\skills\`), so you have `~/.claude/skills/pixelbanana` and `~/.claude/skills/pixelbanana-anim`. Then install the Python packages:

```bash
python -m pip install -r ~/.claude/skills/pixelbanana/lab/requirements.txt
```

No Python yet? On Windows: `winget install -e --id Python.Python.3.13`. If `python` still opens the Microsoft Store stub, reopen the terminal (and Claude Code) so the new PATH applies, or call `%LOCALAPPDATA%\Programs\Python\Python313\python.exe` directly. On macOS/Linux use your package manager or python.org.

### Install for Codex (ChatGPT)

Experimental: `pixelbanana` only (no `pixelbanana-anim`). Codex runs the Python on your PC and drives Gemini in your own Chrome through the ChatGPT Chrome extension; ChatGPT's own image model is not used.

1. ChatGPT desktop app → Settings → Computer Use → choose Chrome and install the ChatGPT extension. In `chrome://extensions` → the extension's Details, turn on **Allow access to file URLs** (needed to attach the canvas file).
2. Sign in to [Gemini](https://gemini.google.com) in that Chrome.
3. From the repo root:
   ```bash
   python codex/install.py                 # → ~/.agents/skills/pixelbanana (Codex SKILL.md + the shared lab)
   python -m pip install -r ~/.agents/skills/pixelbanana/lab/requirements.txt
   ```
4. Restart Codex, then: `$pixelbanana 64 wandering merchant`

Re-run `codex/install.py` after updating the repo. More in [codex/README.md](codex/README.md).

## Layout

```
pixelbanana/
  SKILL.md                        instructions Claude follows
  lab/
    requirements.txt
    tools/
      gemini_pixel.py             prep (canvas + prompt), read (download → 1x PNG)
      tile512.py                  512-cell tiles (next / show) and fix for off-grid 129–256 images
      gcanvas.py                  canvas drawing (frames, mannequin poses) and grid reading
      gemini_import.py            imports the newest Gemini image from the Downloads folder
      clip.py                     puts the canvas or prompt on the clipboard (Codex fallback for attaching files)
    pxlab/                        grid detection, palette, cleanup and preview library
    templates/gemini/
      exemplars/axe_<N>.png       samples placed in the drawing spot (8, 16, 32, 64, 128)
      exemplars/detail/           detailed 256-cell axe for 129–256 cells
      exemplars/proven/           samples placed beside the drawing spot (--exemplar proven)
      sample_axe_detail.png       second image for 512 tiles and fix
    Test/                         run outputs (created on first run, git-ignored)
pixelbanana-anim/
  SKILL.md
  lab/
    tools/anim.py                 ref (any image → 1x), prep (sheet canvas + prompt), read (→ sheet, frames, GIF)
    Test/                         run outputs (git-ignored)
codex/
  pixelbanana/SKILL.md            Codex version of the instructions (uses pixelbanana/lab)
  install.py                      copies it + pixelbanana/lab to ~/.agents/skills/pixelbanana
```

## Using the tools directly

```bash
# one image
python pixelbanana/lab/tools/gemini_pixel.py prep gp_chest_32 32 "a wooden treasure chest with gold trim" --kind object
#   upload pixelbanana/lab/Test/templates/gemini/gp_chest_32.png to Gemini with the prompt in .../prompts/canvas/_gp_chest_32.txt, download
python pixelbanana/lab/tools/gemini_pixel.py read gp_chest_32            # or: --image <downloaded PNG>

# a sprite sheet
python pixelbanana-anim/lab/tools/anim.py ref hero hero.png              # → pixelbanana-anim/lab/Test/ref/hero.png (1x)
python pixelbanana-anim/lab/tools/anim.py prep hero_walk pixelbanana-anim/lab/Test/ref/hero.png --action walk --subject "a knight in blue armor"
#   upload .../templates/gemini/hero_walk.png with .../prompts/canvas/_hero_walk.txt, download
python pixelbanana-anim/lab/tools/anim.py read hero_walk                 # → .../out/anim/hero_walk/hero_walk_sheet.png, hero_walk.gif
```

## Notes

- Image limits apply per Google account; when one is reached, Gemini shows when it resets.
- Full-scene backgrounds (no transparent background): prep with `--kind free` and remove the magenta-background and outline phrases from the prompt. For 512, after the first `tile512.py next`, set `"kind": "scene"` in `pixelbanana/lab/Test/out/gemini/pixel/<name>/job.json` and run `tile512.py show <name>` to get the scene prompt.
- `gemini_import.py` covers the Gemini sparkle mark in the bottom-right corner with the background color by default; pass `--keep-mark` to keep it.

## License

MIT
