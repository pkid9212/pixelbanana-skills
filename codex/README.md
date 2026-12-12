# pixelbanana for Codex (ChatGPT)

The same skill for **Codex** in the ChatGPT desktop app: Codex runs the Python on your PC, and drives **Gemini (Nano Banana) on gemini.google.com in your own Chrome** through the ChatGPT Chrome extension, the way Claude Code uses Claude in Chrome. ChatGPT's own image model is not used.

## Setup

1. ChatGPT desktop app → Settings → Computer Use → choose Chrome and install the ChatGPT extension. In `chrome://extensions` → the extension's Details, turn on **Allow access to file URLs**.
2. Sign in to gemini.google.com in that Chrome.
3. Python 3.11+ with `pip install -r pixelbanana/lab/requirements.txt`.
4. `python codex/install.py` → copies the skill to `~/.agents/skills/pixelbanana`.
5. In Codex: `$pixelbanana 64 wandering merchant`.

## Differences from the Claude Code skill

- Codex drives Gemini by screenshot, click and typing (no page JavaScript).
- Attaching the canvas: the extension's file upload first; if that fails, `lab/tools/clip.py` puts the canvas on the clipboard and Codex pastes it; last, Codex asks you to drag the file in.
- Downloads are imported from `~/Downloads` (or `PIXELBANANA_DOWNLOADS`).
- `pixelbanana-anim` is not ported.

Edit `codex/pixelbanana/SKILL.md` for Codex-only instructions; code changes go in `pixelbanana/lab` (shared), then re-run `install.py`.
