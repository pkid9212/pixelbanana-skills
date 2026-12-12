"""Put a PNG image or a text file on the system clipboard, so a browser agent can paste it into Gemini with Ctrl+V / Cmd+V.
Used when the agent can click and type but cannot upload files (Codex + Chrome extension).

  python tools/clip.py image <png>     # the canvas (pasting attaches it in Gemini's prompt box)
  python tools/clip.py text <file>     # the prompt, as one line
  python tools/clip.py check           # print what is on the clipboard now (image size or text start)

Windows: PowerShell + .NET (PNG stream and bitmap, so the pixels stay exact). macOS: osascript. Linux: xclip.
"""
import subprocess
import sys
import tempfile
from pathlib import Path

PS_IMAGE = r"""
Add-Type -AssemblyName System.Windows.Forms, System.Drawing
$p = $args[0]
$bytes = [System.IO.File]::ReadAllBytes($p)
$ms = New-Object System.IO.MemoryStream(,$bytes)
$img = [System.Drawing.Image]::FromStream($ms)
$d = New-Object System.Windows.Forms.DataObject
$d.SetData('PNG', $false, (New-Object System.IO.MemoryStream(,$bytes)))
$d.SetImage($img)
[System.Windows.Forms.Clipboard]::SetDataObject($d, $true)
"""
PS_TEXT = r"""
Add-Type -AssemblyName System.Windows.Forms
[System.Windows.Forms.Clipboard]::SetText([System.IO.File]::ReadAllText($args[0], [System.Text.Encoding]::UTF8))
"""
PS_CHECK = r"""
Add-Type -AssemblyName System.Windows.Forms
if ([System.Windows.Forms.Clipboard]::ContainsImage()) { $i = [System.Windows.Forms.Clipboard]::GetImage(); "image $($i.Width)x$($i.Height)" }
elseif ([System.Windows.Forms.Clipboard]::ContainsText()) { $t = [System.Windows.Forms.Clipboard]::GetText(); "text ($($t.Length) chars): " + $t.Substring(0, [Math]::Min(80, $t.Length)) }
else { 'empty' }
"""


def ps(script, *args):
    with tempfile.NamedTemporaryFile("w", suffix=".ps1", delete=False, encoding="utf-8-sig") as f:
        f.write(script)
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-STA", "-ExecutionPolicy", "Bypass", "-File", f.name, *args],
                           capture_output=True, text=True)
    finally:
        Path(f.name).unlink(missing_ok=True)
    if r.returncode:
        sys.exit(r.stderr or r.stdout)
    return r.stdout.strip()


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("image", "text", "check"):
        sys.exit(__doc__)
    mode = sys.argv[1]
    src = Path(sys.argv[2]).resolve() if mode != "check" else None
    if mode == "text":       # one line: a newline in Gemini's prompt box sends early
        one = " ".join(src.read_text(encoding="utf-8").split())
        tmp = Path(tempfile.gettempdir()) / "pixelbanana_prompt.txt"
        tmp.write_text(one, encoding="utf-8")
        src = tmp
    if sys.platform == "win32":
        out = ps({"image": PS_IMAGE, "text": PS_TEXT, "check": PS_CHECK}[mode], *([str(src)] if src else []))
    elif sys.platform == "darwin":
        if mode == "image":
            out = subprocess.run(["osascript", "-e", f'set the clipboard to (read (POSIX file "{src}") as «class PNGf»)'], capture_output=True, text=True).stderr
        elif mode == "text":
            out = subprocess.run(["pbcopy"], input=src.read_text(encoding="utf-8"), text=True).stderr
        else:
            out = subprocess.run(["osascript", "-e", "clipboard info"], capture_output=True, text=True).stdout
    else:
        args = {"image": ["xclip", "-selection", "clipboard", "-t", "image/png", "-i", str(src)],
                "text": ["xclip", "-selection", "clipboard", "-i", str(src)],
                "check": ["xclip", "-selection", "clipboard", "-t", "TARGETS", "-o"]}[mode]
        out = subprocess.run(args, capture_output=True, text=True).stdout
    print(out or f"clipboard: {mode} {sys.argv[2] if src else ''}".strip())


if __name__ == "__main__":
    main()
