"""Install the pixelbanana skill for Codex (ChatGPT desktop app / Codex CLI): ~/.agents/skills/pixelbanana

  python codex/install.py            # copy SKILL.md (Codex version) + pixelbanana/lab (no Test outputs, no caches)
  python codex/install.py --dest <skills folder>   # e.g. <repo>/.agents/skills for one project

Re-run it after changing the code; earlier run outputs in the installed lab/Test are kept.
"""
import argparse
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAB = HERE.parent / "pixelbanana" / "lab"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dest", default=str(Path.home() / ".agents" / "skills"))
    a = p.parse_args()
    dst = Path(a.dest).expanduser() / "pixelbanana"
    (dst / "lab").mkdir(parents=True, exist_ok=True)
    shutil.copy2(HERE / "pixelbanana" / "SKILL.md", dst / "SKILL.md")
    n = 0
    for f in LAB.rglob("*"):
        rel = f.relative_to(LAB)
        if f.is_dir() or {"Test", "__pycache__"} & set(rel.parts) or f.suffix == ".pyc":
            continue
        (dst / "lab" / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dst / "lab" / rel)
        n += 1
    print(f"installed: {dst}  (SKILL.md + {n} lab files)")


if __name__ == "__main__":
    main()
