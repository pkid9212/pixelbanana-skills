"""Canvas size for the resolution Gemini returns.

Gemini returns 1024 px images on some accounts and 2048 px on others (Dec 2026: a free account returned 1024 px,
an account whose Google account label says "Google 멤버십" returned 2048 px). Check the plan before prep (SKILL.md step 2)
and pass it as --out-px.

The result cell is out_px / canvas cells: 8 px and larger stay on the grid; 4 px often drifts a little off it
(a 256-cell canvas came back at about 4.2 px per cell on a 1024 px account), so it is only a fallback; below 4 px
Gemini does not follow the grid at all. Uploaded canvases stay 2048 px (cell px = 2048 / cells).
"""
UPLOAD = 2048        # uploaded canvas size (px)
GOOD = 8             # result cell px that stayed on the grid in every test
MIN = 4              # result cell px that is still usable (often slightly off the grid)
OUT_PX = (1024, 2048)


def out_px_arg(v):
    """argparse type for --out-px."""
    v = int(v)
    if v < 256:
        raise ValueError(v)
    return v


def cell_px(cells, out_px):
    """Result cell size in px for a canvas of `cells` cells."""
    return out_px / cells


def choices(out_px, sizes=(128, 256, 512)):
    """[(cells, upload px)] usable for this result size, best first: canvases with >= 8 px result cells (smallest first),
    then those with 4-8 px result cells (fallback)."""
    good = [(c, UPLOAD // c) for c in sizes if out_px / c >= GOOD]
    weak = [(c, UPLOAD // c) for c in sizes if MIN <= out_px / c < GOOD]
    return good + weak


def first_fit(out_px, fits, sizes=(128, 256, 512)):
    """The first canvas of choices() for which fits(cells) is true, or (None, None)."""
    for cells, px in choices(out_px, sizes):
        if fits(cells):
            return cells, px
    return None, None


def warn(cells, out_px):
    """A note when the result cells will be under 8 px, else None."""
    c = out_px / cells
    if c >= GOOD:
        return None
    return (f"a {cells}-cell canvas on a {out_px} px result gives {c:g} px cells: Gemini often draws slightly off such a grid. "
            f"Check the read by eye{'' if out_px >= 2048 else ' (an account that returns 2048 px images gets 8 px cells here)'}."
            + (" 512-cell canvases are untested (4 px cells uploaded): if Gemini ignores the grid, use a smaller reference." if cells >= 512 else ""))


def check_result(image_w, out_px, cells):
    """A note when the downloaded image is not the size the canvas was planned for, else None."""
    if not out_px or image_w == out_px:
        return None
    return (f"the result is {image_w} px but the canvas was planned for {out_px} px: cells are {image_w / cells:g} px instead of "
            f"{out_px / cells:g} px. Plan the next canvases with --out-px {image_w} (the account or the model may have changed).")
