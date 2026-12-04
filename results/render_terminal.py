"""Render captured terminal output (results/terminal/*.txt) as terminal-style PNGs.

Each .txt is the exact command line ("$ ...") followed by its stdout/stderr, captured on the
GPU host (the working-folder path is written as $W);
this script only draws it, it does not change any text.

    python results/render_terminal.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
FONT = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSansMono.ttf"
BG, FG, PROMPT, TITLE_BG = (24, 24, 27), (228, 228, 231), (110, 200, 140), (39, 39, 42)
SIZE, PAD, MAX_LINES, MAX_COLS = 15, 18, 70, 185


def render(txt: Path, out: Path) -> None:
    lines = txt.read_text().splitlines()
    if len(lines) > MAX_LINES:  # keep the head (command, setup) and the tail (results)
        keep = MAX_LINES - 1
        lines = lines[: keep // 3] + [f"... ({len(lines) - keep} lines omitted) ..."] + lines[-(keep - keep // 3):]
    lines = [ln if len(ln) <= MAX_COLS else ln[: MAX_COLS - 1] + "…" for ln in lines]
    font = ImageFont.truetype(str(FONT), SIZE)
    cw = font.getbbox("M")[2]
    lh = int(SIZE * 1.45)
    bar = 30
    w = PAD * 2 + cw * max(len(ln) for ln in lines)
    h = bar + PAD * 2 + lh * len(lines)
    img = Image.new("RGB", (max(w, 640), h), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, img.width, bar], fill=TITLE_BG)
    for i, c in enumerate([(237, 106, 94), (245, 191, 79), (98, 197, 84)]):
        d.ellipse([12 + i * 20, 9, 24 + i * 20, 21], fill=c)
    d.text((80, 7), f"gpu2 — {txt.stem}", font=ImageFont.truetype(str(FONT), 13), fill=(161, 161, 170))
    y = bar + PAD
    for ln in lines:
        d.text((PAD, y), ln, font=font, fill=PROMPT if ln.startswith("$ ") else FG)
        y += lh
    img.save(out, optimize=True)


def main() -> None:
    src, dst = HERE / "terminal", HERE / "screenshots"
    dst.mkdir(exist_ok=True)
    for txt in sorted(src.glob("*.txt")):
        render(txt, dst / f"{txt.stem}.png")
        print("wrote", dst / f"{txt.stem}.png")


if __name__ == "__main__":
    main()
