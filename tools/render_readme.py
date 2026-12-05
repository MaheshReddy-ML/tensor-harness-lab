"""Regenerate the README artwork with Pillow. Pass a directory of DejaVu fonts."""

import argparse
import math
import random
from itertools import pairwise
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT = 1200, 628
INK = "#edf3f2"
MUTED = "#9aabaf"
TEAL = "#62e5c2"
COPPER = "#f8bc83"
BLUE = "#9ec0fe"
RAIL = "#354b57"


def render(fonts: Path, target: Path) -> None:
    def font(size, family="Sans"):
        return ImageFont.truetype(str(fonts / f"DejaVu{family}.ttf"), size)

    rng = random.Random(32)
    base = Image.new("RGB", (WIDTH, HEIGHT), "#101a23")
    draw = ImageDraw.Draw(base)
    for y in range(HEIGHT):
        blend = y / HEIGHT
        draw.line(
            (0, y, WIDTH, y),
            fill=(int(12 + 8 * blend), int(20 + 13 * blend), int(28 + 10 * blend)),
        )
    for x in range(30, WIDTH, 24):
        for y in range(24, HEIGHT, 24):
            if rng.random() > 0.17:
                draw.point((x, y), fill="#2e4550")

    def tx(x, y, message, shade, size, family="Sans"):
        draw.text((x, y), message, font=font(size, family), fill=shade)

    draw.rounded_rectangle((24, 24, 1176, 604), radius=24, outline="#304752", width=2)
    draw.line((63, 184, 1137, 184), fill="#334b56")
    tx(65, 59, "T E N S O R   H A R N E S S   L A B", TEAL, 17, "SansMono")
    tx(62, 91, "Edit weights. Test harnesses.", INK, 54, "Sans-Bold")
    tx(65, 152, "One proposal, paired evidence, teacher-free inference.", MUTED, 19)
    tx(958, 66, "TEXT MODELS", MUTED, 17, "SansMono")
    tx(958, 94, "MLX BACKEND", BLUE, 17, "SansMono")

    paths = [
        ([(278, 374), (312, 374), (312, 282), (353, 282)], COPPER),
        ([(278, 374), (312, 374), (312, 462), (353, 462)], TEAL),
        ([(633, 282), (669, 282), (669, 374), (712, 374)], COPPER),
        ([(633, 462), (669, 462), (669, 374), (712, 374)], TEAL),
        ([(926, 374), (950, 374)], BLUE),
    ]
    for points, _ in paths:
        draw.line(points, width=3, fill=RAIL, joint="curve")

    def box(x, y, width, height, number, title, subtitle, accent):
        draw.rounded_rectangle(
            (x, y, x + width, y + height),
            radius=16,
            fill="#172630",
            outline="#3b555e",
            width=2,
        )
        draw.rounded_rectangle(
            (x + 16, y + 17, x + 51, y + 43), radius=6, fill="#233744"
        )
        tx(x + 22, y + 20, number, accent, 12, "SansMono-Bold")
        tx(x + 17, y + 55, title, INK, 23, "Sans-Bold")
        tx(x + 18, y + 91, subtitle, MUTED, 13)

    box(64, 310, 214, 128, "01", "Teacher", "Development evidence", BLUE)
    box(
        353,
        218,
        280,
        128,
        "02",
        "Weight program",
        "Bounded direct tensor edits",
        COPPER,
    )
    box(353, 398, 280, 128, "02", "Context harness", "Instructions and retention", TEAL)
    box(712, 310, 214, 128, "03", "Evidence gate", "Paired validation", TEAL)
    box(950, 310, 187, 128, "04", "Student", "Verified deployment", BLUE)
    draw.line((64, 550, 1137, 550), fill="#334b56")
    tx(65, 568, "DESIGN", BLUE, 13, "SansMono-Bold")
    tx(224, 568, "INTERVENE", COPPER, 13, "SansMono-Bold")
    tx(440, 568, "COMPARE", TEAL, 13, "SansMono-Bold")
    tx(649, 568, "PROMOTE", TEAL, 13, "SansMono-Bold")
    tx(875, 568, "INFER INDEPENDENTLY", BLUE, 13, "SansMono-Bold")

    def position(points, f):
        pairs = list(pairwise(points))
        lengths = [math.dist(a, b) for a, b in pairs]
        target = sum(lengths) * f
        for ((x, y), (xx, yy)), length in zip(pairs, lengths, strict=True):
            if target <= length:
                return (x + (xx - x) * target / length, y + (yy - y) * target / length)
            target -= length
        return points[-1]

    target.mkdir(exist_ok=True)
    base.save(target / "workflow.png", optimize=True)
    frames = []
    for i in range(52):
        frame = base.copy()
        d = ImageDraw.Draw(frame)
        for index, (points, shade) in enumerate(paths):
            p = (i / 52 + index * 0.185) % 1
            for offset, radius, color in (
                (0.10, 2, RAIL),
                (0.055, 2, "#597d84"),
                (0, 4, shade),
            ):
                x, y = position(points, max(0, p - offset))
                d.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
        frames.append(frame)
    frames[0].save(
        target / "workflow.gif",
        save_all=True,
        append_images=frames[1:],
        duration=84,
        loop=0,
        optimize=True,
        disposal=1,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("fonts", type=Path)
    render(parser.parse_args().fonts, ROOT / "assets")
