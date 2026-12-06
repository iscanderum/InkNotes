"""Staff crop on top, Verovio rendering of the transcription below. Local only."""

from __future__ import annotations

import io
import os
from pathlib import Path

import verovio
from PIL import Image, ImageDraw
from resvg_py import svg_to_bytes
from zeus.musicxml.lmx_to_musicxml import LmxDecodingError, lmx_to_musicxml

SRC = Path(r"D:\InkNotes-data\eval\philharmonic-heldout")
NAMES = ("p1-s1.png", "p1-s2.png", "p1-s3.png", "p1-s4.png")
DEST = Path(r"D:\InkNotes-data\eval\philharmonic_demo.png")


def render_musicxml(xml: str) -> Image.Image | None:
    toolkit = verovio.toolkit(False)
    data = Path(verovio.__file__).resolve().parent / "data"
    if data.is_dir():
        toolkit.setResourcePath(str(data))
    toolkit.setOptions(
        {
            "pageWidth": 2400,
            "pageHeight": 700,
            "adjustPageHeight": True,
            "scale": 40,
            "footer": "none",
            "header": "none",
            "breaks": "none",
        }
    )
    if not toolkit.loadData(xml):
        return None
    svg = toolkit.renderToSVG(1)
    if not svg:
        return None
    image = Image.open(io.BytesIO(svg_to_bytes(svg)))
    if image.mode == "RGBA":
        background = Image.new("RGB", image.size, "white")
        background.paste(image, mask=image.getchannel("A"))
        return background
    return image.convert("RGB")


def row_image(staff: Image.Image, notation: Image.Image | None, caption: str) -> Image.Image:
    width = 1400
    staff = staff.convert("RGB")
    scale = width / staff.width
    staff = staff.resize((width, max(1, int(staff.height * scale))), Image.Resampling.LANCZOS)
    if notation is None:
        notation = Image.new("RGB", (width, 80), "white")
        draw = ImageDraw.Draw(notation)
        draw.text((8, 8), caption[:180], fill="black")
    else:
        scale = width / notation.width
        notation = notation.resize((width, max(1, int(notation.height * scale))), Image.Resampling.LANCZOS)
    gap = 8
    canvas = Image.new("RGB", (width, staff.height + gap + notation.height + 28), "white")
    draw = ImageDraw.Draw(canvas)
    canvas.paste(staff, (0, 0))
    canvas.paste(notation, (0, staff.height + gap))
    draw.text((8, staff.height + gap + notation.height + 4), caption, fill=(40, 40, 40))
    return canvas


def main():
    rows = []
    for name in NAMES:
        image = Image.open(SRC / name)
        lmx = (SRC / name).with_suffix(".lmx").read_text(encoding="utf-8").strip()
        rendered = None
        caption = os.environ.get("INKNOTES_DEMO_CAPTION", "HanNoReE v1.0.0")
        note = caption
        try:
            xml = lmx_to_musicxml(lmx)
            rendered = render_musicxml(xml)
            if rendered is None:
                note = caption + ", Verovio не открыл MusicXML"
        except LmxDecodingError:
            note = caption + ", LMX не собрался в MusicXML"
        rows.append(row_image(image, rendered, note))
    width = max(row.width for row in rows)
    height = sum(row.height for row in rows) + 16 * (len(rows) + 1)
    page = Image.new("RGB", (width, height), (245, 245, 245))
    y = 16
    for row in rows:
        page.paste(row, (0, y))
        y += row.height + 16
    DEST.parent.mkdir(parents=True, exist_ok=True)
    page.save(DEST)
    print(DEST, page.size, flush=True)


if __name__ == "__main__":
    main()
