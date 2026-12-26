"""Build the Tk artwork at common Windows display scales. Uses the test extra only."""

from pathlib import Path

from PIL import Image, ImageDraw


def artwork():
    sheet = Image.new("RGBA", (15 * 144, 624))
    y = 0
    for size in (48, 60, 72, 84, 96, 120, 144):
        for i, icon in enumerate(tiles()):
            sheet.paste(icon.resize((size, size), Image.Resampling.LANCZOS), (i * size, y))
        y += size
    return sheet.crop((0, 0, sheet.width, y))


def tiles():
    def tile():
        return Image.new("RGBA", (384, 384))

    bird = tile()
    pen = ImageDraw.Draw(bird)
    for color, points in (
        ("#15967c", [(3, 29), (39, 24), (93, 2), (54, 56)]),
        ("#69d5b0", [(3, 29), (93, 2), (34, 39)]),
        ("#085a51", [(34, 39), (93, 2), (43, 48), (37, 63)]),
        ("#4bbf9e", [(37, 63), (43, 48), (58, 49)]),
        ("#10a283", [(42, 44), (93, 2), (67, 62)]),
        ("#36bd99", [(42, 44), (93, 2), (56, 42)]),
    ):
        pen.polygon([(4*x, 4*y + 60) for x, y in points], color)
    yield bird

    mic = tile()
    pen = ImageDraw.Draw(mic)
    pen.rounded_rectangle((158, 106, 226, 219), 34, outline="white", width=15)
    pen.arc((129, 124, 255, 250), 0, 180, "white", 15)
    pen.line((192, 245, 192, 278), "white", 15)
    pen.rounded_rectangle((159, 272, 225, 286), 7, fill="white")
    yield mic

    sliders = tile()
    pen = ImageDraw.Draw(sliders)
    for y, x in ((150, 222), (231, 164)):
        pen.rounded_rectangle((116, y-6, 268, y+6), 6, "#425f59")
        pen.ellipse((x-23, y-23, x+23, y+23), "white", "#425f59", 12)
    yield sliders

    for top, bottom in (((10, 149, 115), (4, 108, 83)), ((14, 163, 126), (4, 120, 91)),
                        ((5, 109, 83), (4, 88, 69)), ((146, 172, 166), (129, 157, 150))):
        pill = tile()
        pen = ImageDraw.Draw(pill)
        for y in range(384):
            pen.line((0, y, 383, y), tuple(round(a+(b-a)*y/383) for a, b in zip(top, bottom)))
        mask = Image.new("L", pill.size)
        ImageDraw.Draw(mask).rounded_rectangle((0, 0, 383, 383), 190, 255)
        pill.putalpha(mask)
        yield pill

    dot = tile()
    ImageDraw.Draw(dot).ellipse((164, 164, 220, 220), "#099675")
    yield dot

    for x, color in ((120, "#899f9a"), (264, "#078364"), (120, "#c6d4d0"), (264, "#91b9ae")):
        switch = tile()
        pen = ImageDraw.Draw(switch)
        pen.rounded_rectangle((24, 96, 360, 288), 96, color)
        pen.ellipse((x-72, 120, x+72, 264), "white")
        yield switch

    for border, fill in (("#809e95", "white"), ("#08765c", "#08765c"), ("#cadbd6", "#eef5f2")):
        box = tile()
        pen = ImageDraw.Draw(box)
        pen.rounded_rectangle((110, 126, 242, 258), 28, fill, border, 10)
        if border == fill:
            pen.line([(139, 192), (165, 219), (215, 165)], "white", width=16, joint="curve")
        yield box


if __name__ == "__main__":
    artwork().save(Path(__file__).resolve().parents[1] / "client/app/windows/skydivelight.png", optimize=True)
