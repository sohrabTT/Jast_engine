"""Generate C299 Chat app icon (assets/icon.ico + assets/icon.png)."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"


def lerp(a, b, t):
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))


def make_icon(size: int = 1024) -> Image.Image:
    s = size
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))

    bg = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    px = bg.load()
    c1 = (10, 14, 32)
    c2 = (24, 27, 66)
    c3 = (12, 42, 72)
    for y in range(s):
        for x in range(s):
            t = (x + y) / (2 * s)
            u = x / s
            v = y / s
            col = lerp(c1, c2, t)
            if u > 0.45:
                col = lerp(col, c3, (u - 0.45) / 0.55 * 0.75)
            if v < 0.15:
                col = lerp(col, (26, 34, 74), 0.25)
            px[x, y] = (*col, 255)

    mask = Image.new("L", (s, s), 0)
    md = ImageDraw.Draw(mask)
    md.rounded_rectangle([24, 24, s - 24, s - 24], radius=220, fill=255)
    img.paste(bg, (0, 0), mask)

    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle(
        [24, 24, s - 24, s - 24],
        radius=220,
        outline=(125, 211, 252, 70),
        width=10,
    )

    glow = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.ellipse([170, 150, 860, 840], fill=(34, 211, 238, 120))
    gd.ellipse([420, 380, 930, 890], fill=(129, 140, 248, 130))
    glow = glow.filter(ImageFilter.GaussianBlur(110))
    glow.putalpha(Image.composite(glow.getchannel("A"), Image.new("L", (s, s), 0), mask))
    img = Image.alpha_composite(img, glow)

    bubble_layer = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    bd = ImageDraw.Draw(bubble_layer)
    bx0, by0, bx1, by1 = 205, 245, 819, 705
    bd.rounded_rectangle(
        [bx0 + 10, by0 + 24, bx1 + 10, by1 + 24],
        radius=150,
        fill=(2, 6, 23, 110),
    )
    bubble_layer = bubble_layer.filter(ImageFilter.GaussianBlur(22))

    bubble = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(bubble)
    d.rounded_rectangle([bx0, by0, bx1, by1], radius=150, fill=(241, 247, 255, 255))
    d.polygon(
        [(300, 685), (295, 858), (456, 685)],
        fill=(241, 247, 255, 255),
    )
    d.rounded_rectangle([bx0, by0, bx1, by1], radius=150, fill=None, outline=(255, 255, 255, 255), width=4)

    dot_colors = [(14, 165, 233), (99, 102, 241), (168, 85, 247)]
    cy = 475
    for i, col in enumerate(dot_colors):
        cx = 365 + i * 148
        d.ellipse([cx - 44, cy - 44, cx + 44, cy + 44], fill=col)

    star = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    sd = ImageDraw.Draw(star)
    sx, sy, r1, r2 = 792, 232, 64, 22
    pts = []
    import math

    for i in range(8):
        ang = math.pi / 4 * i - math.pi / 2
        r = r1 if i % 2 == 0 else r2
        pts.append((sx + r * math.cos(ang), sy + r * math.sin(ang)))
    sd.polygon(pts, fill=(253, 224, 71, 255))

    img = Image.alpha_composite(img, bubble_layer)
    img = Image.alpha_composite(img, bubble)
    img = Image.alpha_composite(img, star)
    return img


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    big = make_icon(1024)
    big.resize((512, 512), Image.LANCZOS).save(ASSETS / "icon.png")
    big.save(ASSETS / "icon.ico", format="ICO", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    print("wrote", ASSETS / "icon.ico", "and", ASSETS / "icon.png")


if __name__ == "__main__":
    main()
