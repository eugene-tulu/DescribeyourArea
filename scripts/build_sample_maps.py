"""Generate cartographic land-cover illustrations for the three sample packs.

These are representative maps, not survey tiles: proportions mirror the
sample's reported land-cover mix and the boundary silhouette is illustrative.
Run: python scripts/build_sample_maps.py
"""
from __future__ import annotations

import math
import pathlib
import random

from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "client" / "public" / "samples"
OUT.mkdir(parents=True, exist_ok=True)

W, H = 1200, 760
S = 2

PAPER = (244, 240, 230)
INK = (26, 33, 29)
MOSS = (30, 74, 49)
DEEP = (23, 59, 38)
CREAM = (250, 247, 238)

PALETTES = {
    "Trees": [(47, 93, 58), (58, 107, 66), (36, 75, 49), (70, 112, 74)],
    "Rangeland": [(190, 180, 128), (201, 190, 142), (167, 164, 111), (211, 199, 154)],
    "Crops": [(200, 154, 78), (185, 133, 61), (214, 171, 96)],
    "Built Area": [(155, 122, 99), (123, 103, 92), (178, 148, 124)],
    "Water": [(92, 127, 140), (70, 107, 120)],
    "Flooded Vegetation": [(123, 154, 140), (104, 137, 124)],
    "Bare Ground": [(214, 199, 168), (225, 211, 180)],
}

SAMPLES = [
    {
        "id": "greater-mara",
        "name": "GREATER MARA · KENYA",
        "seed": 11,
        "shape": (430, 225, 0.10, 0.20, 0.4),
        "classes": {"Rangeland": 80.3, "Trees": 12.1, "Built Area": 4.0, "Crops": 3.6},
        "bands": "riverine",
        "coords": "1°15′S – 1°45′S   34°51′E – 35°21′E",
    },
    {
        "id": "eastern-cape",
        "name": "KWA NOJOLI · EASTERN CAPE",
        "seed": 23,
        "shape": (280, 230, 0.055, 0.06, 0.9),
        "classes": {"Rangeland": 52.5, "Trees": 32.0, "Built Area": 9.1, "Crops": 5.8, "Water": 0.5},
        "bands": "mosaic",
        "coords": "32°45′S   25°35′E",
    },
    {
        "id": "xingu",
        "name": "XINGU BASIN · PARÁ, BRAZIL",
        "seed": 37,
        "shape": (470, 260, 0.12, 0.09, 0.6),
        "classes": {"Trees": 78.4, "Rangeland": 12.2, "Crops": 6.1, "Water": 2.1, "Flooded Vegetation": 1.2},
        "bands": "frontier",
        "coords": "10°54′S – 12°48′S   52°24′E – 54°12′W",
    },
]


def font(size: int, bold: bool = False, mono: bool = False):
    if mono:
        name = "DejaVuSansMono-Bold.ttf" if bold else "DejaVuSansMono.ttf"
    else:
        name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{name}", size * S)


def make_boundary(rng: random.Random, shape):
    rx, ry, wobble, freq, boxiness = shape
    cx, cy = W * 0.5, H * 0.52
    pts = []
    phases = [rng.uniform(0, 6.28) for _ in range(4)]
    for i in range(140):
        t = 2 * math.pi * i / 140
        r = 1.0
        # rounded-rectangle bias gives a survey-boundary feel
        sx = math.copysign(abs(math.cos(t)) ** (1 - boxiness * 0.55), math.cos(t))
        sy = math.copysign(abs(math.sin(t)) ** (1 - boxiness * 0.55), math.sin(t))
        jitter = (wobble * math.sin(t * 3 + phases[0]) + wobble * 0.55 * math.sin(t * 5 + phases[1])
                  + wobble * 0.32 * math.sin(t * 8 + phases[2]))
        x = cx + (sx * rx + jitter * rx) * (1 + 0.55 * math.sin(phase_dummy := 0) * 0)
        y = cy + (sy * ry + jitter * ry * 0.9)
        x += rx * 0.06 * math.sin(t * 4 + phases[3])
        y += ry * 0.05 * math.cos(t * 3 + phases[3])
        pts.append((x * S, y * S))
    return pts


def point_in_poly(x, y, poly):
    inside = False
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-9) + xi):
            inside = not inside
        j = i
    return inside


def blob(draw, x, y, rx, ry, color, rng):
    angle = rng.uniform(0, math.pi)
    pts = []
    for k in range(14):
        a = 2 * math.pi * k / 14
        wob = 1 + 0.22 * math.sin(a * 3 + rng.uniform(0, 0.5)) + 0.12 * math.sin(a * 5)
        px, py = math.cos(a) * rx * wob, math.sin(a) * ry * wob
        pts.append((x + px * math.cos(angle) - py * math.sin(angle), y + px * math.sin(angle) + py * math.cos(angle)))
    draw.polygon(pts, fill=color)


def build(sample: dict):
    rng = random.Random(sample["seed"])
    img = Image.new("RGB", (W * S, H * S), PAPER)
    draw = ImageDraw.Draw(img, "RGBA")

    # Paper grid + soft contour bands outside the boundary.
    step = 60 * S
    for x in range(0, W * S, step):
        draw.line([(x, 0), (x, H * S)], fill=(26, 33, 29, 14), width=S)
    for y in range(0, H * S, step):
        draw.line([(0, y), (W * S, y)], fill=(26, 33, 29, 14), width=S)
    for k in range(12):
        yy = (70 + k * 58) * S
        points = []
        for x in range(0, W * S + 20 * S, 12 * S):
            wob = math.sin(x / (140 * S) + k * 0.7) * 18 * S + math.sin(x / (63 * S) + k) * 6 * S
            points.append((x, yy + wob))
        draw.line(points, fill=(30, 74, 49, 22), width=S)

    poly = make_boundary(rng, sample["shape"])

    # Drop shadow.
    shadow = Image.new("RGBA", img.size, (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow)
    sd.polygon([(x + 14 * S, y + 20 * S) for x, y in poly], fill=(24, 33, 27, 70))
    shadow = shadow.filter(ImageFilter.GaussianBlur(16 * S))
    img = Image.alpha_composite(img.convert("RGBA"), shadow).convert("RGB")
    draw = ImageDraw.Draw(img, "RGBA")

    # Mask + base land-cover fill.
    mask = Image.new("L", img.size, 0)
    ImageDraw.Draw(mask).polygon(poly, fill=255)
    bbox = (min(x for x, _ in poly), min(y for _, y in poly), max(x for x, _ in poly), max(y for _, y in poly))
    classes: dict[str, float] = sample["classes"]
    dominant = max(classes, key=classes.get)
    inner = Image.new("RGBA", img.size, (0, 0, 0, 0))
    idraw = ImageDraw.Draw(inner, "RGBA")
    idraw.rectangle(bbox, fill=PALETTES[dominant][0] + (255,))

    def random_inside():
        while True:
            x = rng.uniform(bbox[0], bbox[2]); y = rng.uniform(bbox[1], bbox[3])
            if point_in_poly(x, y, poly):
                return x, y

    # Class patches: count and size weighted by share, with a special spatial story.
    bw, bh = bbox[2] - bbox[0], bbox[3] - bbox[1]
    total_rx = math.sqrt(bw * bh)
    # Broad tonal variation inside the dominant class so it does not read as a flat fill.
    for _ in range(34):
        x, y = random_inside()
        blob(idraw, x, y, total_rx * rng.uniform(0.06, 0.17), total_rx * rng.uniform(0.05, 0.13),
             rng.choice(PALETTES[dominant]) + (rng.randint(40, 80),), rng)
    for name, pct in classes.items():
        if name == dominant:
            continue
        share = pct / 100.0
        palette = PALETTES.get(name, [(120, 120, 120)])
        count = max(4, int(share * 42))
        base_size = total_rx * (0.055 + share * 0.15)
        for _ in range(count):
            x, y = random_inside()
            # Xingu frontier: clearings crowd the east/south edge; Mara: trees follow channels.
            if sample["bands"] == "frontier" and name != "Water":
                if rng.random() < 0.72:
                    x = bbox[2] - abs(rng.gauss(0, bw * 0.16))
                    y = rng.uniform(bbox[1], bbox[3]) if rng.random() < 0.5 else bbox[3] - abs(rng.gauss(0, bh * 0.18))
            if sample["bands"] == "mosaic" and name == "Built Area" and rng.random() < 0.65:
                x = bbox[0] + bw * rng.uniform(0.35, 0.72); y = bbox[1] + bh * rng.uniform(0.35, 0.72)
            rx = base_size * rng.uniform(0.45, 1.25)
            ry = base_size * rng.uniform(0.38, 1.0)
            color = rng.choice(palette)
            blob(idraw, x, y, rx, ry, color + (rng.randint(205, 245),), rng)

    if sample["bands"] == "riverine":
        # Tree bands along two winding channels.
        for offset in (-0.22, 0.16):
            path = []
            for k in range(70):
                t = k / 69
                x = bbox[0] + bw * (0.04 + 0.92 * t)
                y = bbox[1] + bh * (0.5 + offset) + math.sin(t * 7.5 + offset * 9) * bh * 0.11 + math.sin(t * 17) * bh * 0.025
                path.append((x, y))
            for k in range(len(path) - 1):
                x, y = path[k]
                for _ in range(3):
                    blob(idraw, x + rng.gauss(0, 9 * S), y + rng.gauss(0, 7 * S), rng.uniform(14, 34) * S, rng.uniform(10, 26) * S,
                         rng.choice(PALETTES["Trees"]) + (225,), rng)
    if sample["bands"] == "frontier":
        # Main river corridor.
        path = []
        for k in range(60):
            t = k / 59
            x = bbox[0] + bw * (0.08 + 0.84 * t)
            y = bbox[1] + bh * (0.36 + 0.28 * t + 0.09 * math.sin(t * 8))
            path.append((x, y))
        for x, y in path:
            blob(idraw, x, y, rng.uniform(9, 18) * S, rng.uniform(4, 9) * S, rng.choice(PALETTES["Water"]) + (230,), rng)
    if sample["bands"] == "mosaic":
        # A small stream and wetland pocket.
        for k in range(24):
            t = k / 23
            x = bbox[0] + bw * (0.15 + 0.7 * t)
            y = bbox[1] + bh * (0.72 - 0.22 * t + 0.08 * math.sin(t * 9))
            blob(idraw, x, y, rng.uniform(6, 12) * S, rng.uniform(3, 6) * S, rng.choice(PALETTES["Water"]) + (210,), rng)

    inner = inner.filter(ImageFilter.GaussianBlur(0.7 * S))
    idraw = ImageDraw.Draw(inner, "RGBA")
    # Grain and contour texture within the boundary.
    for _ in range(900):
        x = rng.uniform(bbox[0], bbox[2]); y = rng.uniform(bbox[1], bbox[3])
        if point_in_poly(x, y, poly):
            v = rng.choice([(255, 255, 255, 7), (15, 30, 20, 7), (255, 250, 235, 6)])
            r = rng.uniform(0.8, 2.2) * S
            idraw.ellipse([x - r, y - r, x + r, y + r], fill=v)
    for k in range(9):
        pts = []
        for i in range(80):
            t = i / 79
            x = bbox[0] + bw * t
            y = bbox[1] + bh * ((k + 1) / 10) + math.sin(t * 9 + k * 1.3) * bh * 0.04 + math.sin(t * 21 + k) * bh * 0.018
            pts.append((x, y))
        idraw.line(pts, fill=(20, 30, 24, 26), width=int(1.2 * S))

    img.paste(inner.convert("RGB"), (0, 0), mask)
    draw = ImageDraw.Draw(img, "RGBA")

    # Boundary halo + cream line.
    draw.line(poly + [poly[0]], fill=DEEP + (215,), width=9 * S, joint="curve")
    draw.line(poly + [poly[0]], fill=CREAM + (255,), width=3 * S, joint="curve")

    # Coordinate ticks / labels.
    draw.text((34 * S, 26 * S), sample["name"], font=font(15, bold=True, mono=True), fill=(26, 33, 29, 225))
    draw.text((34 * S, 49 * S), sample["coords"], font=font(11, mono=True), fill=(26, 33, 29, 150))
    draw.line([(34 * S, 74 * S), ((34 + 76) * S, 74 * S)], fill=MOSS + (160,), width=2 * S)
    # Corner registration ticks.
    for cx, cy, sx, sy in [
        (70 * S, 110 * S, 1, 1), ((W - 70) * S, 110 * S, -1, 1),
        (70 * S, (H - 74) * S, 1, -1), ((W - 70) * S, (H - 74) * S, -1, -1),
    ]:
        draw.line([(cx, cy), (cx + sx * 18 * S, cy)], fill=(26, 33, 29, 90), width=S)
        draw.line([(cx, cy), (cx, cy + sy * 18 * S)], fill=(26, 33, 29, 90), width=S)

    # Legend card bottom-left.
    lx, ly = 34 * S, (H - 244) * S
    lw, lh = 236 * S, (166 if len(classes) <= 5 else 186) * S
    draw.rounded_rectangle([lx, ly, lx + lw, ly + lh], radius=12 * S, fill=(252, 250, 244, 238), outline=(216, 208, 190, 255), width=S)
    draw.text((lx + 16 * S, ly + 12 * S), "LAND COVER · REPRESENTATIVE", font=font(9, bold=True, mono=True), fill=(90, 101, 95, 255))
    yy = ly + 34 * S
    for name, pct in classes.items():
        color = PALETTES.get(name, [(120, 120, 120)])[0]
        draw.rounded_rectangle([lx + 16 * S, yy + 2 * S, lx + 28 * S, yy + 14 * S], radius=3 * S, fill=color + (255,))
        draw.text((lx + 36 * S, yy), name, font=font(10), fill=(26, 33, 29, 230))
        draw.text((lx + lw - 56 * S, yy), f"{pct:.1f}%", font=font(10, mono=True), fill=(62, 72, 67, 230))
        yy += 22 * S

    # Scale bar bottom-right.
    bx, by = (W - 262) * S, (H - 52) * S
    draw.line([(bx, by), (bx + 180 * S, by)], fill=(26, 33, 29, 200), width=3 * S)
    for i in range(4):
        draw.line([(bx + i * 60 * S, by - 5 * S), (bx + i * 60 * S, by + 5 * S)], fill=(26, 33, 29, 200), width=2 * S)
    draw.text((bx, by - 22 * S), "0          20          40 km", font=font(9, mono=True), fill=(26, 33, 29, 170))

    final = img.resize((W, H), Image.Resampling.LANCZOS)
    webp_path = OUT / f"{sample['id']}-map.webp"
    final.save(webp_path, quality=90, method=6)
    print("wrote", webp_path.name, webp_path.stat().st_size)


if __name__ == "__main__":
    for sample in SAMPLES:
        build(sample)
