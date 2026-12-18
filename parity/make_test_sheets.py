"""Dev-only: build labelled image-sheet fixtures (2x2 / 1x4 / 4x1, shuffled order, margins,
grid lines, text labels on an opaque background) from per-view RGBA PNGs."""
import os, sys
from PIL import Image, ImageDraw, ImageFont, ImageOps

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
views = {v: Image.open(os.path.join(src, f"{v}.png")).convert("RGBA") for v in ["front", "left", "back"]}
views["right"] = ImageOps.mirror(views["left"])            # synthetic: mirrored left (symmetric figure)
for k, im in views.items():
    im.save(os.path.join(out, f"view_{k}.png"))
try:
    font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 44)
except Exception:
    font = ImageFont.load_default()

def cell(name, label, size=640, bg=(236, 238, 240)):
    c = Image.new("RGB", (size, size), bg)
    im = views[name]
    s = 0.78 * size / max(im.size)
    im = im.resize((int(im.width * s), int(im.height * s)), Image.LANCZOS)
    c.paste(im, ((size - im.width) // 2, int(size * 0.17)), im)
    d = ImageDraw.Draw(c)
    d.text((24, 18), label, fill=(30, 30, 30), font=font)
    d.rectangle([0, 0, size - 1, size - 1], outline=(150, 150, 150), width=3)
    return c

def sheet(order, labels, rows, cols, fname):
    cells = [cell(n, l) for n, l in zip(order, labels)]
    W, H = cells[0].size
    s = Image.new("RGB", (W * cols, H * rows), (236, 238, 240))
    for i, c in enumerate(cells):
        s.paste(c, ((i % cols) * W, (i // cols) * H))
    s.save(os.path.join(out, fname))
    print(fname, s.size, list(zip(order, labels)))

sheet(["back", "front", "right", "left"], ["BACK", "FRONT VIEW", "Right", "Left side"], 2, 2, "sheet_2x2_labeled.png")
sheet(["front", "left", "back", "right"], ["", "", "", ""], 1, 4, "sheet_1x4_unlabeled.png")
sheet(["left", "back", "front", "right"], ["LEFT", "BACK", "FRONT", "RIGHT"], 4, 1, "sheet_4x1_labeled.png")
