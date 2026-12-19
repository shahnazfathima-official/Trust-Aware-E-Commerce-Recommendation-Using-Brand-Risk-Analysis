# Build a contact sheet of the first near-duplicate image pairs for manual review.
import pandas as pd
from PIL import Image, ImageDraw
from pathlib import Path

pairs = pd.read_csv(r"review-authenticity/reports/stage3a_near_duplicate_pairs.csv").head(5)
small = Path(r"review-authenticity/data/raw/amazon/images/small")
cell = 180
pad = 28
W = 2 * cell + pad * 2
H = len(pairs) * (cell + pad) + pad
sheet = Image.new("RGB", (W, H), "white")
draw = ImageDraw.Draw(sheet)
for i, r in pairs.iterrows():
    y = pad + i * (cell + pad)
    for j, iid in enumerate([r["image_id_1"], r["image_id_2"]]):
        try:
            im = Image.open(small / f"{iid}.jpg").convert("RGB")
            im.thumbnail((cell, cell))
            x = pad + j * (cell + pad)
            sheet.paste(im, (x, y))
        except Exception as e:  # noqa: BLE001
            print("missing", iid, e)
    label = "pair {}: hamming={}".format(i + 1, r["hamming_distance"])
    draw.text((pad, y + cell + 2), label, fill="black")
out = Path(r"review-authenticity/reports/stage3_near_duplicate_pairs_sample.png")
sheet.save(out)
print("wrote", out, sheet.size)
