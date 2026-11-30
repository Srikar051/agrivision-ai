
import csv
import io
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "datasets/external/PlantWild/plantwild_v2.zip"
MANIFEST = ROOT / "reports/plantwild_v2_candidate_manifest.csv"
OUTPUT = ROOT / "reports/plantwild_review/duplicate_pair_review.jpg"

PAIRS = [(53, 55), (85, 87), (111, 117)]

with MANIFEST.open(newline="", encoding="utf-8") as f:
    records = {
        int(row["selection_index"]): row
        for row in csv.DictReader(f)
    }

cell_w, cell_h = 450, 350
sheet = Image.new("RGB", (cell_w * 2, cell_h * 3), "white")
draw = ImageDraw.Draw(sheet)
font = ImageFont.load_default()

with zipfile.ZipFile(ARCHIVE) as archive:
    for row_index, pair in enumerate(PAIRS):
        for col_index, image_id in enumerate(pair):
            record = records[image_id]
            data = archive.read(record["archive_path"])

            with Image.open(io.BytesIO(data)) as image:
                image = ImageOps.exif_transpose(image)
                image = image.convert("RGB")
                image.thumbnail((420, 290))

                x = col_index * cell_w
                y = row_index * cell_h

                px = x + (cell_w - image.width) // 2
                py = y + 8

                sheet.paste(image, (px, py))

            label = f"#{image_id}: {record['category']}"
            draw.text(
                (x + 12, y + 310),
                label,
                fill="black",
                font=font,
            )

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
sheet.save(OUTPUT, quality=95)

print("Saved:", OUTPUT)
print("Pairs reviewed:", len(PAIRS))
print("No dataset files modified.")
