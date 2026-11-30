
import csv
import io
import math
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]

ARCHIVE = (
    ROOT / "datasets" / "external"
    / "PlantWild" / "plantwild_v2.zip"
)

MANIFEST = (
    ROOT / "reports"
    / "plantwild_v2_candidate_manifest.csv"
)

OUTPUT_DIR = ROOT / "reports" / "plantwild_review"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

COLUMNS = 5
ROWS = 5
CELL_W = 220
CELL_H = 210
IMAGE_W = 200
IMAGE_H = 155

with MANIFEST.open(
    newline="", encoding="utf-8"
) as f:
    records = list(csv.DictReader(f))

if len(records) != 300:
    raise RuntimeError(
        f"Expected 300 images, found {len(records)}"
    )

records.sort(
    key=lambda row: int(row["selection_index"])
)

font = ImageFont.load_default()

with zipfile.ZipFile(ARCHIVE) as archive:
    total_pages = math.ceil(
        len(records) / (COLUMNS * ROWS)
    )

    for page in range(total_pages):
        sheet = Image.new(
            "RGB",
            (COLUMNS * CELL_W, ROWS * CELL_H),
            "white"
        )

        draw = ImageDraw.Draw(sheet)

        start = page * COLUMNS * ROWS
        batch = records[start:start + COLUMNS * ROWS]

        for index, row in enumerate(batch):
            col = index % COLUMNS
            r = index // COLUMNS

            x = col * CELL_W
            y = r * CELL_H

            data = archive.read(row["archive_path"])

            with Image.open(io.BytesIO(data)) as img:
                img = img.convert("RGB")
                img.thumbnail((IMAGE_W, IMAGE_H))

                px = x + (CELL_W - img.width) // 2
                py = y + 5

                sheet.paste(img, (px, py))

            label = (
                f"#{row['selection_index']} "
                f"{row['category']}"
            )

            # Wrap long labels into two lines.
            words = label.split()
            lines = []
            current = ""

            for word in words:
                candidate = (
                    f"{current} {word}".strip()
                )

                if len(candidate) > 28 and current:
                    lines.append(current)
                    current = word
                else:
                    current = candidate

            if current:
                lines.append(current)

            draw.multiline_text(
                (x + 8, y + 164),
                "\n".join(lines[:3]),
                fill="black",
                font=font,
                spacing=2
            )

        output = OUTPUT_DIR / (
            f"plantwild_contact_sheet_{page + 1:02d}.jpg"
        )

        sheet.save(output, quality=90)
        print("Saved:", output)

print("\nCONTACT SHEETS COMPLETE")
print("Images reviewed:", len(records))
print("Pages created:", total_pages)
print("No original images modified.")
