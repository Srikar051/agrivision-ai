
from pathlib import Path
from collections import Counter
from PIL import Image, UnidentifiedImageError
import hashlib
import csv

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "datasets" / "external" / "PlantDoc-Extracted" / "unsupported_crops"
REPORT = ROOT / "reports" / "plantdoc_ood_audit.csv"

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

if not SOURCE.exists():
    raise SystemExit(f"Dataset not found: {SOURCE}")

REPORT.parent.mkdir(parents=True, exist_ok=True)

rows = []
hashes = {}
duplicate_count = 0
invalid_count = 0

for path in sorted(SOURCE.rglob("*")):
    if not path.is_file() or path.suffix.lower() not in VALID_EXTENSIONS:
        continue

    category = path.parent.name

    try:
        content = path.read_bytes()
        digest = hashlib.sha256(content).hexdigest()

        with Image.open(path) as image:
            image.verify()

        with Image.open(path) as image:
            width, height = image.size
            image_format = image.format

        duplicate_of = hashes.get(digest, "")
        if duplicate_of:
            duplicate_count += 1
        else:
            hashes[digest] = str(path.relative_to(ROOT))

        rows.append({
            "file": str(path.relative_to(ROOT)),
            "category": category,
            "width": width,
            "height": height,
            "format": image_format,
            "sha256": digest,
            "duplicate_of": duplicate_of,
            "status": "valid"
        })

    except (OSError, ValueError, UnidentifiedImageError) as exc:
        invalid_count += 1
        rows.append({
            "file": str(path.relative_to(ROOT)),
            "category": category,
            "status": f"invalid: {exc}"
        })

with REPORT.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=[
        "file", "category", "width", "height",
        "format", "sha256", "duplicate_of", "status"
    ])
    writer.writeheader()
    writer.writerows(rows)

counts = Counter(row["category"] for row in rows if row["status"] == "valid")

print("\nPLANTDOC OOD AUDIT")
print("==================")
print("Valid images:", sum(counts.values()))
print("Invalid images:", invalid_count)
print("Duplicate images:", duplicate_count)
print("Unique categories:", len(counts))

for category, count in sorted(counts.items()):
    print(f"{category}: {count}")

print("\nReport:", REPORT)
