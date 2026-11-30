from pathlib import Path
from collections import defaultdict
import hashlib

ROOT = Path("dataset")
SPLITS = ("train", "val")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

print("\nAGRIVISION AI - EXACT DUPLICATE AUDIT")
print("=" * 60)

if not all((ROOT / split).is_dir() for split in SPLITS):
    raise SystemExit("ERROR: dataset/train or dataset/val is missing.")

hashes = {
    "train": defaultdict(list),
    "val": defaultdict(list),
}

for split in SPLITS:
    print(f"\nScanning {split}...")
    files = [
        p for p in (ROOT / split).rglob("*")
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    ]

    for index, path in enumerate(files, start=1):
        try:
            file_hash = sha256_file(path)
            hashes[split][file_hash].append(path)
        except OSError as exc:
            print(f"Could not read {path}: {exc}")

    print(f"Images scanned: {len(files)}")

train_hashes = set(hashes["train"])
val_hashes = set(hashes["val"])
common_hashes = train_hashes & val_hashes

report_lines = [
    "AGRIVISION AI - EXACT DUPLICATE AUDIT",
    "=" * 60,
    f"Unique train hashes: {len(train_hashes)}",
    f"Unique validation hashes: {len(val_hashes)}",
    f"Matching hashes across splits: {len(common_hashes)}",
]

if common_hashes:
    report_lines.append("\nCROSS-SPLIT DUPLICATES:")
    for digest in sorted(common_hashes):
        report_lines.append(f"\nSHA256: {digest}")
        for path in hashes["train"][digest]:
            report_lines.append(f"TRAIN: {path}")
        for path in hashes["val"][digest]:
            report_lines.append(f"VAL:   {path}")

report_lines.append("\nAUDIT INTERPRETATION:")
if common_hashes:
    report_lines.append(
        "Exact duplicate content exists across train and validation."
    )
else:
    report_lines.append(
        "No exact duplicate content detected across train and validation."
    )

report_dir = Path("reports")
report_dir.mkdir(exist_ok=True)
report_path = report_dir / "exact_duplicate_audit.txt"
report_path.write_text("\n".join(report_lines), encoding="utf-8")

print("\n" + "\n".join(report_lines))
print(f"\nReport saved to: {report_path}")
