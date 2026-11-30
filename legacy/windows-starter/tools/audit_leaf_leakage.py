from pathlib import Path
from collections import defaultdict

ROOT = Path("dataset")
SPLITS = ("train", "val")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

leaf_groups = {
    "train": defaultdict(list),
    "val": defaultdict(list),
}

for split in SPLITS:
    for path in (ROOT / split).rglob("*"):
        if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
            continue

        # PlantVillage-style filenames contain a UUID___leaf identifier.
        parts = path.stem.split("___", 1)
        if len(parts) == 2:
            leaf_id = parts[1].strip()
            leaf_groups[split][leaf_id].append(str(path))

common_ids = (
    set(leaf_groups["train"]) &
    set(leaf_groups["val"])
)

print("\nAGRIVISION AI - LEAF GROUP LEAKAGE AUDIT")
print("=" * 65)
print("Train leaf identifiers:", len(leaf_groups["train"]))
print("Validation leaf identifiers:", len(leaf_groups["val"]))
print("Identifiers appearing in both:", len(common_ids))

for leaf_id in sorted(common_ids):
    print(f"\nLEAF: {leaf_id}")
    for path in leaf_groups["train"][leaf_id]:
        print("TRAIN:", path)
    for path in leaf_groups["val"][leaf_id]:
        print("VAL:  ", path)

Path("reports").mkdir(exist_ok=True)
with open("reports/leaf_group_leakage_audit.txt", "w", encoding="utf-8") as f:
    f.write(f"Shared leaf identifiers: {len(common_ids)}\n")
    for leaf_id in sorted(common_ids):
        f.write(f"\n{leaf_id}\n")
        for path in leaf_groups["train"][leaf_id]:
            f.write(f"TRAIN: {path}\n")
        for path in leaf_groups["val"][leaf_id]:
            f.write(f"VAL: {path}\n")

print("\nReport saved: reports/leaf_group_leakage_audit.txt")
