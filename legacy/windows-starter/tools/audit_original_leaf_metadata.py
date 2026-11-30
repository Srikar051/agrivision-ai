import json
from pathlib import Path
from collections import Counter

ROOT = (
    Path.home()
    / "Downloads"
    / "PlantVillage-Dataset-master"
    / "PlantVillage-Dataset-master"
)

LEAF_MAP_PATH = ROOT / "leaf-map.json"

DATASETS = [
    Path("dataset"),
    Path("dataset_grouped"),
]

with LEAF_MAP_PATH.open("r", encoding="utf-8") as f:
    leaf_map = json.load(f)

# Normalize metadata keys for case-insensitive matching.
normalized_map = {
    key.strip().lower(): value
    for key, value in leaf_map.items()
}

print("=" * 70)
print("CORRECTED ORIGINAL PLANTVILLAGE LEAF METADATA AUDIT")
print("=" * 70)
print("Metadata entries:", len(leaf_map))


def audit_images(root):
    matched = 0
    unmatched = 0
    examples = []
    unmatched_examples = []
    class_counts = Counter()
    leaf_counts = Counter()

    for path in root.rglob("*"):
        if not path.is_file():
            continue

        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue

        # Extract the identifier AFTER ___.
        if "___" not in path.stem:
            unmatched += 1
            continue

        image_key = path.stem.split("___", 1)[1].strip().lower()

        if image_key in normalized_map:
            matched += 1

            values = normalized_map[image_key]

            if len(examples) < 10:
                examples.append((path.name, image_key, values))

            for value in values:
                try:
                    class_name, leaf_id = value.rsplit(":::", 1)
                    class_counts[class_name] += 1
                    leaf_counts[(class_name, leaf_id)] += 1
                except (ValueError, AttributeError):
                    pass
        else:
            unmatched += 1

            if len(unmatched_examples) < 10:
                unmatched_examples.append((path.name, image_key))

    total = matched + unmatched

    print("\n" + "=" * 70)
    print("DIRECTORY:", root)
    print("=" * 70)
    print("Total images:", total)
    print("Matched:", matched)
    print("Unmatched:", unmatched)
    print("Match percentage:", round(matched / total * 100, 2) if total else 0)

    print("\nMATCHED EXAMPLES:")
    for filename, key, values in examples:
        print("Filename:", filename)
        print("Normalized key:", key)
        print("Metadata:", values)
        print()

    print("UNMATCHED EXAMPLES:")
    for filename, key in unmatched_examples:
        print(filename, "->", key)

    print("\nCLASS COUNTS:")
    for class_name, count in sorted(class_counts.items()):
        print(f"{class_name}: {count}")

    print("\nUnique class/leaf combinations:", len(leaf_counts))


audit_images(ROOT / "raw" / "color")

for dataset in DATASETS:
    audit_images(dataset)