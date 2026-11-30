import json
from pathlib import Path
from collections import Counter, defaultdict

ROOT = (
    Path.home()
    / "Downloads"
    / "PlantVillage-Dataset-master"
    / "PlantVillage-Dataset-master"
)

MAP_PATH = ROOT / "leaf-map.json"
DATASET = Path("dataset")

with MAP_PATH.open("r", encoding="utf-8") as f:
    raw_map = json.load(f)

leaf_map = {
    key.strip().lower(): value
    for key, value in raw_map.items()
}

splits = {
    "train": DATASET / "train",
    "val": DATASET / "val",
}

def metadata_for_image(path):
    if "___" not in path.stem:
        return None

    key = path.stem.split("___", 1)[1].strip().lower()
    return leaf_map.get(key)


def get_images(folder):
    return [
        p for p in folder.rglob("*")
        if p.is_file()
        and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    ]


split_groups = defaultdict(set)
split_stats = {}

print("=" * 72)
print("ORIGINAL PHYSICAL-LEAF SPLIT VERIFICATION")
print("=" * 72)

for split_name, split_path in splits.items():
    images = get_images(split_path)

    matched = 0
    unmatched = 0
    multiple_metadata = 0
    class_mismatches = []
    malformed = 0

    metadata_class_counts = Counter()
    image_folder_counts = Counter()
    groups = set()

    for path in images:
        folder_class = path.parent.name
        image_folder_counts[folder_class] += 1

        values = metadata_for_image(path)

        if not values:
            unmatched += 1
            continue

        matched += 1

        if len(values) != 1:
            multiple_metadata += 1

        for value in values:
            try:
                metadata_class, leaf_id = value.rsplit(":::", 1)
                leaf_id = str(float(leaf_id))

                metadata_class_counts[metadata_class] += 1

                # Retain the metadata class in the group key.
                groups.add((metadata_class, leaf_id))

                expected_folder = (
                    metadata_class
                    .replace("___", "_")
                    .replace(" ", "_")
                    .replace("(", "")
                    .replace(")", "")
                    .lower()
                )

                actual_folder = (
                    folder_class
                    .replace(" ", "_")
                    .replace("(", "")
                    .replace(")", "")
                    .lower()
                )

                # Report for manual review; naming conventions may differ.
                if expected_folder != actual_folder:
                    if len(class_mismatches) < 20:
                        class_mismatches.append(
                            (path.name, folder_class, metadata_class)
                        )

            except (ValueError, TypeError):
                malformed += 1

    split_groups[split_name] = groups

    split_stats[split_name] = {
        "total": len(images),
        "matched": matched,
        "unmatched": unmatched,
        "groups": len(groups),
    }

    print(f"\n{split_name.upper()}")
    print("-" * 45)
    print("Total images:", len(images))
    print("Matched images:", matched)
    print("Unmatched images:", unmatched)
    print("Images with multiple metadata values:", multiple_metadata)
    print("Malformed metadata values:", malformed)
    print("Unique metadata class/leaf groups:", len(groups))

    print("\nImage folder counts:")
    for name, count in sorted(image_folder_counts.items()):
        print(f"  {name}: {count}")

    print("\nMetadata class counts:")
    for name, count in sorted(metadata_class_counts.items()):
        print(f"  {name}: {count}")

    print("\nFirst class-name differences (manual review):")
    for filename, folder, metadata_class in class_mismatches:
        print(f"  {filename}")
        print(f"    Folder:   {folder}")
        print(f"    Metadata: {metadata_class}")

train_groups = split_groups["train"]
val_groups = split_groups["val"]

shared_groups = train_groups & val_groups

print("\n" + "=" * 72)
print("CROSS-SPLIT PHYSICAL-LEAF RESULTS")
print("=" * 72)
print("Train metadata groups:", len(train_groups))
print("Validation metadata groups:", len(val_groups))
print("Shared class/leaf groups:", len(shared_groups))

if shared_groups:
    print("\nFirst 30 shared groups:")
    for item in sorted(shared_groups)[:30]:
        print(item)

print("\nAUDIT COMPLETE")
print("No files or model checkpoints were modified.")