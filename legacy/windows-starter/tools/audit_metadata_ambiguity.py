import json
from pathlib import Path
from collections import Counter

ROOT = (
    Path.home()
    / "Downloads"
    / "PlantVillage-Dataset-master"
    / "PlantVillage-Dataset-master"
)

RAW = ROOT / "raw" / "color"
MAP_PATH = ROOT / "leaf-map.json"

with MAP_PATH.open("r", encoding="utf-8") as f:
    leaf_map = json.load(f)

normalized_map = {
    key.strip().lower(): values
    for key, values in leaf_map.items()
}


def normalize_class(name):
    return name.replace("_", " ").strip().lower()


# Index original images by UUID and record their true source class.
uuid_index = {}

for path in RAW.rglob("*"):
    if not path.is_file():
        continue

    if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
        continue

    uuid = path.stem.split("___", 1)[0].lower()
    uuid_index[uuid] = path.parent.name


print("Original raw images indexed:", len(uuid_index))

for split in ("train", "val"):
    folder = Path("dataset") / split

    print("\n" + "=" * 65)
    print("SPLIT:", split.upper())
    print("=" * 65)

    stats = Counter()
    ambiguous_examples = []
    source_mismatch_examples = []
    unmatched_examples = []

    for path in folder.rglob("*"):
        if not path.is_file():
            continue

        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue

        stats["total"] += 1

        uuid = path.stem.split("___", 1)[0].lower()
        folder_class = path.parent.name

        original_class = uuid_index.get(uuid)

        if original_class:
            stats["uuid_found"] += 1

            if normalize_class(original_class) != normalize_class(folder_class):
                stats["source_folder_mismatch"] += 1

                if len(source_mismatch_examples) < 10:
                    source_mismatch_examples.append(
                        (path.name, folder_class, original_class)
                    )
        else:
            stats["uuid_not_found"] += 1

        if "___" not in path.stem:
            stats["no_metadata_key"] += 1
            continue

        key = path.stem.split("___", 1)[1].strip().lower()
        values = normalized_map.get(key)

        if not values:
            stats["metadata_key_not_found"] += 1
            if len(unmatched_examples) < 10:
                unmatched_examples.append(path.name)
            continue

        stats["metadata_key_found"] += 1

        if len(values) > 1:
            stats["multiple_metadata_values"] += 1

            if len(ambiguous_examples) < 15:
                ambiguous_examples.append((path.name, folder_class, values))

    for key, value in sorted(stats.items()):
        print(f"{key}: {value}")

    print("\nAMBIGUOUS METADATA EXAMPLES:")
    for filename, folder_class, values in ambiguous_examples:
        print("\nFile:", filename)
        print("Dataset folder:", folder_class)
        print("Metadata values:", values)

    print("\nORIGINAL SOURCE CLASS MISMATCHES:")
    for filename, folder_class, original_class in source_mismatch_examples:
        print("\nFile:", filename)
        print("Dataset folder:", folder_class)
        print("Original raw/color class:", original_class)

    print("\nMETADATA KEY NOT FOUND EXAMPLES:")
    for filename in unmatched_examples:
        print(filename)

print("\nAUDIT COMPLETE — no files modified.")