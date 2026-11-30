import json
from pathlib import Path
from collections import Counter, defaultdict

ROOT = (
    Path.home()
    / "Downloads"
    / "PlantVillage-Dataset-master"
    / "PlantVillage-Dataset-master"
)

RAW = ROOT / "raw" / "color"
MAP_PATH = ROOT / "leaf-map.json"
DATASET = Path("dataset")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

FOLDER_TO_SOURCE_CLASS = {
    "Potato_Early_Blight": "Potato___Early_blight",
    "Potato_Healthy": "Potato___healthy",
    "Potato_Late_Blight": "Potato___Late_blight",
    "Tomato_Early_Blight": "Tomato___Early_blight",
    "Tomato_Healthy": "Tomato___healthy",
    "Tomato_Late_Blight": "Tomato___Late_blight",
}

with MAP_PATH.open("r", encoding="utf-8") as f:
    raw_map = json.load(f)

leaf_map = {
    key.strip().lower(): values
    for key, values in raw_map.items()
}

# Build authoritative UUID -> original class mapping.
uuid_to_class = {}

for class_dir in RAW.iterdir():
    if not class_dir.is_dir():
        continue

    for path in class_dir.iterdir():
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            uuid = path.stem.split("___", 1)[0].lower()
            uuid_to_class[uuid] = class_dir.name


print("Original UUID records:", len(uuid_to_class))

split_groups = {}
overall = {}

for split in ("train", "val"):
    split_dir = DATASET / split

    stats = Counter()
    class_counts = Counter()
    groups = set()
    ambiguous = []
    missing = []

    for path in split_dir.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        stats["total"] += 1

        uuid = path.stem.split("___", 1)[0].lower()
        source_class = uuid_to_class.get(uuid)

        if source_class is None:
            stats["uuid_missing"] += 1
            continue

        stats["uuid_found"] += 1
        folder_class = path.parent.name

        expected_class = FOLDER_TO_SOURCE_CLASS.get(folder_class)

        if expected_class is None:
            stats["unknown_folder_class"] += 1
        elif expected_class != source_class:
            stats["folder_source_class_mismatch"] += 1
            continue
        else:
            stats["folder_source_class_match"] += 1

        if "___" not in path.stem:
            stats["missing_suffix"] += 1
            continue

        key = path.stem.split("___", 1)[1].strip().lower()
        values = leaf_map.get(key)

        if not values:
            stats["metadata_key_missing"] += 1
            if len(missing) < 10:
                missing.append(path.name)
            continue

        # Keep only metadata entries for the UUID-confirmed source class.
        matching = []

        for value in values:
            try:
                metadata_class, leaf_id = value.rsplit(":::", 1)
                if metadata_class == source_class:
                    matching.append(leaf_id)
            except ValueError:
                stats["malformed_metadata"] += 1

        if len(matching) == 0:
            stats["no_matching_source_class_metadata"] += 1
            if len(ambiguous) < 15:
                ambiguous.append((path.name, source_class, values))
            continue

        if len(set(matching)) > 1:
            stats["multiple_leaf_ids_for_source_class"] += 1
            if len(ambiguous) < 15:
                ambiguous.append((path.name, source_class, values))
            continue

        leaf_id = matching[0]
        groups.add((source_class, leaf_id))
        stats["authoritative_leaf_id_found"] += 1
        class_counts[source_class] += 1

    split_groups[split] = groups
    overall[split] = stats

    print("\n" + "=" * 70)
    print(split.upper(), "AUTHORITATIVE AUDIT")
    print("=" * 70)

    for name, count in sorted(stats.items()):
        print(f"{name}: {count}")

    print("\nUnique authoritative class/leaf groups:", len(groups))

    print("\nMatched source-class image counts:")
    for name, count in sorted(class_counts.items()):
        print(f"{name}: {count}")

    print("\nAmbiguous/unresolved examples:")
    for filename, source_class, values in ambiguous:
        print(filename)
        print("  Original class:", source_class)
        print("  Metadata:", values)

    print("\nMissing metadata-key examples:")
    for filename in missing:
        print(filename)

shared = split_groups["train"] & split_groups["val"]

print("\n" + "=" * 70)
print("AUTHORITATIVE CROSS-SPLIT RESULT")
print("=" * 70)
print("Training leaf groups:", len(split_groups["train"]))
print("Validation leaf groups:", len(split_groups["val"]))
print("Shared authoritative leaf groups:", len(shared))

if shared:
    print("\nFirst 30 shared groups:")
    for item in sorted(shared)[:30]:
        print(item)

print("\nAUDIT COMPLETE — no files modified.")