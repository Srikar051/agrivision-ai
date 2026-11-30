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

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

FOLDER_TO_CLASS = {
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
    key.lower().strip(): value
    for key, value in raw_map.items()
}

# Build UUID -> original class mapping.
uuid_to_class = {}

for class_dir in RAW.iterdir():
    if not class_dir.is_dir():
        continue

    for path in class_dir.iterdir():
        if path.is_file() and path.suffix.lower() in EXTENSIONS:
            uuid = path.stem.split("___", 1)[0].lower()
            uuid_to_class[uuid] = class_dir.name


def official_leaf_assignment(path, source_class):
    identifier = path.stem.split("___")[-1]
    identifier = identifier.split("copy")[0]
    identifier = identifier.replace(".jpg", "")
    identifier = identifier.replace(".JPG", "")
    identifier = identifier.replace(".png", "")
    identifier = identifier.replace(".PNG", "")
    identifier = identifier.strip()

    lookup_key = identifier.lower().strip()

    if lookup_key in leaf_map:
        suggestions = leaf_map[lookup_key]

        if len(suggestions) == 1:
            return suggestions[0], "metadata_single"

        for suggestion in suggestions:
            if source_class in suggestion:
                return suggestion, "metadata_class_matched"

        return f"fallback_{identifier}", "fallback_ambiguous"

    return f"fallback_{identifier}", "fallback_missing"


split_groups = {}
split_stats = {}

for split in ("train", "val"):
    folder = DATASET / split

    stats = Counter()
    groups = defaultdict(list)

    for path in folder.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
            continue

        stats["total"] += 1

        uuid = path.stem.split("___", 1)[0].lower()
        source_class = uuid_to_class.get(uuid)

        if source_class is None:
            stats["uuid_missing"] += 1
            continue

        folder_class = FOLDER_TO_CLASS.get(path.parent.name)

        if folder_class != source_class:
            stats["source_class_mismatch"] += 1
            continue

        stats["source_class_verified"] += 1

        leaf_id, method = official_leaf_assignment(path, source_class)

        stats[method] += 1

        groups[(source_class, leaf_id)].append(path.name)

    split_groups[split] = groups
    split_stats[split] = stats

    print("\n" + "=" * 65)
    print(split.upper(), "OFFICIAL LEAF ASSIGNMENT")
    print("=" * 65)

    for name, count in sorted(stats.items()):
        print(f"{name}: {count}")

    print("Unique assigned leaf groups:", len(groups))

# Cross-split comparison.
train_groups = set(split_groups["train"])
val_groups = set(split_groups["val"])

shared = train_groups & val_groups

print("\n" + "=" * 65)
print("CROSS-SPLIT RESULTS")
print("=" * 65)

print("Training groups:", len(train_groups))
print("Validation groups:", len(val_groups))
print("Shared groups:", len(shared))

shared_metadata = [
    x for x in shared if not x[1].startswith("fallback_")
]

shared_fallback = [
    x for x in shared if x[1].startswith("fallback_")
]

print("Shared metadata-backed groups:", len(shared_metadata))
print("Shared fallback groups:", len(shared_fallback))

if shared:
    print("\nFirst 20 shared groups:")
    for group in sorted(shared)[:20]:
        print(group)

print("\nAUDIT COMPLETE — no files modified.")