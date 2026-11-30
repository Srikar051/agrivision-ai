
import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

ROOT = (
    Path.home()
    / "Downloads"
    / "PlantVillage-Dataset-master"
    / "PlantVillage-Dataset-master"
)

RAW_DIR = ROOT / "raw" / "color"
LEAF_MAP_PATH = ROOT / "leaf-map.json"

SOURCE_DIR = Path("dataset")
OUTPUT_DIR = Path("dataset_leafsafe")
REPORT_DIR = Path("reports")

SEED = 42
VALIDATION_RATIO = 0.20

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

FOLDER_TO_CLASS = {
    "Potato_Early_Blight": "Potato___Early_blight",
    "Potato_Healthy": "Potato___healthy",
    "Potato_Late_Blight": "Potato___Late_blight",
    "Tomato_Early_Blight": "Tomato___Early_blight",
    "Tomato_Healthy": "Tomato___healthy",
    "Tomato_Late_Blight": "Tomato___Late_blight",
}

CLASS_TO_FOLDER = {
    value: key for key, value in FOLDER_TO_CLASS.items()
}


# ---------------------------------------------------------
# UTILITIES
# ---------------------------------------------------------

def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def official_leaf_assignment(path, source_class, leaf_map):
    """
    Reproduces the original PlantVillage loader's
    leaf-ID assignment behavior.
    """

    identifier = path.stem.split("___")[-1]
    identifier = identifier.split("copy")[0]
    identifier = identifier.strip()

    lookup_key = identifier.lower().strip()

    if lookup_key in leaf_map:
        suggestions = leaf_map[lookup_key]

        if len(suggestions) == 1:
            leaf_id = suggestions[0]

            mismatch = source_class not in leaf_id

            return (
                leaf_id,
                "metadata_single",
                mismatch,
            )

        for suggestion in suggestions:
            if source_class in suggestion:
                return (
                    suggestion,
                    "metadata_class_matched",
                    False,
                )

        return (
            f"fallback_{identifier}",
            "fallback_ambiguous",
            False,
        )

    return (
        f"fallback_{identifier}",
        "fallback_missing",
        False,
    )


class UnionFind:
    def __init__(self):
        self.parent = {}

    def add(self, item):
        if item not in self.parent:
            self.parent[item] = item

    def find(self, item):
        parent = self.parent[item]

        if parent != item:
            self.parent[item] = self.find(parent)

        return self.parent[item]

    def union(self, a, b):
        self.add(a)
        self.add(b)

        root_a = self.find(a)
        root_b = self.find(b)

        if root_a != root_b:
            if repr(root_a) < repr(root_b):
                self.parent[root_b] = root_a
            else:
                self.parent[root_a] = root_b


# ---------------------------------------------------------
# INITIAL CHECKS
# ---------------------------------------------------------

if OUTPUT_DIR.exists():
    raise SystemExit(
        f"STOP: {OUTPUT_DIR} already exists. "
        "Inspect it before choosing another output directory."
    )

if not RAW_DIR.exists():
    raise SystemExit(f"Missing original image directory: {RAW_DIR}")

if not LEAF_MAP_PATH.exists():
    raise SystemExit(f"Missing leaf map: {LEAF_MAP_PATH}")

if not (SOURCE_DIR / "train").exists():
    raise SystemExit("Missing dataset/train")

if not (SOURCE_DIR / "val").exists():
    raise SystemExit("Missing dataset/val")

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# LOAD ORIGINAL LEAF MAP
# ---------------------------------------------------------

with LEAF_MAP_PATH.open("r", encoding="utf-8") as f:
    original_map = json.load(f)

leaf_map = {
    key.lower().strip(): value
    for key, value in original_map.items()
}


# ---------------------------------------------------------
# BUILD ORIGINAL UUID INDEX
# ---------------------------------------------------------

print("Building original PlantVillage UUID index...")

uuid_to_class = {}
uuid_conflicts = []

for class_dir in sorted(RAW_DIR.iterdir()):
    if not class_dir.is_dir():
        continue

    for path in class_dir.iterdir():
        if not path.is_file():
            continue

        if path.suffix.lower() not in EXTENSIONS:
            continue

        uuid = path.stem.split("___", 1)[0].lower()

        previous = uuid_to_class.get(uuid)

        if previous is not None and previous != class_dir.name:
            uuid_conflicts.append({
                "uuid": uuid,
                "first_class": previous,
                "second_class": class_dir.name,
            })
        else:
            uuid_to_class[uuid] = class_dir.name

if uuid_conflicts:
    raise SystemExit(
        f"STOP: {len(uuid_conflicts)} UUID conflicts "
        "exist in the original image index."
    )

print("Original UUIDs indexed:", len(uuid_to_class))


# ---------------------------------------------------------
# SCAN SOURCE DATASET
# ---------------------------------------------------------

records = []
stats = Counter()
metadata_mismatches = []
unmatched_uuids = []
invalid_class_files = []

for split in ("train", "val"):
    split_dir = SOURCE_DIR / split

    for path in sorted(split_dir.rglob("*")):
        if not path.is_file():
            continue

        if path.suffix.lower() not in EXTENSIONS:
            continue

        stats["source_occurrences"] += 1

        folder_name = path.parent.name
        expected_source_class = FOLDER_TO_CLASS.get(folder_name)

        if expected_source_class is None:
            invalid_class_files.append(str(path))
            continue

        uuid = path.stem.split("___", 1)[0].lower()
        actual_source_class = uuid_to_class.get(uuid)

        if actual_source_class is None:
            unmatched_uuids.append(str(path))
            continue

        if actual_source_class != expected_source_class:
            invalid_class_files.append(str(path))
            continue

        stats["source_class_verified"] += 1

        leaf_id, method, mismatch = official_leaf_assignment(
            path,
            actual_source_class,
            leaf_map,
        )

        stats[method] += 1

        if mismatch:
            stats["single_metadata_class_mismatch"] += 1

            metadata_mismatches.append({
                "file": str(path),
                "source_class": actual_source_class,
                "assigned_leaf_id": leaf_id,
            })

        digest = sha256_file(path)

        records.append({
            "source_path": str(path.resolve()),
            "class_name": actual_source_class,
            "class_folder": folder_name,
            "leaf_id": leaf_id,
            "metadata_method": method,
            "sha256": digest,
            "source_split": split,
        })


# ---------------------------------------------------------
# STRICT SOURCE VALIDATION
# ---------------------------------------------------------

if unmatched_uuids:
    raise SystemExit(
        f"STOP: {len(unmatched_uuids)} images have UUIDs "
        "that could not be matched to original PlantVillage data. "
        "Inspect the source before proceeding."
    )

if invalid_class_files:
    raise SystemExit(
        f"STOP: {len(invalid_class_files)} images have "
        "unexpected class folders or source-class mismatches. "
        "Inspect the source before proceeding."
    )

if not records:
    raise SystemExit("STOP: No valid source images were found.")

if stats["source_class_verified"] != stats["source_occurrences"]:
    raise SystemExit("STOP: Source image verification is incomplete.")


# ---------------------------------------------------------
# BUILD GROUP COMPONENTS
#
# Group key = original class + official leaf ID.
#
# Exact duplicate images link their groups together,
# preventing duplicate image content from crossing splits.
# ---------------------------------------------------------

union_find = UnionFind()
hash_to_groups = defaultdict(set)
group_to_records = defaultdict(list)

for record in records:
    group_key = (
        record["class_name"],
        record["leaf_id"],
    )

    record["group_key"] = group_key

    union_find.add(group_key)
    hash_to_groups[record["sha256"]].add(group_key)
    group_to_records[group_key].append(record)

for digest, groups in hash_to_groups.items():
    groups = sorted(groups, key=repr)

    if len(groups) > 1:
        first = groups[0]

        for other in groups[1:]:
            union_find.union(first, other)


# ---------------------------------------------------------
# DETECT CROSS-CLASS EXACT DUPLICATES
# ---------------------------------------------------------

cross_class_duplicates = []

for digest, groups in hash_to_groups.items():
    class_names = {group[0] for group in groups}

    if len(class_names) > 1:
        cross_class_duplicates.append({
            "sha256": digest,
            "groups": [list(x) for x in sorted(groups, key=repr)],
        })

if cross_class_duplicates:
    raise SystemExit(
        "STOP: Exact duplicate images appear under "
        f"different classes ({len(cross_class_duplicates)} hashes). "
        "Resolve their labels before building the dataset."
    )


# ---------------------------------------------------------
# COLLECT CONNECTED GROUPS
# ---------------------------------------------------------

components = defaultdict(list)

for record in records:
    root = union_find.find(record["group_key"])
    components[root].append(record)

class_components = defaultdict(list)

for component_id, component_records in components.items():
    classes = {r["class_name"] for r in component_records}

    if len(classes) != 1:
        raise SystemExit(
            "STOP: A connected component contains multiple classes."
        )

    class_name = next(iter(classes))

    class_components[class_name].append({
        "component_id": component_id,
        "records": component_records,
        "image_count": len(component_records),
    })


# ---------------------------------------------------------
# ASSIGN COMPONENTS TO TRAIN / VALIDATION
#
# Deterministic greedy assignment targeting approximately
# 20% validation images per class.
# ---------------------------------------------------------

rng = random.Random(SEED)

assignments = {}

for class_name in sorted(class_components):
    groups = list(class_components[class_name])

    rng.shuffle(groups)

    total_images = sum(g["image_count"] for g in groups)
    target_validation = round(total_images * VALIDATION_RATIO)

    validation_images = 0
    validation_group_ids = set()

    # Large groups first, to reduce overshoot.
    groups.sort(
        key=lambda g: g["image_count"],
        reverse=True,
    )

    for group in groups:
        count = group["image_count"]

        if (
            abs((validation_images + count) - target_validation)
            < abs(validation_images - target_validation)
        ):
            validation_group_ids.add(group["component_id"])
            validation_images += count

    # Ensure both splits have at least one group when possible.
    if len(groups) >= 2:
        if not validation_group_ids:
            smallest = min(groups, key=lambda g: g["image_count"])
            validation_group_ids.add(smallest["component_id"])

        if len(validation_group_ids) == len(groups):
            largest = max(groups, key=lambda g: g["image_count"])
            validation_group_ids.remove(largest["component_id"])

    for group in groups:
        component_id = group["component_id"]

        assignments[component_id] = (
            "val"
            if component_id in validation_group_ids
            else "train"
        )


# ---------------------------------------------------------
# REMOVE EXACT DUPLICATES
#
# Each image hash is copied once. Its component is guaranteed
# to remain entirely within one split.
# ---------------------------------------------------------

unique_records = {}
duplicate_occurrences = 0

for record in sorted(records, key=lambda r: r["source_path"].lower()):
    digest = record["sha256"]

    if digest in unique_records:
        duplicate_occurrences += 1
        continue

    unique_records[digest] = record


# ---------------------------------------------------------
# COPY INTO NEW DATASET
# ---------------------------------------------------------

OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

for split in ("train", "val"):
    for folder in CLASS_TO_FOLDER.values():
        (OUTPUT_DIR / split / folder).mkdir(
            parents=True,
            exist_ok=True,
        )

manifest = []
class_counts = Counter()
group_counts = Counter()

for digest, record in sorted(unique_records.items()):
    component_id = union_find.find(record["group_key"])
    split = assignments[component_id]

    class_folder = CLASS_TO_FOLDER[record["class_name"]]

    suffix = Path(record["source_path"]).suffix.lower()
    destination_name = f"{digest[:20]}{suffix}"

    destination = (
        OUTPUT_DIR
        / split
        / class_folder
        / destination_name
    )

    shutil.copy2(record["source_path"], destination)

    class_counts[(split, class_folder)] += 1
    group_counts[(split, class_folder, component_id)] += 1

    manifest.append({
        "output_path": str(destination),
        "source_path": record["source_path"],
        "split": split,
        "class_name": record["class_name"],
        "leaf_id": record["leaf_id"],
        "metadata_method": record["metadata_method"],
        "sha256": digest,
        "component_id": repr(component_id),
    })


# ---------------------------------------------------------
# VERIFY OUTPUT
# ---------------------------------------------------------

train_hashes = {
    r["sha256"] for r in manifest if r["split"] == "train"
}

val_hashes = {
    r["sha256"] for r in manifest if r["split"] == "val"
}

train_components = {
    r["component_id"] for r in manifest if r["split"] == "train"
}

val_components = {
    r["component_id"] for r in manifest if r["split"] == "val"
}

shared_hashes = train_hashes & val_hashes
shared_components = train_components & val_components

if shared_hashes:
    raise SystemExit("FAIL: Exact duplicate hashes cross the split.")

if shared_components:
    raise SystemExit("FAIL: Connected leaf groups cross the split.")

if len(manifest) != len(unique_records):
    raise SystemExit("FAIL: Output manifest count mismatch.")


# ---------------------------------------------------------
# REPORT
# ---------------------------------------------------------

report = {
    "dataset": "AgriVision AI leaf-aware dataset",
    "seed": SEED,
    "validation_ratio_target": VALIDATION_RATIO,
    "source_occurrences": stats["source_occurrences"],
    "source_class_verified": stats["source_class_verified"],
    "metadata_assignment_counts": dict(stats),
    "single_metadata_class_mismatches": metadata_mismatches,
    "exact_duplicate_occurrences_removed": duplicate_occurrences,
    "unique_images_copied": len(manifest),
    "train_images": len(train_hashes),
    "validation_images": len(val_hashes),
    "train_components": len(train_components),
    "validation_components": len(val_components),
    "shared_components": len(shared_components),
    "shared_exact_hashes": len(shared_hashes),
    "class_counts": {
        f"{split}/{folder}": count
        for (split, folder), count in sorted(class_counts.items())
    },
    "status": "PASS",
}

report_path = REPORT_DIR / "leafsafe_dataset_report.json"

with report_path.open("w", encoding="utf-8") as f:
    json.dump(report, f, indent=2, ensure_ascii=False)

manifest_path = REPORT_DIR / "leafsafe_dataset_manifest.json"

with manifest_path.open("w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=2, ensure_ascii=False)


# ---------------------------------------------------------
# SUMMARY
# ---------------------------------------------------------

print("\n" + "=" * 65)
print("LEAF-SAFE DATASET BUILD COMPLETE")
print("=" * 65)

print("Source occurrences:", stats["source_occurrences"])
print("Verified source images:", stats["source_class_verified"])

print("\nMetadata assignment:")
for key in (
    "metadata_single",
    "metadata_class_matched",
    "fallback_missing",
    "fallback_ambiguous",
    "single_metadata_class_mismatch",
):
    print(f"{key}: {stats[key]}")

print("\nDuplicate occurrences removed:", duplicate_occurrences)
print("Unique images copied:", len(manifest))

print("\nTraining images:", len(train_hashes))
print("Validation images:", len(val_hashes))

print("\nTraining components:", len(train_components))
print("Validation components:", len(val_components))

print("\nShared components:", len(shared_components))
print("Shared exact hashes:", len(shared_hashes))

print("\nPer-class counts:")
for key, count in sorted(class_counts.items()):
    print(f"{key[0]}/{key[1]}: {count}")

print("\nReport:", report_path)
print("Manifest:", manifest_path)

print("\nFINAL STATUS: PASS")
print("Original dataset and model were not modified.")
