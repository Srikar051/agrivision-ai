from pathlib import Path
from collections import defaultdict
import hashlib
import random
import shutil
import json

SOURCE = Path("dataset")
OUTPUT = Path("dataset_grouped")
REPORTS = Path("reports")

SPLITS = ("train", "val")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

SEED = 42
VAL_RATIO = 0.20

def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def extract_leaf_id(path):
    parts = path.stem.split("___", 1)
    if len(parts) != 2 or not parts[1].strip():
        raise ValueError(f"Cannot extract leaf ID: {path}")
    return parts[1].strip()

def choose_validation_groups(groups, target_count, rng):
    if len(groups) < 2:
        raise ValueError(
            "At least two distinct leaf groups are required "
            "for each class."
        )

    shuffled = list(groups.items())
    rng.shuffle(shuffled)

    # Greedily choose whole groups to approach the target count.
    selected = []
    current = 0

    for leaf_id, paths in shuffled:
        if len(selected) >= len(shuffled) - 1:
            break

        before = abs(target_count - current)
        after = abs(target_count - (current + len(paths)))

        if after < before:
            selected.append(leaf_id)
            current += len(paths)

    if not selected:
        leaf_id, paths = min(
            shuffled,
            key=lambda item: abs(target_count - len(item[1]))
        )
        selected.append(leaf_id)

    if len(selected) == len(groups):
        selected.pop()

    return set(selected)

def main():
    if OUTPUT.exists():
        raise SystemExit(
            f"STOP: {OUTPUT} already exists. "
            "Do not overwrite an earlier dataset."
        )

    for split in SPLITS:
        if not (SOURCE / split).is_dir():
            raise SystemExit(f"Missing source folder: {SOURCE / split}")

    print("\nAGRIVISION AI - GROUPED DATASET BUILDER")
    print("=" * 65)

    # Collect all images from both existing splits.
    records = []

    for split in SPLITS:
        for path in sorted((SOURCE / split).rglob("*")):
            if path.is_file() and path.suffix.lower() in EXTENSIONS:
                class_name = path.parent.name
                leaf_id = extract_leaf_id(path)
                digest = sha256_file(path)

                records.append({
                    "path": path,
                    "class": class_name,
                    "leaf_id": leaf_id,
                    "hash": digest,
                })

    if not records:
        raise SystemExit("No source images found.")

    print("Source image occurrences:", len(records))

    # Exact duplicate audit and deduplication.
    hash_records = defaultdict(list)

    for record in records:
        hash_records[record["hash"]].append(record)

    unique_records = []
    duplicate_count = 0

    for digest, items in hash_records.items():
        labels = {item["class"] for item in items}

        if len(labels) > 1:
            raise SystemExit(
                "STOP: Identical image content has conflicting class labels: "
                + str([item["path"] for item in items])
            )

        # Keep one copy of each exact image.
        items = sorted(items, key=lambda item: str(item["path"]))
        unique_records.append(items[0])
        duplicate_count += len(items) - 1

    print("Exact duplicate occurrences removed:", duplicate_count)
    print("Unique images retained:", len(unique_records))

    # Group images by class and leaf identifier.
    class_groups = defaultdict(lambda: defaultdict(list))

    for record in unique_records:
        class_groups[record["class"]][record["leaf_id"]].append(
            record["path"]
        )

    classes = sorted(class_groups)

    if len(classes) != 6:
        raise SystemExit(
            f"Expected six classes, found {len(classes)}: {classes}"
        )

    rng = random.Random(SEED)
    assignments = {}
    summary = {}

    for class_name in classes:
        groups = class_groups[class_name]
        total = sum(len(paths) for paths in groups.values())
        target = round(total * VAL_RATIO)

        validation_ids = choose_validation_groups(
            groups, target, rng
        )

        train_count = 0
        val_count = 0

        for leaf_id, paths in groups.items():
            destination_split = (
                "val" if leaf_id in validation_ids else "train"
            )

            for path in paths:
                assignments[path] = (
                    destination_split, class_name
                )

                if destination_split == "train":
                    train_count += 1
                else:
                    val_count += 1

        summary[class_name] = {
            "leaf_groups": len(groups),
            "validation_leaf_groups": len(validation_ids),
            "train_images": train_count,
            "val_images": val_count,
        }

    # Confirm no leaf group crosses the new split.
    train_groups = set()
    val_groups = set()

    for class_name in classes:
        for leaf_id, paths in class_groups[class_name].items():
            key = (class_name, leaf_id)
            if key in {
                (c, l) for c, l in train_groups
            }:
                raise SystemExit("Unexpected duplicate train group.")

            split_names = {
                assignments[path][0] for path in paths
            }

            if len(split_names) != 1:
                raise SystemExit(
                    f"Leaf group crosses splits: {class_name}/{leaf_id}"
                )

            if "train" in split_names:
                train_groups.add(key)
            else:
                val_groups.add(key)

    overlap = train_groups & val_groups

    if overlap:
        raise SystemExit(f"LEAKAGE DETECTED: {overlap}")

    # Create output only after all pre-copy checks pass.
    for split, class_name in assignments.values():
        (OUTPUT / split / class_name).mkdir(
            parents=True, exist_ok=True
        )

    for source_path, (split, class_name) in assignments.items():
        destination = (
            OUTPUT / split / class_name / source_path.name
        )

        if destination.exists():
            raise SystemExit(f"Filename collision: {destination}")

        shutil.copy2(source_path, destination)

    # Verify copied file counts.
    for split in SPLITS:
        for class_name in classes:
            expected = sum(
                1 for value in assignments.values()
                if value == (split, class_name)
            )

            actual = sum(
                1 for p in (
                    OUTPUT / split / class_name
                ).glob("*")
                if p.is_file()
            )

            if actual != expected:
                raise SystemExit(
                    f"Copy verification failed: {split}/{class_name}"
                )

    report = {
        "seed": SEED,
        "validation_ratio_target": VAL_RATIO,
        "source_images": len(records),
        "exact_duplicates_removed": duplicate_count,
        "unique_images": len(unique_records),
        "shared_leaf_groups": len(overlap),
        "classes": summary,
    }

    REPORTS.mkdir(exist_ok=True)
    report_path = REPORTS / "grouped_dataset_report.json"
    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\nCLASS SUMMARY")
    print("-" * 65)

    for class_name, data in summary.items():
        print(
            f"{class_name}: "
            f"train={data['train_images']}, "
            f"val={data['val_images']}, "
            f"leaf groups={data['leaf_groups']}"
        )

    print("\nFINAL VERIFICATION")
    print("Train leaf groups:", len(train_groups))
    print("Validation leaf groups:", len(val_groups))
    print("Shared leaf groups:", len(overlap))
    print("Unique images copied:", len(assignments))
    print("Report:", report_path)
    print("Dataset:", OUTPUT)

    if overlap:
        raise SystemExit("FAILED: leaf leakage found.")

    print("\nSUCCESS: Grouped dataset created and verified.")

if __name__ == "__main__":
    main()
