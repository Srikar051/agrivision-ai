from pathlib import Path
from collections import defaultdict
import hashlib

ROOT = Path("dataset_grouped")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

split_hashes = {"train": set(), "val": set()}
split_leaves = {"train": set(), "val": set()}
cross_class_leaf = defaultdict(set)
errors = []

for split in ("train", "val"):
    base = ROOT / split

    if not base.is_dir():
        errors.append(f"Missing directory: {base}")
        continue

    for path in base.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
            continue

        class_name = path.parent.name
        parts = path.stem.split("___", 1)

        if len(parts) != 2 or not parts[1].strip():
            errors.append(f"Invalid leaf identifier: {path}")
            continue

        leaf_id = parts[1].strip()
        digest = sha256(path)

        if digest in split_hashes[split]:
            errors.append(f"Duplicate image within {split}: {path}")

        split_hashes[split].add(digest)
        split_leaves[split].add((class_name, leaf_id))
        cross_class_leaf[leaf_id].add(class_name)

shared_hashes = split_hashes["train"] & split_hashes["val"]
shared_leaves = split_leaves["train"] & split_leaves["val"]

cross_class = {
    leaf: classes
    for leaf, classes in cross_class_leaf.items()
    if len(classes) > 1
}

print("\nINDEPENDENT GROUPED DATASET VERIFICATION")
print("=" * 60)
print("Train unique images:", len(split_hashes["train"]))
print("Validation unique images:", len(split_hashes["val"]))
print("Exact duplicate hashes across splits:", len(shared_hashes))
print("Shared class/leaf identifiers:", len(shared_leaves))
print("Leaf identifiers used across classes:", len(cross_class))
print("File or naming errors:", len(errors))

if shared_leaves:
    print("\nSHARED LEAF IDENTIFIERS:")
    for item in sorted(shared_leaves):
        print(item)

if cross_class:
    print("\nCROSS-CLASS LEAF IDENTIFIERS:")
    for leaf, classes in sorted(cross_class.items()):
        print(leaf, sorted(classes))

for error in errors:
    print("ERROR:", error)

passed = (
    not errors
    and not shared_hashes
    and not shared_leaves
    and not cross_class
)

print("\nRESULT:", "PASS" if passed else "FAIL")
