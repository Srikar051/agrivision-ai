
import hashlib
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FOLDERS = {
    "original_train": ROOT / "dataset" / "train",
    "original_val": ROOT / "dataset" / "val",
    "leafsafe_train": ROOT / "dataset_leafsafe" / "train",
    "leafsafe_val": ROOT / "dataset_leafsafe" / "val",
}

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

OUTPUT = (
    ROOT / "reports" / "training_split_overlap_audit.json"
)


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def index_folder(folder):
    if not folder.is_dir():
        raise FileNotFoundError(folder)

    index = defaultdict(list)

    for path in sorted(folder.rglob("*")):
        if (
            path.is_file()
            and path.suffix.lower() in EXTENSIONS
        ):
            index[sha256_file(path)].append(
                str(path.relative_to(ROOT))
            )

    return index


def compare(first, second):
    shared = set(first) & set(second)

    return {
        "shared_unique_hashes": len(shared),
        "matching_images_in_first": sum(
            len(first[key]) for key in shared
        ),
        "matching_images_in_second": sum(
            len(second[key]) for key in shared
        ),
        "examples": [
            {
                "first": first[key][0],
                "second": second[key][0],
            }
            for key in sorted(shared)[:10]
        ],
    }


def main():
    print("TRAINING SPLIT OVERLAP AUDIT")
    print("=" * 55)

    indexes = {}

    for name, folder in FOLDERS.items():
        indexes[name] = index_folder(folder)

        count = sum(
            len(paths)
            for paths in indexes[name].values()
        )

        print(f"{name}: {count} images")

    comparisons = {
        "original_train_vs_leafsafe_val": compare(
            indexes["original_train"],
            indexes["leafsafe_val"]
        ),
        "leafsafe_train_vs_leafsafe_val": compare(
            indexes["leafsafe_train"],
            indexes["leafsafe_val"]
        ),
        "original_train_vs_original_val": compare(
            indexes["original_train"],
            indexes["original_val"]
        ),
    }

    result = {
        "method": "SHA256 exact file content",
        "comparisons": comparisons,
        "limitations": (
            "Exact hashes do not detect near duplicates "
            "or different photographs of the same leaf."
        ),
    }

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    OUTPUT.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8"
    )

    print("\nRESULTS")
    print("=" * 55)

    for name, comparison in comparisons.items():
        print(
            f"{name}: "
            f"{comparison['shared_unique_hashes']} "
            "shared hashes"
        )

    print("\nReport saved:", OUTPUT)
    print("No datasets or models modified.")


if __name__ == "__main__":
    main()
