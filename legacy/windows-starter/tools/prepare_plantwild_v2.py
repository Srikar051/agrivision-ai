
import csv
import hashlib
import io
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageFile

ROOT = Path(__file__).resolve().parents[1]

ARCHIVE = (
    ROOT / "datasets" / "external"
    / "PlantWild" / "plantwild_v2.zip"
)

REPORTS = ROOT / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)

EXISTING_DATASETS = [
    ROOT / "dataset",
    ROOT / "dataset_leafsafe",
    ROOT / "datasets" / "external" / "PlantDoc-Extracted",
]

SAMPLES_PER_CATEGORY = 10
MAX_SELECTED_IMAGES = 300
SELECTION_VERSION = "plantwild_v2_ood_v1"
REVISION = "527a72eb8f00c95e41698bb09d982c7d4625dce3"

ImageFile.LOAD_TRUNCATED_IMAGES = False


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def select_key(path):
    return sha256(
        (SELECTION_VERSION + ":" + path).encode("utf-8")
    )


def classify_category(category):
    """
    Conservative crop-name filter.

    Potato and tomato categories are excluded from the
    unsupported-crop subset, including compound names.
    All other categories remain candidates for manual
    review before final evaluation.
    """
    words = (
        category.lower()
        .replace("_", " ")
        .replace("-", " ")
        .split()
    )

    if "tomato" in words or "potato" in words:
        return "excluded_supported_crop"

    return "candidate_unsupported_crop"


def build_existing_hash_index():
    hashes = set()
    count = 0

    print("\nIndexing existing dataset image hashes...")

    for folder in EXISTING_DATASETS:
        if not folder.exists():
            print("Missing, skipping:", folder)
            continue

        for path in folder.rglob("*"):
            if not path.is_file():
                continue

            if path.suffix.lower() not in {
                ".jpg", ".jpeg", ".png", ".webp"
            }:
                continue

            try:
                hashes.add(sha256(path.read_bytes()))
                count += 1
            except OSError as exc:
                print("Read failure:", path, exc)

    print("Existing images indexed:", count)
    print("Unique hashes:", len(hashes))

    return hashes


def main():
    if not ARCHIVE.is_file():
        raise FileNotFoundError(ARCHIVE)

    print("PLANTWILD V2 EVALUATION MANIFEST")
    print("=" * 55)

    archive_hash = sha256(ARCHIVE.read_bytes())
    print("Archive SHA256:", archive_hash)

    categories = defaultdict(list)

    with zipfile.ZipFile(ARCHIVE) as archive:
        for info in archive.infolist():
            if info.is_dir():
                continue

            parts = info.filename.replace("\\", "/").split("/")

            if len(parts) != 3:
                raise RuntimeError(
                    "Unexpected archive path: " + info.filename
                )

            root_name, category, filename = parts

            if root_name != "plantwild_v2":
                raise RuntimeError(
                    "Unexpected archive root: " + root_name
                )

            if Path(filename).suffix.lower() != ".jpg":
                raise RuntimeError(
                    "Unexpected file extension: " + filename
                )

            categories[category].append(info.filename)

        inventory = []

        for category in sorted(categories):
            inventory.append({
                "category": category,
                "images": len(categories[category]),
                "classification": classify_category(category),
            })

        inventory_path = (
            REPORTS / "plantwild_v2_category_inventory.csv"
        )

        with inventory_path.open(
            "w", newline="", encoding="utf-8"
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "category", "images", "classification"
                ]
            )
            writer.writeheader()
            writer.writerows(inventory)

        print("\nCATEGORY INVENTORY")
        print("-" * 55)

        for item in inventory:
            print(
                f"{item['category']:<45} "
                f"{item['images']:>4} "
                f"{item['classification']}"
            )

        candidate_categories = [
            category
            for category in sorted(categories)
            if classify_category(category)
            == "candidate_unsupported_crop"
        ]

        # Deterministic category selection.
        # This does not rely on ZIP file ordering.
        ordered_categories = sorted(
            candidate_categories,
            key=lambda c: (select_key("category:" + c), c)
        )

        selected = []

        for category in ordered_categories:
            paths = sorted(
                categories[category],
                key=lambda p: (select_key(p), p)
            )

            for path in paths[:SAMPLES_PER_CATEGORY]:
                if len(selected) >= MAX_SELECTED_IMAGES:
                    break

                selected.append((category, path))

            if len(selected) >= MAX_SELECTED_IMAGES:
                break

        existing_hashes = build_existing_hash_index()
        selected_hashes = set()

        records = []
        valid = 0
        invalid = 0
        exact_overlaps = 0
        internal_duplicates = 0

        print("\nValidating selected images...")

        for index, (category, path) in enumerate(
            selected, start=1
        ):
            data = archive.read(path)
            digest = sha256(data)

            status = "valid"
            width = None
            height = None

            try:
                with Image.open(io.BytesIO(data)) as image:
                    image.verify()

                with Image.open(io.BytesIO(data)) as image:
                    if image.format != "JPEG":
                        raise ValueError(
                            "Image is not JPEG"
                        )

                    width, height = image.size

                    if width <= 0 or height <= 0:
                        raise ValueError(
                            "Invalid image dimensions"
                        )

                    image.load()

            except Exception as exc:
                status = "invalid: " + str(exc)
                invalid += 1
            else:
                valid += 1

            overlap = digest in existing_hashes
            duplicate = digest in selected_hashes

            if overlap:
                exact_overlaps += 1

            if duplicate:
                internal_duplicates += 1

            selected_hashes.add(digest)

            records.append({
                "selection_index": index,
                "category": category,
                "archive_path": path,
                "sha256": digest,
                "width": width,
                "height": height,
                "status": status,
                "existing_exact_overlap": overlap,
                "selected_exact_duplicate": duplicate,
                "review_status": "pending_manual_review",
            })

        manifest_path = (
            REPORTS / "plantwild_v2_candidate_manifest.csv"
        )

        fields = [
            "selection_index",
            "category",
            "archive_path",
            "sha256",
            "width",
            "height",
            "status",
            "existing_exact_overlap",
            "selected_exact_duplicate",
            "review_status",
        ]

        with manifest_path.open(
            "w", newline="", encoding="utf-8"
        ) as f:
            writer = csv.DictWriter(
                f, fieldnames=fields
            )
            writer.writeheader()
            writer.writerows(records)

    summary = {
        "dataset": "PlantWild v2",
        "repository": "uqtwei2/PlantWild",
        "revision": REVISION,
        "archive_sha256": archive_hash,
        "selection_version": SELECTION_VERSION,
        "total_categories": len(categories),
        "candidate_categories": len(candidate_categories),
        "selected_categories": len({
            category for category, _ in selected
        }),
        "selected_images": len(selected),
        "valid_images": valid,
        "invalid_images": invalid,
        "exact_overlaps_with_existing": exact_overlaps,
        "exact_duplicates_within_selection": internal_duplicates,
        "status": "CANDIDATE_ONLY_NOT_FINAL_TEST",
        "limitations": [
            "Crop category filter requires manual review.",
            "Exact hashing does not detect resized or "
            "near-duplicate images.",
            "No model evaluation has been performed.",
            "No official test split has been established.",
            "The candidate selection is not yet a "
            "final independent evaluation set.",
        ],
    }

    summary_path = (
        REPORTS / "plantwild_v2_candidate_summary.json"
    )

    summary_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print("\nFINAL CANDIDATE SUMMARY")
    print("=" * 55)

    for key, value in summary.items():
        if key != "limitations":
            print(f"{key}: {value}")

    print("\nREPORTS")
    print(inventory_path)
    print(manifest_path)
    print(summary_path)

    print("\nMANIFEST PREPARATION COMPLETE")
    print("No model inference performed.")
    print("No dataset images extracted.")
    print("No existing application files modified.")


if __name__ == "__main__":
    main()
