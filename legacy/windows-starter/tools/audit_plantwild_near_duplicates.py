
import csv
import io
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import imagehash
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]

ARCHIVE = (
    ROOT / "datasets" / "external"
    / "PlantWild" / "plantwild_v2.zip"
)

MANIFEST = (
    ROOT / "reports"
    / "plantwild_v2_candidate_manifest.csv"
)

REPORT_DIR = ROOT / "reports" / "plantwild_review"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

EXISTING_DATASETS = [
    ROOT / "dataset",
    ROOT / "dataset_leafsafe",
    ROOT / "datasets" / "external"
    / "PlantDoc-Extracted",
]

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp"
}

HASH_SIZE = 8
HAMMING_THRESHOLD = 8


def compute_phash(image):
    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")

    return imagehash.phash(
        image,
        hash_size=HASH_SIZE
    )


def load_manifest():
    with MANIFEST.open(
        newline="", encoding="utf-8"
    ) as file:
        records = list(csv.DictReader(file))

    if len(records) != 300:
        raise RuntimeError(
            f"Expected 300 records, found {len(records)}"
        )

    return records


def index_existing_images():
    """
    Index existing image files.

    Duplicate physical files across dataset and
    dataset_leafsafe are deduplicated by pHash
    and reported with one representative path.
    """
    index = {}
    errors = []

    print("\nIndexing existing dataset images...")

    for folder in EXISTING_DATASETS:
        if not folder.exists():
            continue

        for path in folder.rglob("*"):
            if (
                not path.is_file()
                or path.suffix.lower()
                not in IMAGE_EXTENSIONS
            ):
                continue

            try:
                with Image.open(path) as image:
                    phash = compute_phash(image)

                key = str(phash)

                if key not in index:
                    index[key] = {
                        "path": str(path),
                        "hash": phash,
                    }

            except Exception as exc:
                errors.append({
                    "path": str(path),
                    "error": str(exc),
                })

    print(
        "Unique existing perceptual hashes:",
        len(index)
    )
    print("Image read errors:", len(errors))

    return list(index.values()), errors


def load_candidate_hashes(records):
    candidates = []
    errors = []

    print("\nComputing PlantWild candidate hashes...")

    with zipfile.ZipFile(ARCHIVE) as archive:
        for record in records:
            path = record["archive_path"]

            try:
                data = archive.read(path)

                with Image.open(
                    io.BytesIO(data)
                ) as image:
                    phash = compute_phash(image)

                candidates.append({
                    "selection_index": int(
                        record["selection_index"]
                    ),
                    "category": record["category"],
                    "archive_path": path,
                    "hash": phash,
                })

            except Exception as exc:
                errors.append({
                    "path": path,
                    "error": str(exc),
                })

    print("Candidates hashed:", len(candidates))
    print("Candidate errors:", len(errors))

    return candidates, errors


def compare_candidates(candidates):
    pairs = []

    print("\nComparing PlantWild candidate pairs...")

    for i in range(len(candidates)):
        for j in range(i + 1, len(candidates)):
            a = candidates[i]
            b = candidates[j]

            distance = a["hash"] - b["hash"]

            if distance <= HAMMING_THRESHOLD:
                pairs.append({
                    "source": "plantwild_internal",
                    "candidate_id": a["selection_index"],
                    "candidate_category": a["category"],
                    "candidate_path": a["archive_path"],
                    "comparison_id": b["selection_index"],
                    "comparison_category": b["category"],
                    "comparison_path": b["archive_path"],
                    "hamming_distance": distance,
                })

    return pairs


def compare_existing(candidates, existing):
    pairs = []

    print(
        "\nComparing PlantWild against existing images..."
    )

    for candidate in candidates:
        for reference in existing:
            distance = (
                candidate["hash"] - reference["hash"]
            )

            if distance <= HAMMING_THRESHOLD:
                pairs.append({
                    "source": "existing_dataset",
                    "candidate_id": candidate[
                        "selection_index"
                    ],
                    "candidate_category": candidate[
                        "category"
                    ],
                    "candidate_path": candidate[
                        "archive_path"
                    ],
                    "comparison_id": "",
                    "comparison_category": "",
                    "comparison_path": reference["path"],
                    "hamming_distance": distance,
                })

    return pairs


def save_csv(path, rows):
    columns = [
        "source",
        "candidate_id",
        "candidate_category",
        "candidate_path",
        "comparison_id",
        "comparison_category",
        "comparison_path",
        "hamming_distance",
    ]

    with path.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=columns
        )
        writer.writeheader()
        writer.writerows(rows)


def main():
    print("PLANTWILD NEAR-DUPLICATE AUDIT")
    print("=" * 55)

    records = load_manifest()

    candidates, candidate_errors = (
        load_candidate_hashes(records)
    )

    existing, existing_errors = (
        index_existing_images()
    )

    internal_pairs = compare_candidates(
        candidates
    )

    existing_pairs = compare_existing(
        candidates,
        existing
    )

    all_pairs = internal_pairs + existing_pairs

    all_pairs.sort(
        key=lambda row: (
            row["hamming_distance"],
            row["candidate_id"],
            str(row["comparison_path"])
        )
    )

    pairs_path = (
        REPORT_DIR
        / "plantwild_near_duplicate_candidates.csv"
    )

    save_csv(pairs_path, all_pairs)

    flagged_ids = sorted({
        row["candidate_id"]
        for row in all_pairs
    })

    summary = {
        "candidate_images": len(candidates),
        "existing_unique_phashes": len(existing),
        "phash_hash_size": HASH_SIZE,
        "hamming_threshold": HAMMING_THRESHOLD,
        "internal_suspicious_pairs": len(internal_pairs),
        "existing_suspicious_pairs": len(existing_pairs),
        "total_suspicious_pairs": len(all_pairs),
        "flagged_candidate_ids": flagged_ids,
        "candidate_read_errors": candidate_errors,
        "existing_read_errors": existing_errors,
        "interpretation": (
            "Perceptual hash matches are candidates "
            "for manual review, not confirmed duplicates."
        ),
    }

    summary_path = (
        REPORT_DIR
        / "plantwild_near_duplicate_summary.json"
    )

    summary_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print("\nAUDIT SUMMARY")
    print("=" * 55)

    print("Candidate images:", len(candidates))
    print(
        "Existing unique pHashes:",
        len(existing)
    )
    print(
        "Internal suspicious pairs:",
        len(internal_pairs)
    )
    print(
        "Existing suspicious pairs:",
        len(existing_pairs)
    )
    print(
        "Flagged candidate images:",
        len(flagged_ids)
    )

    print("\nReports:")
    print(pairs_path)
    print(summary_path)

    print("\nAUDIT COMPLETE")
    print("No files or models modified.")


if __name__ == "__main__":
    main()
