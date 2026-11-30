
import csv
import json
import zipfile
from collections import Counter
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]

DOWNLOAD_DIR = (
    ROOT / "datasets" / "external" / "PlantWild"
)

REPORT_DIR = ROOT / "reports"

DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

REPO_ID = "uqtwei2/PlantWild"
REVISION = "527a72eb8f00c95e41698bb09d982c7d4625dce3"
FILENAME = "plantwild_v2.zip"

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp"
}


def main():
    print("\nPLANTWILD V2 ARCHIVE INSPECTION")
    print("=" * 50)

    print("\nDownloading pinned PlantWild v2 archive...")
    print("This may take time depending on internet speed.")

    archive_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=FILENAME,
        repo_type="dataset",
        revision=REVISION,
        local_dir=str(DOWNLOAD_DIR),
    )

    archive_path = Path(archive_path)

    print("\nArchive:", archive_path)
    print(
        "Size:",
        round(archive_path.stat().st_size / 1024**3, 3),
        "GiB"
    )

    print("\nReading ZIP central directory...")

    records = []
    extensions = Counter()
    first_folders = Counter()
    total_uncompressed = 0

    with zipfile.ZipFile(archive_path, "r") as archive:
        members = archive.infolist()

        for member in members:
            if member.is_dir():
                continue

            name = member.filename
            suffix = Path(name).suffix.lower()

            extensions[suffix or "(none)"] += 1

            parts = Path(name).parts

            if parts:
                first_folders[parts[0]] += 1

            total_uncompressed += member.file_size

            records.append({
                "path": name,
                "extension": suffix,
                "compressed_bytes": member.compress_size,
                "uncompressed_bytes": member.file_size,
                "is_image": suffix in IMAGE_EXTENSIONS,
            })

    image_records = [
        row for row in records
        if row["is_image"]
    ]

    print("\nARCHIVE SUMMARY")
    print("-" * 50)
    print("Total files:", len(records))
    print("Image files:", len(image_records))
    print(
        "Uncompressed size:",
        round(total_uncompressed / 1024**3, 3),
        "GiB"
    )

    print("\nFile extensions:")
    for extension, count in extensions.most_common():
        print(f"  {extension}: {count}")

    print("\nTop-level folders:")
    for folder, count in first_folders.most_common(20):
        print(f"  {folder}: {count}")

    print("\nFIRST 50 ARCHIVE PATHS")
    print("-" * 50)

    for row in records[:50]:
        print(row["path"])

    csv_path = (
        REPORT_DIR / "plantwild_v2_archive_manifest.csv"
    )

    with csv_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "path",
                "extension",
                "compressed_bytes",
                "uncompressed_bytes",
                "is_image",
            ]
        )
        writer.writeheader()
        writer.writerows(records)

    json_path = (
        REPORT_DIR / "plantwild_v2_archive_summary.json"
    )

    summary = {
        "repository": REPO_ID,
        "revision": REVISION,
        "archive": FILENAME,
        "total_files": len(records),
        "image_files": len(image_records),
        "uncompressed_bytes": total_uncompressed,
        "extensions": dict(extensions),
        "top_level_folders": dict(first_folders),
    }

    json_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print("\nREPORTS SAVED")
    print(csv_path)
    print(json_path)

    print("\nINSPECTION COMPLETE")
    print("No images were extracted.")


if __name__ == "__main__":
    main()
