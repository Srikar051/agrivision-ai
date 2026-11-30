
import csv
import hashlib
import re
import subprocess
from pathlib import Path, PurePosixPath

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]

REPO = ROOT / "datasets" / "external" / "PlantDoc-Dataset"

OUTPUT = (
    ROOT / "datasets" / "external" /
    "PlantDoc-Extracted" / "unsupported_crops"
)

REPORT = ROOT / "reports" / "plantdoc_extraction_report.csv"

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

EXCLUDED_CROP_WORDS = {"potato", "tomato"}


def run_git(*args):
    return subprocess.run(
        ["git", "-C", str(REPO), *args],
        capture_output=True,
        check=True,
    ).stdout


def safe_name(value):
    value = re.sub(r'[^A-Za-z0-9._-]+', '_', value)
    value = value.strip(" ._")
    return value[:120] or "image"


def main():
    if not REPO.is_dir():
        raise SystemExit(f"Repository missing: {REPO}")

    if OUTPUT.exists():
        raise SystemExit(
            f"Output already exists: {OUTPUT}\n"
            "Inspect it before attempting another extraction."
        )

    commit = run_git(
        "rev-parse", "--verify", "HEAD"
    ).decode().strip()

    print("Repository commit:", commit)

    tree = run_git(
        "ls-tree", "-r", "-z", "--full-tree", "HEAD"
    )

    records = tree.split(b"\0")

    selected = []

    for record in records:
        if not record:
            continue

        metadata, raw_path = record.split(b"\t", 1)

        fields = metadata.decode("ascii").split()

        if len(fields) != 3:
            continue

        mode, object_type, oid = fields

        if object_type != "blob":
            continue

        path = raw_path.decode("utf-8", errors="replace")
        parts = path.split("/")

        # Use only the repository's test split.
        if len(parts) < 3 or parts[0].lower() != "test":
            continue

        class_name = parts[1]
        filename = parts[-1]

        extension = PurePosixPath(filename).suffix.lower()

        if extension not in VALID_EXTENSIONS:
            continue

        class_lower = class_name.lower()

        # These crop species are already supported by AgriVision.
        if any(word in class_lower for word in EXCLUDED_CROP_WORDS):
            continue

        selected.append({
            "oid": oid,
            "path": path,
            "class": class_name,
            "filename": filename,
            "extension": extension,
        })

    print("Candidate unsupported-crop images:", len(selected))

    if not selected:
        raise SystemExit("No eligible images found.")

    OUTPUT.mkdir(parents=True, exist_ok=False)

    REPORT.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    extracted = 0
    invalid = 0

    for index, item in enumerate(selected, start=1):
        result = subprocess.run(
            [
                "git", "-C", str(REPO),
                "cat-file", "blob", item["oid"],
            ],
            capture_output=True,
            check=True,
        )

        content = result.stdout

        try:
            image = Image.open(
                __import__("io").BytesIO(content)
            )
            image.verify()
        except Exception:
            invalid += 1
            continue

        class_folder = safe_name(item["class"])

        class_output = OUTPUT / class_folder
        class_output.mkdir(parents=True, exist_ok=True)

        path_hash = hashlib.sha256(
            item["path"].encode("utf-8")
        ).hexdigest()[:12]

        filename = (
            f"{path_hash}_{safe_name(item['filename'])}"
        )

        destination = class_output / filename

        if destination.exists():
            raise SystemExit(
                f"Unexpected filename collision: {destination}"
            )

        destination.write_bytes(content)

        rows.append({
            "source_path": item["path"],
            "class": item["class"],
            "output_path": str(destination.relative_to(ROOT)),
            "sha256": hashlib.sha256(content).hexdigest(),
        })

        extracted += 1

        if index % 25 == 0:
            print(
                f"Processed {index}/{len(selected)} "
                f"| extracted={extracted} "
                f"| invalid={invalid}"
            )

    with REPORT.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "source_path",
                "class",
                "output_path",
                "sha256",
            ],
        )

        writer.writeheader()
        writer.writerows(rows)

    print("\nEXTRACTION COMPLETE")
    print("Repository commit:", commit)
    print("Candidates:", len(selected))
    print("Extracted:", extracted)
    print("Invalid images:", invalid)
    print("Output:", OUTPUT)
    print("Report:", REPORT)


if __name__ == "__main__":
    main()
