
import json
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

REPO = "uqtwei2/PlantWild"
REVISION = "527a72eb8f00c95e41698bb09d982c7d4625dce3"

api = HfApi()

print("PLANTWILD ARCHIVE INSPECTION")
print("=" * 45)

info = api.dataset_info(
    repo_id=REPO,
    revision=REVISION,
    files_metadata=True,
)

archives = []

for sibling in info.siblings or []:
    name = sibling.rfilename

    if not name.lower().endswith(".zip"):
        continue

    size = sibling.size

    archives.append({
        "name": name,
        "size_bytes": size,
        "size_gb": round(size / (1024 ** 3), 3)
        if size is not None else None,
    })

    print(f"\nArchive: {name}")
    print(
        "Size:",
        f"{size / (1024 ** 3):.3f} GiB"
        if size is not None else "Unknown"
    )

print("\nDownloading README only...")

readme_path = hf_hub_download(
    repo_id=REPO,
    filename="README.md",
    repo_type="dataset",
    revision=REVISION,
)

readme = Path(readme_path).read_text(
    encoding="utf-8",
    errors="replace",
)

print("\nREADME CONTENT")
print("=" * 45)
print(readme[:12000])

report = {
    "repository": REPO,
    "revision": REVISION,
    "archives": archives,
    "readme": readme,
}

output = REPORT_DIR / "plantwild_archive_inspection.json"

output.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8",
)

print("\nReport saved:", output)
print("INSPECTION COMPLETE")
