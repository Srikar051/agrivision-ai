
from huggingface_hub import HfApi
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)

REPO_ID = "uqtwei2/PlantWild"

api = HfApi()

print("Inspecting official PlantWild repository...")
print("No dataset images will be downloaded.\n")

info = api.dataset_info(REPO_ID)
files = api.list_repo_files(
    repo_id=REPO_ID,
    repo_type="dataset"
)

print("Repository:", REPO_ID)
print("Revision:", info.sha)
print("Total repository files:", len(files))

print("\nRepository file listing:")
for path in files:
    print(" ", path)

report = {
    "repository": REPO_ID,
    "revision": info.sha,
    "files": files,
}

output = REPORTS / "plantwild_repository_inventory.json"

with output.open("w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)

print("\nInventory saved:", output)
print("INSPECTION COMPLETE")
