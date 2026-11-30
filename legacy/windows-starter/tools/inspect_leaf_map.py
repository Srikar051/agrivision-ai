import json
import hashlib
from pathlib import Path

ROOT = Path.home() / "Downloads" / "PlantVillage-Dataset-master" / "PlantVillage-Dataset-master"

FILES = [
    ROOT / "leaf-map.json",
    ROOT / "leaf_grouping" / "leaf-map.json",
]


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()


for path in FILES:
    print("\n" + "=" * 65)
    print("FILE:", path)
    print("=" * 65)

    if not path.exists():
        print("FILE NOT FOUND")
        continue

    print("SIZE:", path.stat().st_size)
    print("SHA256:", sha256(path))

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    print("TOP-LEVEL TYPE:", type(data).__name__)

    if isinstance(data, dict):
        print("TOP-LEVEL ENTRIES:", len(data))
        print("FIRST FIVE ENTRIES:")

        for i, (key, value) in enumerate(data.items()):
            if i == 5:
                break

            print("\nKEY:", repr(key))
            print("VALUE TYPE:", type(value).__name__)
            print("VALUE:", repr(value)[:500])

    elif isinstance(data, list):
        print("TOTAL ITEMS:", len(data))

        for item in data[:5]:
            print("\nITEM:", repr(item)[:500])

    else:
        print("VALUE:", repr(data)[:1000])