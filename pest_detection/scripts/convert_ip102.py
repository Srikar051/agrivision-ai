from pathlib import Path
from collections import Counter
import argparse
import json
import xml.etree.ElementTree as ET

import yaml
from PIL import Image

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True,
                        help="JSON with train, val and test filename stems")
    args = parser.parse_args()

    roots = list(args.root.rglob("Annotations"))
    roots = [p for p in roots if p.is_dir() and
             (p.parent / "JPEGImages").is_dir()]

    if len(roots) != 1:
        raise SystemExit(
            f"Expected exactly one VOC dataset; found {len(roots)}: {roots}"
        )

    annotation_dir = roots[0]
    image_dir = annotation_dir.parent / "JPEGImages"
    xml_files = sorted(annotation_dir.glob("*.xml"))
    if not xml_files:
        raise SystemExit("No VOC XML annotations found")

    splits = json.loads(args.splits.read_text())
    if set(splits) != {"train", "val", "test"}:
        raise SystemExit("Splits JSON must contain train, val, test")

    all_ids = [x for part in splits.values() for x in part]
    if len(all_ids) != len(set(all_ids)):
        raise SystemExit("Duplicate IDs across splits")

    xml_by_id = {p.stem: p for p in xml_files}
    missing = set(all_ids) - set(xml_by_id)
    if missing:
        raise SystemExit(f"Missing XML files: {sorted(missing)[:10]}")

    class_names = set()
    for stem in all_ids:
        tree = ET.parse(xml_by_id[stem])
        for obj in tree.findall(".//object"):
            name = obj.findtext("name")
            if not name:
                raise SystemExit(f"Missing object class in {stem}")
            class_names.add(name.strip())

    if any(
        not name.isdigit() or not 0 <= int(name) <= 101
        for name in class_names
    ):
        raise SystemExit("Expected numeric IP102 class IDs in 0..101")

    # Preserve original IDs; names are placeholders, not verified pest names.
    names = [f"ip102_{i:03d}" for i in range(102)]
    name_to_id = {name: int(name) for name in class_names}
    counts = Counter()

    # Validate all records before writing any output.
    records = []
    for split, ids in splits.items():
        for stem in ids:
            xml = xml_by_id[stem]
            root = ET.parse(xml).getroot()

            filename = root.findtext("filename")
            candidates = [image_dir / filename] if filename else []
            candidates += [
                image_dir / f"{stem}{ext}"
                for ext in (".jpg", ".JPG", ".jpeg", ".JPEG", ".png")
            ]
            image_path = next((p for p in candidates if p.is_file()), None)
            if image_path is None:
                raise SystemExit(f"Missing image for {stem}")

            with Image.open(image_path) as im:
                width, height = im.size
                im.verify()

            if width <= 0 or height <= 0:
                raise SystemExit(f"Invalid image dimensions: {stem}")

            labels = []
            for obj in root.findall("object"):
                name = obj.findtext("name").strip()
                box = obj.find("bndbox")
                if box is None:
                    raise SystemExit(f"Missing bounding box: {stem}")

                xmin = float(box.findtext("xmin"))
                ymin = float(box.findtext("ymin"))
                xmax = float(box.findtext("xmax"))
                ymax = float(box.findtext("ymax"))

                if not (0 <= xmin < xmax <= width and
                        0 <= ymin < ymax <= height):
                    raise SystemExit(f"Invalid box: {stem}")

                cx = (xmin + xmax) / (2 * width)
                cy = (ymin + ymax) / (2 * height)
                bw = (xmax - xmin) / width
                bh = (ymax - ymin) / height

                labels.append(
                    f"{name_to_id[name]} "
                    f"{cx:.8f} {cy:.8f} {bw:.8f} {bh:.8f}"
                )
                counts[name] += 1

            records.append((split, stem, image_path, labels))

    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit("Output directory is not empty; refusing overwrite")

    for split, stem, image_path, labels in records:
        image_out = args.output / "images" / split
        label_out = args.output / "labels" / split
        image_out.mkdir(parents=True, exist_ok=True)
        label_out.mkdir(parents=True, exist_ok=True)

        target = image_out / image_path.name
        if target.exists():
            raise SystemExit(f"Duplicate output filename: {target}")
        target.symlink_to(image_path.resolve())
        (label_out / f"{image_path.stem}.txt").write_text(
            "\n".join(labels) + ("\n" if labels else "")
        )

    config = {
        "path": str(args.output.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {i: name for i, name in enumerate(names)}
    }

    (args.output / "data.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False)
    )
    (args.output / "conversion_report.json").write_text(
        json.dumps({
            "images": {k: len(v) for k, v in splits.items()},
            "class_count": len(names),
            "box_counts": dict(counts),
            "split_source": str(args.splits.resolve())
        }, indent=2)
    )

    print("PASS: VOC to YOLO conversion")
    print("Classes:", len(names))
    print("Images:", {k: len(v) for k, v in splits.items()})
    print("Dataset:", args.output / "data.yaml")

if __name__ == "__main__":
    main()
