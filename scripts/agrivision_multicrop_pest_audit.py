"""Measure the existing AgriVision disease and pest models offline across classes."""

import argparse
import csv
import hashlib
import io
import json
import random
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile


@dataclass
class Counts:
    cases: int = 0
    correct: int = 0
    top_three: int = 0


@dataclass
class PestCounts:
    expected: int = 0
    predicted: int = 0
    matched: int = 0


def condition_key(crop, condition):
    original = " ".join(re.findall(r"[a-z0-9]+", crop.casefold()))
    host = {
        "corn maize": "corn",
        "maize": "corn",
        "pepper bell": "bell pepper",
        "cherry including sour": "cherry",
    }.get(original, original)
    condition = " ".join(re.findall(r"[a-z0-9]+", condition.casefold()))
    for prefix in (original, host):
        if prefix and condition.startswith(prefix + " "):
            condition = condition[len(prefix) + 1:]
            break
    if condition == "cercospora leaf spot gray leaf spot":
        condition = "gray leaf spot"
    return host, condition


def field_members(archive, labels):
    mapping = {condition_key(*label.split("___")): label for label in labels}
    if len(mapping) != len(labels):
        raise ValueError("Model labels did not map uniquely to PlantSeg.")
    members = set(archive.namelist())
    splits = {name: {} for name in ("train", "val", "test")}
    text = archive.read("plantseg/Metadata.csv").decode("utf-8-sig")
    for row in csv.DictReader(io.StringIO(text)):
        condition = condition_key(row["Plant"], row["Disease"])
        for split, found in splits.items():
            name = f"plantseg/images/{split}/{row['Name']}"
            if name in members:
                if name in found and condition != found[name]:
                    raise ValueError(f"Conflicting PlantSeg labels for {name}")
                found[name] = condition
    if not all(splits.values()):
        raise ValueError("Could not locate the PlantSeg train, validation, and test images.")
    return mapping, splits


def stratified_union(groups, limit, rng):
    selected = set()
    for _, members in sorted(groups.items()):
        ordered = sorted(members)
        chosen = ordered if not limit else rng.sample(ordered, min(limit, len(ordered)))
        selected.update(chosen)
    return sorted(selected)


def audit_disease(archive_path, predictor, records, unknown_cap, rng):
    counts = {label: Counts() for label in predictor.labels}
    crops = defaultdict(Counts)
    errors = Counter()
    unsupported = defaultdict(list)
    unknown_scores = []
    incorrect_scores = []
    exact_duplicates = 0

    with ZipFile(archive_path) as archive, TemporaryDirectory() as scratch:
        mapping, splits = field_members(archive, predictor.labels)
        for member, condition in splits["test"].items():
            if condition not in mapping:
                unsupported[condition].append(member)
        unknown_members = set(stratified_union(unsupported, unknown_cap, rng))
        targets = {
            member: condition for member, condition in splits["test"].items()
            if condition in mapping or member in unknown_members
        }
        candidate_sizes = {archive.getinfo(member).file_size for member in targets}
        # Exclude exact duplicates. Only equal-length files can share exact bytes.
        seen = {
            hashlib.sha256(archive.read(member)).digest()
            for split in ("train", "val") for member in splits[split]
            if archive.getinfo(member).file_size in candidate_sizes
        }
        member_path = Path(scratch) / "leaf"
        known_processed = 0
        for member in sorted(targets, key=lambda name: (targets[name] not in mapping, name)):
            condition = targets[member]
            label = mapping.get(condition)
            data = archive.read(member)
            digest = hashlib.sha256(data).digest()
            if digest in seen:
                exact_duplicates += 1
                continue
            seen.add(digest)
            member_path.write_bytes(data)
            top = predictor.predict(member_path, top_k=3)["top_predictions"]
            names = [item["class_name"] for item in top]
            score = top[0]["score"]
            if label is None:
                unknown_scores.append(score)
                continue
            correct = names[0] == label
            for row in (counts[label], crops[condition[0]]):
                row.cases += 1
                row.correct += correct
                row.top_three += label in names
            if not correct:
                errors[(label, names[0])] += 1
                incorrect_scores.append(score)
            known_processed += 1
            if known_processed % 100 == 0:
                print(f"  Disease processed {known_processed} mapped photos.", flush=True)

    if not known_processed:
        raise ValueError("No mapped disease test cases were evaluated.")
    measured = [row for row in counts.values() if row.cases]
    return {
        "model_labels": len(counts),
        "model_crops": len({label.split("___", 1)[0] for label in counts}),
        "evaluated_model_labels": len(measured),
        "evaluated_crops": len(crops),
        "exact_duplicate_photos_skipped": exact_duplicates,
        "mapped_photos": sum(row.cases for row in measured),
        "top_one_correct": sum(row.correct for row in measured),
        "top_three_correct": sum(row.top_three for row in measured),
        "macro_top_one": sum(row.correct / row.cases for row in measured) / len(measured),
        "per_label": {
            label: {**asdict(row), "sourced_catalog_entry": label in records}
            for label, row in sorted(counts.items())
        },
        "per_crop": {crop: asdict(row) for crop, row in sorted(crops.items())},
        "top_confusions": [
            {"expected": pair[0], "predicted": pair[1], "count": count}
            for pair, count in errors.most_common(20)
        ],
        "unsupported_field_conditions": {
            " | ".join(condition): len(members) for condition, members in sorted(unsupported.items())
        },
        "unsupported_photos_probed": len(unknown_scores),
        "unsupported_photos_with_top_score_at_least_0_90": sum(s >= 0.9 for s in unknown_scores),
        "incorrect_known_photos_with_top_score_at_least_0_90": sum(s >= 0.9 for s in incorrect_scores),
    }


def integer_class_id(value):
    label = str(value).removeprefix("ip102_")
    if not label.isdecimal():
        raise ValueError(f"Unexpected IP102 class ID {value!r}")
    index = int(label)
    if not 0 <= index < 102:
        raise ValueError(f"IP102 class outside 0 through 101: {value!r}")
    return index


def pest_test_annotations(root):
    split = root / "ImageSets/Main/test.txt"
    stems = sorted({
        line.split()[0] for line in split.read_text(encoding="utf-8").splitlines() if line.strip()
    })
    annotations = {}
    for stem in stems:
        xml_path = root / "Annotations" / f"{stem}.xml"
        source = ET.parse(xml_path).getroot()
        classes = {
            integer_class_id(obj.findtext("name", "").strip())
            for obj in source.findall("object")
        }
        if classes:
            annotations[stem] = classes
    if not annotations:
        raise ValueError(f"No labeled IP102 test images found in {split}.")
    return annotations, len(stems) - len(annotations)


def audit_pests(root, predict, per_class, rng):
    expected, no_labels = pest_test_annotations(root)
    groups = defaultdict(list)
    for stem, classes in expected.items():
        for class_id in classes:
            groups[class_id].append(stem)
    selected = stratified_union(groups, per_class, rng)
    counts = {class_id: PestCounts() for class_id in range(102)}
    detection_keys = set()
    for index, stem in enumerate(selected, 1):
        photo = root / "JPEGImages" / f"{stem}.jpg"
        detections = predict(photo.read_bytes())["detections"]
        predicted = {integer_class_id(item["class_id"]) for item in detections}
        for item in detections:
            detection_keys.update(item.keys())
        target = expected[stem]
        for class_id in target:
            counts[class_id].expected += 1
        for class_id in predicted:
            counts[class_id].predicted += 1
        for class_id in target & predicted:
            counts[class_id].matched += 1
        if index % 50 == 0:
            print(f"  Pest processed {index}/{len(selected)} held-out photos.", flush=True)

    return {
        "scope": "Image-level class presence, one occurrence per class and image. No box metric.",
        "official_test_images_with_annotations": len(expected),
        "official_test_images_without_annotations": no_labels,
        "annotated_classes_in_official_test": len(groups),
        "sample_images": len(selected),
        "sample_expected_occurrences": sum(row.expected for row in counts.values()),
        "sample_predicted_occurrences": sum(row.predicted for row in counts.values()),
        "sample_matched_occurrences": sum(row.matched for row in counts.values()),
        "per_class_id": {str(class_id): asdict(row) for class_id, row in counts.items()},
        "observed_detection_fields": sorted(detection_keys),
    }


def print_summary(disease, pests, records):
    total = disease["mapped_photos"]
    hits = disease["top_one_correct"]
    print(f"Disease: {hits}/{total} top-1 ({100 * hits / total:.1f}%).")
    print(
        f"Disease: {disease['evaluated_model_labels']}/{disease['model_labels']} labels and "
        f"{disease['evaluated_crops']}/{disease['model_crops']} crops had usable field test cases."
    )
    for crop, row in disease["per_crop"].items():
        print(f"  {crop}: {row['correct']}/{row['cases']} correct")
    missed = [label for label, row in disease["per_label"].items() if not row["cases"]]
    print(f"Disease labels without scored field examples: {', '.join(missed) or 'none'}")
    print(
        "Pest: "
        f"{pests['sample_matched_occurrences']}/{pests['sample_expected_occurrences']} "
        f"annotated class occurrences matched in {pests['sample_images']} held-out photos "
        f"({pests['annotated_classes_in_official_test']} classes in the official split)."
    )
    print(f"Sourced plans: {', '.join(sorted(records))}")


def main():
    root = Path.home() / "agrivision-datasets"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plantseg", type=Path, default=root / "plantseg/plantseg.zip")
    parser.add_argument("--ip102", type=Path,
                        default=root / "ip102_detection/Detection/VOC2007_prepared")
    parser.add_argument("--pest-per-class", type=int, default=5,
                        help="Sample count per class. Use 0 for the full official test split.")
    parser.add_argument("--unknown-per-condition", type=int, default=3,
                        help="Probe count per unmapped PlantSeg condition. Use 0 to probe all.")
    args = parser.parse_args()
    if min(args.pest_per_class, args.unknown_per_condition) < 0:
        parser.error("Sample limits must be nonnegative.")
    if not Path("integration/field_candidate_runtime_v1.py").is_file():
        parser.error("Run this command from the tested agrivision-main checkout.")
    if not args.plantseg.is_file() or not (args.ip102 / "ImageSets/Main/test.txt").is_file():
        parser.error("PlantSeg archive or prepared IP102 test split was not found.")

    # A script launched from Windows Downloads needs the WSL checkout on the import path.
    import sys
    sys.path.insert(0, str(Path.cwd()))

    from integration.field_candidate_runtime_v1 import FieldCandidatePredictor
    from integration.grounded_guidance_v1 import RECORDS
    from integration.pest_router_v1 import analyze_bytes

    print("Auditing all mapped PlantSeg test photos and sampling out-of-scope conditions.")
    disease = audit_disease(args.plantseg, FieldCandidatePredictor(), RECORDS,
                            args.unknown_per_condition, random.Random(42))
    print("Auditing a class-stratified sample of the official IP102 test split.")
    pests = audit_pests(args.ip102, analyze_bytes, args.pest_per_class, random.Random(42))
    report = {
        "seed": 42,
        "pest_sample_per_class": args.pest_per_class,
        "unknown_probe_per_condition": args.unknown_per_condition,
        "disease": disease,
        "pest": pests,
        "sourced_advisory_catalog_entries": sorted(RECORDS),
    }
    output = Path("reports/submission_evidence")
    output.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = output / f"multicrop_multipest_audit_{timestamp}.json"
    with path.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    print_summary(disease, pests, RECORDS)
    print(f"Evidence: {path}")


if __name__ == "__main__":
    main()
