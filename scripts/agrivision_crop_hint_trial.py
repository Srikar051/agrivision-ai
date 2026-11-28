"""Compare unrestricted and crop-conditioned disease ranks on the same offline audit cases."""

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from agrivision_multicrop_pest_audit import condition_key, field_members


def compare(archive_path, predictor):
    label_crop = {
        label: condition_key(*label.split("___"))[0] for label in predictor.labels
    }
    per_label = {label: Counter() for label in predictor.labels}
    per_crop = defaultdict(Counter)
    counts = Counter()
    cross_crop_confusions = Counter()

    with ZipFile(archive_path) as archive, TemporaryDirectory() as temporary:
        mapping, splits = field_members(archive, predictor.labels)
        targets = {
            member: mapping[condition] for member, condition in splits["test"].items()
            if condition in mapping
        }
        if not targets:
            raise ValueError("No mapped test photos were found.")
        sizes = {archive.getinfo(member).file_size for member in targets}
        seen = {
            hashlib.sha256(archive.read(member)).digest()
            for split in ("train", "val") for member in splits[split]
            if archive.getinfo(member).file_size in sizes
        }
        unsupported = Counter(
            condition[0] for condition in splits["test"].values()
            if condition not in mapping and condition[0] in label_crop.values()
        )
        photo = Path(temporary) / "leaf"
        for member, expected in sorted(targets.items()):
            data = archive.read(member)
            checksum = hashlib.sha256(data).digest()
            if checksum in seen:
                continue
            seen.add(checksum)
            photo.write_bytes(data)
            scores = predictor.predict(photo, top_k=len(label_crop))["top_predictions"]
            ranked = [row["class_name"] for row in scores]
            if len(ranked) != len(label_crop) or set(ranked) != set(label_crop):
                raise ValueError(f"Incomplete model ranking for {member}.")
            crop = label_crop[expected]
            original = ranked[0]
            crop_hinted = next(label for label in ranked if label_crop[label] == crop)
            cross_crop = label_crop[original] != crop
            if cross_crop:
                cross_crop_confusions[crop, label_crop[original]] += 1
            case = {
                "cases": 1,
                "unrestricted_correct": int(original == expected),
                "crop_conditioned_correct": int(crop_hinted == expected),
                "cross_crop_errors": int(cross_crop),
                "errors_recovered": int(original != expected and crop_hinted == expected),
                "errors_within_crop": int(original != expected and not cross_crop),
            }
            for dest in (counts, per_crop[crop], per_label[expected]):
                dest.update(case)
    if not counts["cases"]:
        raise ValueError("No mapped cases remained after duplicate screening.")
    return {
        "scope": (
            "Counterfactual using the true host recorded in PlantSeg metadata. "
            "Uses the same image-only scores. No training or application changes."
        ),
        "overall": dict(counts),
        "per_label": {label: dict(row) for label, row in per_label.items()},
        "per_crop": {crop: dict(row) for crop, row in sorted(per_crop.items())},
        "cross_crop_confusions": [
            {"expected_crop": pair[0], "predicted_crop": pair[1], "cases": total}
            for pair, total in cross_crop_confusions.most_common()
        ],
        "unmapped_test_annotations_for_modeled_crops": dict(sorted(unsupported.items())),
    }


def check_reference(result, reference_path):
    reference = json.loads(reference_path.read_text(encoding="utf-8"))["disease"]
    if set(result["per_label"]) != set(reference["per_label"]):
        raise ValueError("The candidate label set differs from the original audit.")
    for label, ref in reference["per_label"].items():
        new = result["per_label"][label]
        if (new.get("cases", 0), new.get("unrestricted_correct", 0)) != (ref["cases"], ref["correct"]):
            raise ValueError(f"The unrestricted comparison differs for {label}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path, help="JSON from the earlier broad audit.")
    parser.add_argument("--plantseg", type=Path, default=Path.home() / "agrivision-datasets/plantseg/plantseg.zip")
    args = parser.parse_args()
    sys.path.insert(0, str(Path.cwd()))
    from integration.field_candidate_runtime_v1 import FieldCandidatePredictor

    result = compare(args.plantseg, FieldCandidatePredictor())
    check_reference(result, args.reference)
    print("PASS: unrestricted results match the prior audit per class.")
    for crop, row in [("Overall", result["overall"]), *result["per_crop"].items()]:
        print(f"{crop}: {row['unrestricted_correct']}/{row['cases']} unrestricted, "
              f"{row['crop_conditioned_correct']}/{row['cases']} with correct crop, "
              f"{row['cross_crop_errors']} cross-crop errors.")
    folder = Path("reports/submission_evidence")
    folder.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = folder / f"crop_hint_trial_{timestamp}.json"
    with path.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    print(f"Evidence: {path}")


if __name__ == "__main__":
    main()
