
from pathlib import Path
from collections import Counter, defaultdict
import csv
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

CSV_PATH = ROOT / "reports" / "knn_ood_predictions.csv"
JSON_PATH = ROOT / "reports" / "knn_ood_failure_audit.json"

PERCENTILE = 20


def main():
    if not CSV_PATH.exists():
        raise FileNotFoundError(CSV_PATH)

    with CSV_PATH.open(
        "r", newline="", encoding="utf-8-sig"
    ) as file:
        rows = list(csv.DictReader(file))

    calibration = [
        row for row in rows
        if row["dataset"] == "Calibration"
    ]

    heldout = [
        row for row in rows
        if row["dataset"] == "Supported_Heldout"
    ]

    ood = [
        row for row in rows
        if row["dataset"] == "PlantDoc_OOD"
    ]

    if not calibration or not heldout or not ood:
        raise RuntimeError("Missing evaluation records.")

    threshold = float(np.percentile(
        [float(row["knn_score"]) for row in calibration],
        PERCENTILE
    ))

    rejected_supported = [
        row for row in heldout
        if float(row["knn_score"]) < threshold
    ]

    accepted_ood = [
        row for row in ood
        if float(row["knn_score"]) >= threshold
    ]

    rejected_by_class = defaultdict(list)

    for row in rejected_supported:
        rejected_by_class[row["true_class"]].append(row)

    accepted_by_category = defaultdict(list)

    for row in accepted_ood:
        accepted_by_category[row["source_category"]].append(row)

    print("\nKNN FAILURE AUDIT")
    print("=================")
    print(f"Candidate threshold: {threshold:.6f}")
    print(f"Calibration percentile: {PERCENTILE}%")

    print("\nUNSUPPORTED IMAGES ACCEPTED")
    print("===========================")
    print("Total:", len(accepted_ood), "/", len(ood))

    for category, items in sorted(accepted_by_category.items()):
        print(f"{category}: {len(items)}")

    print("\nAccepted unsupported images, highest similarity first:")

    for row in sorted(
        accepted_ood,
        key=lambda item: float(item["knn_score"]),
        reverse=True
    ):
        print(
            f"{float(row['knn_score']):.4f} | "
            f"{row['source_category']} | "
            f"{row['model_class']} | "
            f"{row['knn_class']} | "
            f"{row['file']}"
        )

    print("\nSUPPORTED IMAGES REJECTED")
    print("=========================")
    print("Total:", len(rejected_supported), "/", len(heldout))

    for class_name in sorted(rejected_by_class):
        items = rejected_by_class[class_name]
        print(f"{class_name}: {len(items)}")

    print("\nLowest-scoring rejected supported images:")

    for row in sorted(
        rejected_supported,
        key=lambda item: float(item["knn_score"])
    )[:20]:
        print(
            f"{float(row['knn_score']):.4f} | "
            f"True: {row['true_class']} | "
            f"Classifier: {row['model_class']} | "
            f"kNN: {row['knn_class']} | "
            f"{row['file']}"
        )

    report = {
        "threshold": threshold,
        "calibration_percentile": PERCENTILE,
        "accepted_ood_count": len(accepted_ood),
        "rejected_supported_count": len(rejected_supported),
        "accepted_ood_by_category": {
            key: len(value)
            for key, value in sorted(accepted_by_category.items())
        },
        "rejected_supported_by_class": {
            key: len(value)
            for key, value in sorted(rejected_by_class.items())
        },
        "accepted_ood_examples": accepted_ood,
        "rejected_supported_examples": rejected_supported,
        "interpretation": (
            "Failure audit for exploratory kNN OOD evaluation. "
            "A rejected supported image is not necessarily a model "
            "classification error. An accepted unsupported image is "
            "not necessarily visually similar to a supported crop "
            "in a way that can be verified without image inspection."
        )
    }

    JSON_PATH.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\nAUDIT REPORT:", JSON_PATH)


if __name__ == "__main__":
    main()
