
from pathlib import Path
from collections import defaultdict
import csv
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

INPUT_CSV = ROOT / "reports" / "knn_ood_predictions.csv"
OUTPUT_JSON = ROOT / "reports" / "classwise_knn_analysis.json"

PERCENTILES = [10, 20, 30]
MIN_CALIBRATION_SAMPLES = 20


def load_records():
    if not INPUT_CSV.exists():
        raise FileNotFoundError(
            f"Input report not found: {INPUT_CSV}"
        )

    with INPUT_CSV.open(
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as file:
        rows = list(csv.DictReader(file))

    records = []

    for row in rows:
        records.append({
            "dataset": row["dataset"],
            "true_class": row["true_class"],
            "source_category": row["source_category"],
            "model_class": row["model_class"],
            "knn_class": row["knn_class"],
            "knn_score": float(row["knn_score"]),
            "agreement": (
                row["agreement"].lower() == "true"
            )
        })

    return records


def build_class_thresholds(
    calibration,
    classes,
    percentile
):
    grouped = defaultdict(list)

    for row in calibration:
        grouped[row["knn_class"]].append(
            row["knn_score"]
        )

    all_scores = [
        row["knn_score"] for row in calibration
    ]

    if not all_scores:
        raise RuntimeError(
            "No calibration scores available."
        )

    global_threshold = float(
        np.percentile(all_scores, percentile)
    )

    thresholds = {}
    fallback_classes = []

    for class_name in classes:
        scores = grouped[class_name]

        if len(scores) >= MIN_CALIBRATION_SAMPLES:
            thresholds[class_name] = float(
                np.percentile(scores, percentile)
            )
        else:
            thresholds[class_name] = global_threshold
            fallback_classes.append(class_name)

    counts = {
        class_name: len(grouped[class_name])
        for class_name in classes
    }

    return (
        thresholds,
        counts,
        fallback_classes,
        global_threshold
    )


def evaluate_group(records, thresholds):
    accepted = [
        row for row in records
        if row["knn_score"] >= thresholds[row["knn_class"]]
    ]

    supported = [
        row for row in records
        if row["dataset"] == "Supported_Heldout"
    ]

    ood = [
        row for row in records
        if row["dataset"] == "PlantDoc_OOD"
    ]

    accepted_supported = [
        row for row in accepted
        if row["dataset"] == "Supported_Heldout"
    ]

    accepted_ood = [
        row for row in accepted
        if row["dataset"] == "PlantDoc_OOD"
    ]

    correct_classifier = sum(
        row["model_class"] == row["true_class"]
        for row in accepted_supported
    )

    correct_knn = sum(
        row["knn_class"] == row["true_class"]
        for row in accepted_supported
    )

    per_class = {}

    for class_name in sorted({
        row["true_class"] for row in supported
    }):
        class_rows = [
            row for row in supported
            if row["true_class"] == class_name
        ]

        class_accepted = [
            row for row in accepted_supported
            if row["true_class"] == class_name
        ]

        per_class[class_name] = {
            "total": len(class_rows),
            "accepted": len(class_accepted),
            "rejected": (
                len(class_rows) - len(class_accepted)
            ),
            "coverage_percent": round(
                100 * len(class_accepted) / len(class_rows),
                2
            ) if class_rows else None
        }

    ood_by_category = defaultdict(
        lambda: {"total": 0, "accepted": 0}
    )

    ood_by_prediction = defaultdict(
        lambda: {"total": 0, "accepted": 0}
    )

    for row in ood:
        category = row["source_category"]
        predicted = row["knn_class"]

        ood_by_category[category]["total"] += 1
        ood_by_prediction[predicted]["total"] += 1

        if row["knn_score"] >= thresholds[predicted]:
            ood_by_category[category]["accepted"] += 1
            ood_by_prediction[predicted]["accepted"] += 1

    return {
        "thresholds": thresholds,

        "supported_total": len(supported),
        "supported_accepted": len(accepted_supported),
        "supported_rejected": (
            len(supported) - len(accepted_supported)
        ),

        "supported_coverage_percent": round(
            100 * len(accepted_supported) / len(supported),
            2
        ) if supported else None,

        "accepted_supported_classifier_accuracy_percent": round(
            100 * correct_classifier / len(accepted_supported),
            2
        ) if accepted_supported else None,

        "accepted_supported_knn_accuracy_percent": round(
            100 * correct_knn / len(accepted_supported),
            2
        ) if accepted_supported else None,

        "supported_per_true_class": per_class,

        "ood_total": len(ood),
        "ood_accepted": len(accepted_ood),
        "ood_rejected": (
            len(ood) - len(accepted_ood)
        ),

        "ood_false_accept_rate_percent": round(
            100 * len(accepted_ood) / len(ood),
            2
        ) if ood else None,

        "ood_by_source_category": dict(
            ood_by_category
        ),

        "ood_by_knn_prediction": dict(
            ood_by_prediction
        )
    }


def main():
    records = load_records()

    calibration = [
        row for row in records
        if row["dataset"] == "Calibration"
    ]

    heldout = [
        row for row in records
        if row["dataset"] == "Supported_Heldout"
    ]

    ood = [
        row for row in records
        if row["dataset"] == "PlantDoc_OOD"
    ]

    if not calibration or not heldout or not ood:
        raise RuntimeError(
            "Missing one or more evaluation groups."
        )

    classes = sorted({
        row["knn_class"] for row in calibration
    })

    if len(classes) != 6:
        raise RuntimeError(
            f"Expected six predicted classes, found {len(classes)}"
        )

    results = []

    for percentile in PERCENTILES:

        (
            thresholds,
            counts,
            fallback_classes,
            global_threshold
        ) = build_class_thresholds(
            calibration,
            classes,
            percentile
        )

        result = evaluate_group(
            heldout + ood,
            thresholds
        )

        result["calibration_percentile"] = percentile
        result["calibration_predicted_class_counts"] = counts
        result["global_fallback_threshold"] = global_threshold
        result["fallback_classes"] = fallback_classes

        results.append(result)

    report = {
        "experiment": "Class-specific kNN OOD thresholds",

        "calibration_count": len(calibration),
        "heldout_supported_count": len(heldout),
        "plantdoc_ood_count": len(ood),

        "minimum_class_calibration_samples": (
            MIN_CALIBRATION_SAMPLES
        ),

        "fallback_policy": (
            "Use class-specific percentile threshold when "
            "calibration predictions are at least 20; "
            "otherwise use the global calibration threshold."
        ),

        "threshold_results": results,

        "method_note": (
            "Thresholds are calibrated separately using the "
            "kNN-predicted class on calibration data. "
            "The threshold applied to a query is selected "
            "using its kNN-predicted class."
        ),

        "limitations": [
            "Exploratory evaluation only.",
            "Class-specific calibration can be unstable with small samples.",
            "Calibration and held-out images come from the same dataset source.",
            "PlantDoc is a limited external sample.",
            "Do not deploy thresholds without broader independent testing."
        ]
    }

    OUTPUT_JSON.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\nCLASS-SPECIFIC KNN ANALYSIS")
    print("===========================")

    for result in results:

        print(
            f"\nCalibration percentile: "
            f"{result['calibration_percentile']}%"
        )

        print("\nCalibration sample counts:")

        for name, count in (
            result["calibration_predicted_class_counts"].items()
        ):
            print(f"{name}: {count}")

        print(
            "\nGlobal fallback threshold:",
            round(result["global_fallback_threshold"], 4)
        )

        print(
            "Classes using global fallback:",
            result["fallback_classes"]
        )

        print("\nClass-specific thresholds:")

        for name, threshold in result["thresholds"].items():
            print(f"{name}: {threshold:.4f}")

        print(
            "\nSupported coverage:",
            result["supported_coverage_percent"],
            "%"
        )

        print(
            "Supported accepted:",
            result["supported_accepted"],
            "/",
            result["supported_total"]
        )

        print("\nSupported coverage by true class:")

        for name, values in (
            result["supported_per_true_class"].items()
        ):
            print(
                f"{name}: {values['accepted']}/{values['total']} "
                f"({values['coverage_percent']}%)"
            )

        print(
            "\nAccepted supported classifier accuracy:",
            result[
                "accepted_supported_classifier_accuracy_percent"
            ],
            "%"
        )

        print(
            "Accepted supported kNN accuracy:",
            result[
                "accepted_supported_knn_accuracy_percent"
            ],
            "%"
        )

        print(
            "\nOOD false acceptance:",
            result["ood_false_accept_rate_percent"],
            "%"
        )

        print(
            "OOD accepted:",
            result["ood_accepted"],
            "/",
            result["ood_total"]
        )

        print("\nOOD acceptance by source category:")

        for name, values in sorted(
            result["ood_by_source_category"].items()
        ):
            print(
                f"{name}: {values['accepted']}/{values['total']}"
            )

    print("\nREPORT:", OUTPUT_JSON)
    print("\nCLASS-SPECIFIC KNN ANALYSIS COMPLETE")


if __name__ == "__main__":
    main()
