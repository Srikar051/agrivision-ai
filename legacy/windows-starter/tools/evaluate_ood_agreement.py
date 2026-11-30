
from pathlib import Path
import csv
import json

ROOT = Path(__file__).resolve().parents[1]

INPUT_CSV = ROOT / "reports" / "feature_ood_predictions.csv"
OUTPUT_JSON = ROOT / "reports" / "ood_agreement_analysis.json"

PERCENTILES = [5, 10, 20]


def load_records():
    if not INPUT_CSV.exists():
        raise FileNotFoundError(INPUT_CSV)

    with INPUT_CSV.open(
        "r", newline="", encoding="utf-8-sig"
    ) as file:
        rows = list(csv.DictReader(file))

    records = []

    for row in rows:
        records.append({
            "dataset": row["dataset"],
            "true_class": row["true_class"],
            "model_class": row["model_top1_class"],
            "model_score": float(row["model_top1_score"]),
            "centroid_class": row["nearest_centroid_class"],
            "similarity": float(
                row["nearest_centroid_similarity"]
            ),
            "agreement": (
                row["model_top1_class"]
                == row["nearest_centroid_class"]
            )
        })

    return records


def metrics(records, threshold, agreement_required):
    accepted = [
        row for row in records
        if row["similarity"] >= threshold
        and (
            row["agreement"] or not agreement_required
        )
    ]

    rejected = len(records) - len(accepted)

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

    correct = sum(
        row["model_class"] == row["true_class"]
        for row in accepted_supported
    )

    return {
        "threshold": round(threshold, 6),
        "agreement_required": agreement_required,
        "supported_total": len(supported),
        "supported_accepted": len(accepted_supported),
        "supported_rejected": (
            len(supported) - len(accepted_supported)
        ),
        "supported_coverage_percent": round(
            100 * len(accepted_supported) / len(supported), 2
        ) if supported else None,
        "classifier_accuracy_among_accepted_percent": round(
            100 * correct / len(accepted_supported), 2
        ) if accepted_supported else None,
        "ood_total": len(ood),
        "ood_accepted": len(accepted_ood),
        "ood_rejected": len(ood) - len(accepted_ood),
        "ood_false_accept_rate_percent": round(
            100 * len(accepted_ood) / len(ood), 2
        ) if ood else None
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
        raise RuntimeError("Missing one or more evaluation groups.")

    calibration_scores = [
        row["similarity"] for row in calibration
    ]

    agreement_counts = {}

    for name, group in [
        ("Calibration", calibration),
        ("Supported_Heldout", heldout),
        ("PlantDoc_OOD", ood)
    ]:
        matches = sum(row["agreement"] for row in group)

        agreement_counts[name] = {
            "total": len(group),
            "agreement": matches,
            "disagreement": len(group) - matches,
            "agreement_percent": round(
                100 * matches / len(group), 2
            )
        }

    results = []

    for percentile in PERCENTILES:
        threshold = sorted(calibration_scores)[
            max(
                0,
                min(
                    len(calibration_scores) - 1,
                    int(
                        (percentile / 100)
                        * (len(calibration_scores) - 1)
                    )
                )
            )
        ]

        for agreement_required in [False, True]:
            result = metrics(
                heldout + ood,
                threshold,
                agreement_required
            )

            result["calibration_percentile"] = percentile
            results.append(result)

    report = {
        "experiment": "Classifier and centroid agreement",
        "input": str(INPUT_CSV.relative_to(ROOT)),
        "calibration_count": len(calibration),
        "heldout_count": len(heldout),
        "ood_count": len(ood),
        "class_agreement": agreement_counts,
        "threshold_results": results,
        "limitations": [
            "Exploratory evaluation only.",
            "Agreement is not proof of a correct diagnosis.",
            "The PlantDoc sample is limited.",
            "Thresholds require independent validation before deployment."
        ]
    }

    OUTPUT_JSON.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\nCLASSIFIER-CENTROID AGREEMENT")
    print("=============================")

    for name, values in agreement_counts.items():
        print(
            f"{name}: {values['agreement']}/{values['total']} "
            f"agree ({values['agreement_percent']}%)"
        )

    print("\nTHRESHOLD COMPARISON")
    print("===================")

    for result in results:
        print(
            f"\nCalibration percentile: "
            f"{result['calibration_percentile']}%"
            f"\nThreshold: {result['threshold']:.4f}"
            f"\nAgreement required: "
            f"{result['agreement_required']}"
            f"\nSupported coverage: "
            f"{result['supported_coverage_percent']}%"
            f"\nAccepted supported accuracy: "
            f"{result['classifier_accuracy_among_accepted_percent']}%"
            f"\nOOD false acceptance: "
            f"{result['ood_false_accept_rate_percent']}%"
            f"\nOOD accepted: "
            f"{result['ood_accepted']}/{result['ood_total']}"
        )

    print("\nReport:", OUTPUT_JSON)


if __name__ == "__main__":
    main()
