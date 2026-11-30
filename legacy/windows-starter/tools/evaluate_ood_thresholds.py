
from pathlib import Path
from collections import Counter
import csv
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PIL import Image
from app.predictor import PlantDiseasePredictor

SUPPORTED_DIR = ROOT / "dataset_leafsafe" / "val"
OOD_CSV = ROOT / "reports" / "plantdoc_ood_predictions.csv"

OUTPUT_CSV = ROOT / "reports" / "supported_validation_predictions.csv"
OUTPUT_JSON = ROOT / "reports" / "ood_threshold_analysis.json"

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
THRESHOLDS = [0.40, 0.50, 0.60, 0.70, 0.80]


def evaluate_supported(predictor):
    if not SUPPORTED_DIR.exists():
        raise FileNotFoundError(
            f"Supported validation directory not found: {SUPPORTED_DIR}"
        )

    images = sorted(
        path for path in SUPPORTED_DIR.rglob("*")
        if path.is_file()
        and path.suffix.lower() in EXTENSIONS
    )

    if not images:
        raise RuntimeError("No supported validation images found.")

    rows = []
    errors = []

    start = time.perf_counter()

    for index, path in enumerate(images, start=1):
        true_class = path.parent.name

        try:
            with Image.open(path) as image:
                _, tensor = predictor.preprocess(image)

            results = predictor.predict(tensor)

            if not results:
                raise ValueError("Empty model prediction.")

            top = results[0]

            rows.append({
                "file": str(path.relative_to(ROOT)),
                "true_class": true_class,
                "predicted_class": top["class_name"],
                "top1_score": float(top["score"]),
                "correct": top["class_name"] == true_class,
                "status": "success"
            })

        except Exception as exc:
            errors.append({
                "file": str(path.relative_to(ROOT)),
                "error": f"{type(exc).__name__}: {exc}"
            })

        if index % 100 == 0 or index == len(images):
            print(f"Supported images: {index}/{len(images)}")

    elapsed = time.perf_counter() - start

    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "file", "true_class", "predicted_class",
                "top1_score", "correct", "status"
            ]
        )
        writer.writeheader()
        writer.writerows(rows)

    return rows, errors, elapsed


def load_ood_predictions():
    if not OOD_CSV.exists():
        raise FileNotFoundError(
            f"PlantDoc OOD report not found: {OOD_CSV}"
        )

    with OOD_CSV.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        rows = list(reader)

    successful = [
        row for row in rows
        if row.get("status") == "success"
        and row.get("top1_score", "").strip()
    ]

    return [
        {
            "file": row["file"],
            "source_category": row["source_category"],
            "score": float(row["top1_score"])
        }
        for row in successful
    ]


def threshold_analysis(supported, ood):
    output = []

    for threshold in THRESHOLDS:
        accepted_supported = [
            row for row in supported
            if row["top1_score"] >= threshold
        ]

        rejected_supported = len(supported) - len(accepted_supported)

        correct_accepted = sum(
            row["correct"] for row in accepted_supported
        )

        accepted_ood = [
            row for row in ood
            if row["score"] >= threshold
        ]

        output.append({
            "threshold": threshold,
            "supported_total": len(supported),
            "supported_accepted": len(accepted_supported),
            "supported_rejected": rejected_supported,
            "supported_coverage_percent": round(
                100 * len(accepted_supported) / len(supported), 2
            ) if supported else 0,
            "accuracy_among_accepted_supported_percent": round(
                100 * correct_accepted / len(accepted_supported), 2
            ) if accepted_supported else None,
            "unsupported_total": len(ood),
            "unsupported_accepted": len(accepted_ood),
            "unsupported_rejected": len(ood) - len(accepted_ood),
            "unsupported_false_accept_rate_percent": round(
                100 * len(accepted_ood) / len(ood), 2
            ) if ood else None
        })

    return output


def main():
    predictor = PlantDiseasePredictor()

    if not predictor.ready:
        raise RuntimeError(
            f"Model failed to load: {predictor.error_message}"
        )

    print("Evaluating supported Potato/Tomato validation images...")
    supported, errors, elapsed = evaluate_supported(predictor)

    print("\nLoading PlantDoc OOD results...")
    ood = load_ood_predictions()

    results = threshold_analysis(supported, ood)

    correct_total = sum(row["correct"] for row in supported)
    accuracy = (
        100 * correct_total / len(supported)
        if supported else 0
    )

    per_class = {}

    for class_name in predictor.classes:
        class_rows = [
            row for row in supported
            if row["true_class"] == class_name
        ]

        if class_rows:
            class_correct = sum(row["correct"] for row in class_rows)
            per_class[class_name] = {
                "total": len(class_rows),
                "correct": class_correct,
                "accuracy_percent": round(
                    100 * class_correct / len(class_rows), 2
                ),
                "mean_top1_score": round(
                    sum(row["top1_score"] for row in class_rows)
                    / len(class_rows),
                    4
                )
            }

    report = {
        "model_classes": predictor.classes,
        "model_device": str(predictor.device),
        "supported_dataset": str(SUPPORTED_DIR.relative_to(ROOT)),
        "ood_dataset_report": str(OOD_CSV.relative_to(ROOT)),
        "supported_total": len(supported),
        "supported_errors": errors,
        "supported_accuracy_percent": round(accuracy, 2),
        "supported_inference_seconds": round(elapsed, 3),
        "supported_per_class": per_class,
        "threshold_comparison": results,
        "interpretation": (
            "Exploratory threshold analysis only. Softmax scores are not "
            "calibrated probabilities. The validation split and PlantDoc "
            "sample do not establish production OOD performance. "
            "Do not deploy a rejection threshold based on this experiment "
            "alone."
        )
    }

    OUTPUT_JSON.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\nSUPPORTED VALIDATION")
    print("====================")
    print("Images:", len(supported))
    print("Correct:", correct_total)
    print("Accuracy:", f"{accuracy:.2f}%")
    print("Errors:", len(errors))

    print("\nPER-CLASS RESULTS")
    print("=================")
    for name, values in per_class.items():
        print(
            f"{name}: {values['correct']}/{values['total']} "
            f"({values['accuracy_percent']}%), "
            f"mean score={values['mean_top1_score']}"
        )

    print("\nTHRESHOLD COMPARISON")
    print("====================")

    for item in results:
        print(
            f"\nThreshold: {item['threshold']:.0%}"
            f"\n  Supported coverage: "
            f"{item['supported_coverage_percent']}%"
            f"\n  Accepted supported accuracy: "
            f"{item['accuracy_among_accepted_supported_percent']}"
            f"\n  Unsupported false acceptance: "
            f"{item['unsupported_false_accept_rate_percent']}%"
            f"\n  Unsupported images accepted: "
            f"{item['unsupported_accepted']}/{item['unsupported_total']}"
        )

    print("\nReports:")
    print(OUTPUT_CSV)
    print(OUTPUT_JSON)


if __name__ == "__main__":
    main()
