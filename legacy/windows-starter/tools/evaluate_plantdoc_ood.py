
from pathlib import Path
from collections import Counter, defaultdict
import csv
import hashlib
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PIL import Image
from app.predictor import PlantDiseasePredictor

DATASET = (
    ROOT / "datasets" / "external"
    / "PlantDoc-Extracted" / "unsupported_crops"
)

REPORT_DIR = ROOT / "reports"
CSV_REPORT = REPORT_DIR / "plantdoc_ood_predictions.csv"
JSON_REPORT = REPORT_DIR / "plantdoc_ood_summary.json"
MODEL_PATH = ROOT / "models" / "plant_disease_model.pth"

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def confidence_band(score):
    if score < 0.40:
        return "below_40"
    if score < 0.60:
        return "40_to_59"
    if score < 0.80:
        return "60_to_79"
    return "80_or_above"

def main():
    if not DATASET.exists():
        raise SystemExit(f"Dataset not found: {DATASET}")

    if not MODEL_PATH.exists():
        raise SystemExit(f"Model checkpoint not found: {MODEL_PATH}")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    predictor = PlantDiseasePredictor()

    if not predictor.ready:
        raise RuntimeError(
            f"Model failed to load: {predictor.error_message}"
        )

    images = sorted(
        path for path in DATASET.rglob("*")
        if path.is_file()
        and path.suffix.lower() in EXTENSIONS
    )

    if not images:
        raise SystemExit("No supported image files found.")

    rows = []
    errors = []
    category_counts = Counter()
    prediction_counts = Counter()
    confidence_counts = Counter()
    category_predictions = defaultdict(Counter)

    start_time = time.perf_counter()

    for index, path in enumerate(images, start=1):
        category = path.parent.name
        category_counts[category] += 1

        row = {
            "file": str(path.relative_to(ROOT)),
            "source_category": category,
            "top1_class": "",
            "top1_score": "",
            "top2_class": "",
            "top2_score": "",
            "top3_class": "",
            "top3_score": "",
            "top1_top2_margin": "",
            "confidence_band": "",
            "status": "error",
            "error": ""
        }

        try:
            with Image.open(path) as image:
                processed_image, tensor = predictor.preprocess(image)

            results = predictor.predict(tensor)

            if not isinstance(results, list) or not results:
                raise ValueError("Model returned empty or invalid predictions.")

            top = results[0]
            second = results[1] if len(results) > 1 else None
            third = results[2] if len(results) > 2 else None

            top1_score = float(top["score"])
            top2_score = float(second["score"]) if second else None

            if not 0.0 <= top1_score <= 1.0:
                raise ValueError("Invalid top-1 score.")

            if second and not 0.0 <= top2_score <= 1.0:
                raise ValueError("Invalid top-2 score.")

            margin = (
                top1_score - top2_score
                if top2_score is not None else None
            )

            band = confidence_band(top1_score)

            row.update({
                "top1_class": top["class_name"],
                "top1_score": round(top1_score, 6),
                "top2_class": second["class_name"] if second else "",
                "top2_score": round(top2_score, 6) if second else "",
                "top3_class": third["class_name"] if third else "",
                "top3_score": round(float(third["score"]), 6) if third else "",
                "top1_top2_margin": round(margin, 6) if margin is not None else "",
                "confidence_band": band,
                "status": "success",
                "error": ""
            })

            prediction_counts[top["class_name"]] += 1
            confidence_counts[band] += 1
            category_predictions[category][top["class_name"]] += 1

        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
            errors.append({
                "file": row["file"],
                "error": row["error"]
            })

        rows.append(row)

        if index % 10 == 0 or index == len(images):
            print(f"Processed {index}/{len(images)} images")

    elapsed = time.perf_counter() - start_time

    fields = [
        "file",
        "source_category",
        "top1_class",
        "top1_score",
        "top2_class",
        "top2_score",
        "top3_class",
        "top3_score",
        "top1_top2_margin",
        "confidence_band",
        "status",
        "error"
    ]

    with CSV_REPORT.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    successful = sum(row["status"] == "success" for row in rows)

    summary = {
        "evaluation": "PlantDoc exploratory OOD evaluation",
        "dataset": str(DATASET.relative_to(ROOT)),
        "model": str(MODEL_PATH.relative_to(ROOT)),
        "model_sha256": sha256_file(MODEL_PATH),
        "device": str(predictor.device),
        "model_classes": predictor.classes,
        "total_images": len(images),
        "successful_predictions": successful,
        "failed_predictions": len(errors),
        "elapsed_seconds": round(elapsed, 3),
        "average_seconds_per_image": (
            round(elapsed / successful, 4) if successful else None
        ),
        "source_category_counts": dict(sorted(category_counts.items())),
        "predicted_class_counts": dict(sorted(prediction_counts.items())),
        "confidence_band_counts": dict(sorted(confidence_counts.items())),
        "category_prediction_counts": {
            category: dict(sorted(counts.items()))
            for category, counts in sorted(category_predictions.items())
        },
        "errors": errors,
        "interpretation_note": (
            "All evaluated images belong to categories outside the model's "
            "six trained classes. Scores are model softmax outputs, not "
            "calibrated probabilities. Confidence bands are descriptive "
            "only and are not validated OOD rejection thresholds. "
            "This exploratory dataset does not establish production OOD "
            "performance."
        )
    }

    JSON_REPORT.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print("\nPLANTDOC OOD EVALUATION")
    print("=======================")
    print("Total images:", len(images))
    print("Successful predictions:", successful)
    print("Failed predictions:", len(errors))
    print("Elapsed seconds:", round(elapsed, 3))

    print("\nPredicted class counts:")
    for name, count in sorted(prediction_counts.items()):
        print(f"{name}: {count}")

    print("\nConfidence bands:")
    for name in ["below_40", "40_to_59", "60_to_79", "80_or_above"]:
        print(f"{name}: {confidence_counts[name]}")

    print("\nCSV report:", CSV_REPORT)
    print("JSON summary:", JSON_REPORT)

    if errors:
        print("\nFirst errors:")
        for item in errors[:5]:
            print(item)

if __name__ == "__main__":
    main()
