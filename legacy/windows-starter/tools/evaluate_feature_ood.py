
from pathlib import Path
from collections import defaultdict
import csv
import json
import random
import sys
import time

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.predictor import PlantDiseasePredictor

TRAIN_DIR = ROOT / "dataset_leafsafe" / "train"
VAL_DIR = ROOT / "dataset_leafsafe" / "val"
OOD_DIR = (
    ROOT / "datasets" / "external"
    / "PlantDoc-Extracted" / "unsupported_crops"
)

REPORT_DIR = ROOT / "reports"
CSV_PATH = REPORT_DIR / "feature_ood_predictions.csv"
JSON_PATH = REPORT_DIR / "feature_ood_summary.json"

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
BATCH_SIZE = 16
SEED = 42
CALIBRATION_FRACTION = 0.50
CALIBRATION_PERCENTILES = [5, 10, 20]


def get_images(directory):
    return sorted(
        path for path in directory.rglob("*")
        if path.is_file()
        and path.suffix.lower() in EXTENSIONS
    )


def extract_batch(predictor, paths):
    tensors = []

    for path in paths:
        with Image.open(path) as image:
            _, tensor = predictor.preprocess(image)
        tensors.append(tensor.squeeze(0))

    batch = torch.stack(tensors).to(predictor.device)

    with torch.inference_mode():
        features = predictor.model.features(batch)
        pooled = predictor.model.avgpool(features)
        embeddings = torch.flatten(pooled, 1)

        logits = predictor.model.classifier(embeddings)
        probabilities = torch.softmax(logits, dim=1)

        embeddings = torch.nn.functional.normalize(
            embeddings, p=2, dim=1
        )

    if not torch.isfinite(embeddings).all():
        raise RuntimeError("Non-finite feature embeddings detected.")

    if not torch.isfinite(probabilities).all():
        raise RuntimeError("Non-finite model probabilities detected.")

    return (
        embeddings.cpu().numpy(),
        probabilities.cpu().numpy()
    )


def batches(paths, batch_size):
    for start in range(0, len(paths), batch_size):
        yield paths[start:start + batch_size]


def build_training_centroids(predictor):
    class_sums = defaultdict(lambda: None)
    class_counts = defaultdict(int)

    paths = get_images(TRAIN_DIR)

    if not paths:
        raise RuntimeError("No training images found.")

    print(f"\nExtracting training features: {len(paths)} images")

    for batch_number, batch_paths in enumerate(
        batches(paths, BATCH_SIZE), start=1
    ):
        embeddings, _ = extract_batch(predictor, batch_paths)

        for path, embedding in zip(batch_paths, embeddings):
            class_name = path.parent.name

            if class_name not in predictor.classes:
                raise ValueError(
                    f"Unknown training class: {class_name}"
                )

            if class_sums[class_name] is None:
                class_sums[class_name] = np.zeros(
                    embedding.shape, dtype=np.float64
                )

            class_sums[class_name] += embedding
            class_counts[class_name] += 1

        if batch_number % 20 == 0:
            print(
                f"Training batches processed: {batch_number}"
            )

    centroids = {}

    for class_name in predictor.classes:
        if class_counts[class_name] == 0:
            raise RuntimeError(
                f"No training embeddings for {class_name}"
            )

        mean = class_sums[class_name] / class_counts[class_name]
        norm = np.linalg.norm(mean)

        if norm == 0 or not np.isfinite(norm):
            raise RuntimeError(
                f"Invalid centroid for {class_name}"
            )

        centroids[class_name] = mean / norm

    return centroids, dict(class_counts)


def extract_records(predictor, paths, centroids, dataset_name):
    records = []

    for batch_number, batch_paths in enumerate(
        batches(paths, BATCH_SIZE), start=1
    ):
        embeddings, probabilities = extract_batch(
            predictor, batch_paths
        )

        for path, embedding, probs in zip(
            batch_paths, embeddings, probabilities
        ):
            similarities = {
                class_name: float(np.dot(embedding, centroid))
                for class_name, centroid in centroids.items()
            }

            nearest_class = max(
                similarities, key=similarities.get
            )

            model_index = int(np.argmax(probs))
            model_class = predictor.classes[model_index]

            records.append({
                "dataset": dataset_name,
                "file": str(path.relative_to(ROOT)),
                "true_class": (
                    path.parent.name
                    if dataset_name != "PlantDoc_OOD"
                    else ""
                ),
                "source_category": (
                    path.parent.name
                    if dataset_name == "PlantDoc_OOD"
                    else ""
                ),
                "model_top1_class": model_class,
                "model_top1_score": float(probs[model_index]),
                "nearest_centroid_class": nearest_class,
                "nearest_centroid_similarity": similarities[
                    nearest_class
                ],
                "similarity_by_class": similarities
            })

        if batch_number % 20 == 0:
            print(
                f"{dataset_name}: batches processed "
                f"{batch_number}"
            )

    return records


def split_validation(paths):
    grouped = defaultdict(list)

    for path in paths:
        grouped[path.parent.name].append(path)

    rng = random.Random(SEED)
    calibration = []
    heldout = []

    for class_name in sorted(grouped):
        class_paths = sorted(grouped[class_name])
        rng.shuffle(class_paths)

        split_index = int(
            len(class_paths) * CALIBRATION_FRACTION
        )

        calibration.extend(class_paths[:split_index])
        heldout.extend(class_paths[split_index:])

    return sorted(calibration), sorted(heldout)


def evaluate_thresholds(calibration, heldout, ood):
    calibration_scores = [
        row["nearest_centroid_similarity"]
        for row in calibration
    ]

    results = []

    for percentile in CALIBRATION_PERCENTILES:
        threshold = float(
            np.percentile(calibration_scores, percentile)
        )

        accepted_calibration = [
            row for row in calibration
            if row["nearest_centroid_similarity"] >= threshold
        ]

        accepted_heldout = [
            row for row in heldout
            if row["nearest_centroid_similarity"] >= threshold
        ]

        accepted_ood = [
            row for row in ood
            if row["nearest_centroid_similarity"] >= threshold
        ]

        correct_accepted = sum(
            row["model_top1_class"] == row["true_class"]
            for row in accepted_heldout
        )

        results.append({
            "calibration_percentile": percentile,
            "cosine_similarity_threshold": threshold,
            "calibration_coverage_percent": round(
                100 * len(accepted_calibration) / len(calibration), 2
            ),
            "heldout_supported_total": len(heldout),
            "heldout_supported_accepted": len(accepted_heldout),
            "heldout_supported_coverage_percent": round(
                100 * len(accepted_heldout) / len(heldout), 2
            ) if heldout else None,
            "heldout_accuracy_among_accepted_percent": round(
                100 * correct_accepted / len(accepted_heldout), 2
            ) if accepted_heldout else None,
            "ood_total": len(ood),
            "ood_accepted": len(accepted_ood),
            "ood_false_accept_rate_percent": round(
                100 * len(accepted_ood) / len(ood), 2
            ) if ood else None
        })

    return results


def main():
    start = time.perf_counter()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    predictor = PlantDiseasePredictor()

    if not predictor.ready:
        raise RuntimeError(predictor.error_message)

    train_paths = get_images(TRAIN_DIR)
    val_paths = get_images(VAL_DIR)
    ood_paths = get_images(OOD_DIR)

    if not train_paths or not val_paths or not ood_paths:
        raise RuntimeError(
            "One or more required datasets are empty."
        )

    print("MODEL DEVICE:", predictor.device)
    print("MODEL CLASSES:", predictor.classes)
    print("TRAIN IMAGES:", len(train_paths))
    print("VALIDATION IMAGES:", len(val_paths))
    print("PLANTDOC OOD IMAGES:", len(ood_paths))

    centroids, centroid_counts = build_training_centroids(
        predictor
    )

    calibration_paths, heldout_paths = split_validation(
        val_paths
    )

    print("\nCALIBRATION IMAGES:", len(calibration_paths))
    print("HELD-OUT SUPPORTED IMAGES:", len(heldout_paths))

    calibration = extract_records(
        predictor, calibration_paths, centroids, "Calibration"
    )

    heldout = extract_records(
        predictor, heldout_paths, centroids, "Supported_Heldout"
    )

    ood = extract_records(
        predictor, ood_paths, centroids, "PlantDoc_OOD"
    )

    threshold_results = evaluate_thresholds(
        calibration, heldout, ood
    )

    all_records = calibration + heldout + ood

    fields = [
        "dataset",
        "file",
        "true_class",
        "source_category",
        "model_top1_class",
        "model_top1_score",
        "nearest_centroid_class",
        "nearest_centroid_similarity"
    ]

    with CSV_PATH.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()

        for row in all_records:
            writer.writerow({
                key: row[key] for key in fields
            })

    supported_correct = sum(
        row["model_top1_class"] == row["true_class"]
        for row in heldout
    )

    centroid_correct = sum(
        row["nearest_centroid_class"] == row["true_class"]
        for row in heldout
    )

    report = {
        "experiment": "EfficientNet-B0 feature-space OOD baseline",
        "method": "L2-normalized embeddings and class centroid cosine similarity",
        "model_device": str(predictor.device),
        "model_classes": predictor.classes,
        "training_images": len(train_paths),
        "training_centroid_counts": centroid_counts,
        "calibration_images": len(calibration),
        "heldout_supported_images": len(heldout),
        "plantdoc_ood_images": len(ood),
        "heldout_model_accuracy_percent": round(
            100 * supported_correct / len(heldout), 2
        ),
        "heldout_nearest_centroid_class_accuracy_percent": round(
            100 * centroid_correct / len(heldout), 2
        ),
        "threshold_results": threshold_results,
        "elapsed_seconds": round(time.perf_counter() - start, 2),
        "limitations": [
            "This is an exploratory centroid-based OOD baseline.",
            "Centroid similarity is not a calibrated probability.",
            "A single centroid may not represent all within-class variation.",
            "PlantDoc is a limited external evaluation sample.",
            "Do not deploy thresholds without broader independent testing."
        ]
    }

    JSON_PATH.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\nFEATURE OOD EVALUATION")
    print("======================")
    print(
        "Held-out classifier accuracy:",
        report["heldout_model_accuracy_percent"], "%"
    )
    print(
        "Held-out centroid class accuracy:",
        report["heldout_nearest_centroid_class_accuracy_percent"], "%"
    )

    print("\nTHRESHOLD RESULTS")
    print("=================")

    for result in threshold_results:
        print(
            f"\nCalibration percentile: "
            f"{result['calibration_percentile']}%"
            f"\nCosine threshold: "
            f"{result['cosine_similarity_threshold']:.4f}"
            f"\nHeld-out supported coverage: "
            f"{result['heldout_supported_coverage_percent']}%"
            f"\nOOD false acceptance: "
            f"{result['ood_false_accept_rate_percent']}%"
            f"\nAccepted OOD images: "
            f"{result['ood_accepted']}/{result['ood_total']}"
        )

    print("\nCSV:", CSV_PATH)
    print("JSON:", JSON_PATH)
    print("\nFEATURE OOD EVALUATION COMPLETE")


if __name__ == "__main__":
    main()
