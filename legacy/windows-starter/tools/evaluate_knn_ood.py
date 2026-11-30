
from pathlib import Path
from collections import defaultdict, Counter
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
CSV_PATH = REPORT_DIR / "knn_ood_predictions.csv"
JSON_PATH = REPORT_DIR / "knn_ood_summary.json"

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
BATCH_SIZE = 16
K = 5
SEED = 42
CALIBRATION_FRACTION = 0.50
CALIBRATION_PERCENTILES = [5, 10, 20]


def get_images(directory):
    if not directory.exists():
        raise FileNotFoundError(directory)

    return sorted(
        path for path in directory.rglob("*")
        if path.is_file()
        and path.suffix.lower() in EXTENSIONS
    )


def batches(paths, batch_size):
    for start in range(0, len(paths), batch_size):
        yield paths[start:start + batch_size]


def extract_embeddings(predictor, paths, dataset_name):
    all_embeddings = []
    all_probabilities = []

    for batch_number, batch_paths in enumerate(
        batches(paths, BATCH_SIZE), start=1
    ):
        tensors = []

        for path in batch_paths:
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
            raise RuntimeError(
                f"Non-finite embeddings in {dataset_name}"
            )

        if not torch.isfinite(probabilities).all():
            raise RuntimeError(
                f"Non-finite probabilities in {dataset_name}"
            )

        all_embeddings.append(embeddings.cpu().numpy())
        all_probabilities.append(probabilities.cpu().numpy())

        if batch_number % 20 == 0:
            print(
                f"{dataset_name}: "
                f"{min(batch_number * BATCH_SIZE, len(paths))}"
                f"/{len(paths)} images"
            )

    return (
        np.concatenate(all_embeddings, axis=0).astype(np.float32),
        np.concatenate(all_probabilities, axis=0).astype(np.float32)
    )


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


def run_knn(reference_embeddings, reference_labels,
            query_embeddings, class_names):
    if len(reference_embeddings) < K:
        raise RuntimeError("Not enough reference embeddings for kNN.")

    results = []

    # Each query is compared against all training embeddings.
    # Process in chunks to limit temporary memory usage.
    query_chunk_size = 64

    for start in range(0, len(query_embeddings), query_chunk_size):
        query_chunk = query_embeddings[
            start:start + query_chunk_size
        ]

        similarities = query_chunk @ reference_embeddings.T

        # Find the five highest similarities for each query.
        top_indices = np.argpartition(
            similarities,
            -K,
            axis=1
        )[:, -K:]

        for row_index, indices in enumerate(top_indices):
            neighbour_scores = similarities[row_index, indices]

            order = np.argsort(neighbour_scores)[::-1]
            indices = indices[order]
            neighbour_scores = neighbour_scores[order]

            neighbour_labels = [
                reference_labels[index]
                for index in indices
            ]

            # Similarity-weighted voting among the five neighbours.
            vote_scores = defaultdict(float)
            vote_counts = Counter()

            for label, score in zip(
                neighbour_labels, neighbour_scores
            ):
                vote_scores[label] += float(score)
                vote_counts[label] += 1

            predicted_class = max(
                class_names,
                key=lambda name: (
                    vote_scores[name],
                    vote_counts[name]
                )
            )

            # Mean similarity of the five nearest neighbours.
            knn_score = float(np.mean(neighbour_scores))

            results.append({
                "knn_class": predicted_class,
                "knn_score": knn_score,
                "nearest_similarity": float(
                    neighbour_scores[0]
                ),
                "neighbour_classes": neighbour_labels,
                "neighbour_similarities": [
                    float(value) for value in neighbour_scores
                ]
            })

    return results


def make_records(paths, embeddings, probabilities,
                 knn_results, dataset_name, class_names):
    records = []

    for path, probs, knn in zip(
        paths, probabilities, knn_results
    ):
        model_index = int(np.argmax(probs))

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
            "model_class": class_names[model_index],
            "model_score": float(probs[model_index]),
            "knn_class": knn["knn_class"],
            "knn_score": knn["knn_score"],
            "nearest_similarity": knn["nearest_similarity"],
            "agreement": (
                class_names[model_index] == knn["knn_class"]
            ),
            "neighbour_classes": "|".join(
                knn["neighbour_classes"]
            )
        })

    return records


def evaluate_thresholds(calibration, heldout, ood):
    calibration_scores = [
        row["knn_score"] for row in calibration
    ]

    results = []

    for percentile in CALIBRATION_PERCENTILES:
        threshold = float(
            np.percentile(calibration_scores, percentile)
        )

        accepted_calibration = [
            row for row in calibration
            if row["knn_score"] >= threshold
        ]

        accepted_heldout = [
            row for row in heldout
            if row["knn_score"] >= threshold
        ]

        accepted_ood = [
            row for row in ood
            if row["knn_score"] >= threshold
        ]

        correct_model = sum(
            row["model_class"] == row["true_class"]
            for row in accepted_heldout
        )

        correct_knn = sum(
            row["knn_class"] == row["true_class"]
            for row in accepted_heldout
        )

        results.append({
            "calibration_percentile": percentile,
            "knn_similarity_threshold": threshold,
            "calibration_coverage_percent": round(
                100 * len(accepted_calibration) / len(calibration), 2
            ),
            "heldout_supported_total": len(heldout),
            "heldout_supported_accepted": len(accepted_heldout),
            "heldout_supported_coverage_percent": round(
                100 * len(accepted_heldout) / len(heldout), 2
            ) if heldout else None,
            "classifier_accuracy_among_accepted_percent": round(
                100 * correct_model / len(accepted_heldout), 2
            ) if accepted_heldout else None,
            "knn_class_accuracy_among_accepted_percent": round(
                100 * correct_knn / len(accepted_heldout), 2
            ) if accepted_heldout else None,
            "ood_total": len(ood),
            "ood_accepted": len(accepted_ood),
            "ood_rejected": len(ood) - len(accepted_ood),
            "ood_false_accept_rate_percent": round(
                100 * len(accepted_ood) / len(ood), 2
            ) if ood else None
        })

    return results


def main():
    start_time = time.perf_counter()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    predictor = PlantDiseasePredictor()

    if not predictor.ready:
        raise RuntimeError(
            f"Model failed to load: {predictor.error_message}"
        )

    train_paths = get_images(TRAIN_DIR)
    val_paths = get_images(VAL_DIR)
    ood_paths = get_images(OOD_DIR)

    if not train_paths or not val_paths or not ood_paths:
        raise RuntimeError("A required dataset is empty.")

    print("MODEL DEVICE:", predictor.device)
    print("MODEL CLASSES:", predictor.classes)
    print("TRAIN IMAGES:", len(train_paths))
    print("VALIDATION IMAGES:", len(val_paths))
    print("PLANTDOC OOD IMAGES:", len(ood_paths))
    print("K NEIGHBOURS:", K)

    # Step 1: Extract reference training embeddings.
    train_embeddings, _ = extract_embeddings(
        predictor, train_paths, "Training"
    )

    train_labels = [
        path.parent.name for path in train_paths
    ]

    # Step 2: Create separate calibration and held-out groups.
    calibration_paths, heldout_paths = split_validation(
        val_paths
    )

    print("\nCALIBRATION IMAGES:", len(calibration_paths))
    print("HELD-OUT IMAGES:", len(heldout_paths))

    # Step 3: Extract query embeddings.
    calibration_embeddings, calibration_probs = extract_embeddings(
        predictor, calibration_paths, "Calibration"
    )

    heldout_embeddings, heldout_probs = extract_embeddings(
        predictor, heldout_paths, "Supported_Heldout"
    )

    ood_embeddings, ood_probs = extract_embeddings(
        predictor, ood_paths, "PlantDoc_OOD"
    )

    # Step 4: Run kNN against training embeddings.
    print("\nRunning kNN comparisons...")

    calibration_knn = run_knn(
        train_embeddings, train_labels,
        calibration_embeddings, predictor.classes
    )

    heldout_knn = run_knn(
        train_embeddings, train_labels,
        heldout_embeddings, predictor.classes
    )

    ood_knn = run_knn(
        train_embeddings, train_labels,
        ood_embeddings, predictor.classes
    )

    # Step 5: Build detailed evaluation records.
    calibration = make_records(
        calibration_paths, calibration_embeddings,
        calibration_probs, calibration_knn,
        "Calibration", predictor.classes
    )

    heldout = make_records(
        heldout_paths, heldout_embeddings,
        heldout_probs, heldout_knn,
        "Supported_Heldout", predictor.classes
    )

    ood = make_records(
        ood_paths, ood_embeddings,
        ood_probs, ood_knn,
        "PlantDoc_OOD", predictor.classes
    )

    # Step 6: Compare calibrated thresholds.
    threshold_results = evaluate_thresholds(
        calibration, heldout, ood
    )

    all_records = calibration + heldout + ood

    csv_fields = [
        "dataset",
        "file",
        "true_class",
        "source_category",
        "model_class",
        "model_score",
        "knn_class",
        "knn_score",
        "nearest_similarity",
        "agreement",
        "neighbour_classes"
    ]

    with CSV_PATH.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=csv_fields
        )
        writer.writeheader()

        for row in all_records:
            writer.writerow({
                key: row[key] for key in csv_fields
            })

    model_correct = sum(
        row["model_class"] == row["true_class"]
        for row in heldout
    )

    knn_correct = sum(
        row["knn_class"] == row["true_class"]
        for row in heldout
    )

    agreement_counts = {
        "calibration": sum(
            row["agreement"] for row in calibration
        ),
        "heldout": sum(
            row["agreement"] for row in heldout
        ),
        "plantdoc": sum(
            row["agreement"] for row in ood
        )
    }

    report = {
        "experiment": "EfficientNet-B0 kNN feature-space OOD baseline",
        "method": (
            "L2-normalized EfficientNet embeddings, "
            "top-5 cosine neighbours, similarity-weighted voting"
        ),
        "k": K,
        "model_device": str(predictor.device),
        "model_classes": predictor.classes,
        "training_images": len(train_paths),
        "calibration_images": len(calibration),
        "heldout_supported_images": len(heldout),
        "plantdoc_ood_images": len(ood),
        "heldout_classifier_accuracy_percent": round(
            100 * model_correct / len(heldout), 2
        ),
        "heldout_knn_class_accuracy_percent": round(
            100 * knn_correct / len(heldout), 2
        ),
        "classifier_knn_agreement_counts": agreement_counts,
        "threshold_results": threshold_results,
        "elapsed_seconds": round(
            time.perf_counter() - start_time, 2
        ),
        "limitations": [
            "Exploratory kNN OOD baseline.",
            "Neighbour similarity is not a calibrated probability.",
            "PlantDoc is a limited external evaluation sample.",
            "Training-set representations may contain dataset-specific biases.",
            "Thresholds require broader independent evaluation before deployment."
        ]
    }

    JSON_PATH.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\nKNN OOD EVALUATION")
    print("==================")
    print(
        "Held-out classifier accuracy:",
        report["heldout_classifier_accuracy_percent"], "%"
    )
    print(
        "Held-out kNN class accuracy:",
        report["heldout_knn_class_accuracy_percent"], "%"
    )

    print("\nCLASSIFIER-kNN AGREEMENT")
    print("========================")
    print(agreement_counts)

    print("\nTHRESHOLD RESULTS")
    print("=================")

    for result in threshold_results:
        print(
            f"\nCalibration percentile: "
            f"{result['calibration_percentile']}%"
            f"\nThreshold: "
            f"{result['knn_similarity_threshold']:.4f}"
            f"\nSupported coverage: "
            f"{result['heldout_supported_coverage_percent']}%"
            f"\nClassifier accuracy among accepted: "
            f"{result['classifier_accuracy_among_accepted_percent']}%"
            f"\nkNN accuracy among accepted: "
            f"{result['knn_class_accuracy_among_accepted_percent']}%"
            f"\nOOD false acceptance: "
            f"{result['ood_false_accept_rate_percent']}%"
            f"\nOOD accepted: "
            f"{result['ood_accepted']}/{result['ood_total']}"
        )

    print("\nCSV REPORT:", CSV_PATH)
    print("JSON REPORT:", JSON_PATH)
    print("\nKNN OOD EVALUATION COMPLETE")


if __name__ == "__main__":
    main()
