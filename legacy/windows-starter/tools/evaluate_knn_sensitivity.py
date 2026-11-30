
import csv
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFile

# ---------------------------------------------------------
# PATHS AND CONFIGURATION
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.predictor import PlantDiseasePredictor

TRAIN_DIR = ROOT / "dataset_leafsafe" / "train"
VAL_DIR = ROOT / "dataset_leafsafe" / "val"

OOD_DIR = (
    ROOT
    / "datasets"
    / "external"
    / "PlantDoc-Extracted"
    / "unsupported_crops"
)

REPORT_DIR = ROOT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

KS = [1, 3, 5, 10, 20]
PERCENTILES = [10, 20, 30]

BATCH_SIZE = 32
RANDOM_SEED = 42

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

ImageFile.LOAD_TRUNCATED_IMAGES = False


# ---------------------------------------------------------
# DATASET DISCOVERY
# ---------------------------------------------------------

def discover_images(root, require_class_folders=True):
    if not root.exists():
        raise FileNotFoundError(f"Dataset folder not found: {root}")

    records = []

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue

        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        if require_class_folders:
            class_name = path.parent.name
        else:
            class_name = path.parent.name

        records.append({
            "path": path,
            "label": class_name,
        })

    if not records:
        raise RuntimeError(f"No images found in: {root}")

    return records


# ---------------------------------------------------------
# FEATURE EXTRACTION
# ---------------------------------------------------------

def extract_embeddings(predictor, records, dataset_name):
    model = predictor.model
    device = predictor.device

    model.eval()

    embeddings = []
    labels = []
    classifier_predictions = []
    classifier_scores = []
    paths = []

    total = len(records)
    started = time.perf_counter()

    for start in range(0, total, BATCH_SIZE):
        batch_records = records[start:start + BATCH_SIZE]

        tensors = []
        valid_records = []

        for record in batch_records:
            try:
                with Image.open(record["path"]) as image:
                    image = image.convert("RGB")
                    _, tensor = predictor.preprocess(image)

                tensors.append(tensor.squeeze(0))
                valid_records.append(record)

            except Exception as exc:
                print(
                    f"[SKIP] {record['path']} | {exc}"
                )

        if not tensors:
            continue

        batch = torch.stack(tensors).to(device)

        with torch.inference_mode():
            feature_map = model.features(batch)
            pooled = model.avgpool(feature_map)
            feature_vectors = torch.flatten(pooled, 1)

            logits = model(batch)
            probabilities = torch.softmax(logits, dim=1)

            confidence, predicted_indices = probabilities.max(dim=1)

            feature_vectors = F.normalize(
                feature_vectors,
                p=2,
                dim=1
            )

        embeddings.extend(
            feature_vectors.cpu().numpy()
        )

        for i, record in enumerate(valid_records):
            labels.append(record["label"])
            classifier_predictions.append(
                predictor.classes[
                    int(predicted_indices[i].item())
                ]
            )
            classifier_scores.append(
                float(confidence[i].item())
            )
            paths.append(str(record["path"]))

        completed = min(start + len(batch_records), total)

        print(
            f"\r{dataset_name}: {completed}/{total}",
            end="",
            flush=True
        )

    elapsed = time.perf_counter() - started
    print()

    if not embeddings:
        raise RuntimeError(
            f"No valid embeddings extracted for {dataset_name}"
        )

    return {
        "embeddings": np.asarray(
            embeddings,
            dtype=np.float32
        ),
        "labels": np.asarray(labels),
        "classifier_predictions": np.asarray(
            classifier_predictions
        ),
        "classifier_scores": np.asarray(
            classifier_scores,
            dtype=np.float32
        ),
        "paths": np.asarray(paths),
        "elapsed_seconds": elapsed,
    }


# ---------------------------------------------------------
# KNN PREDICTION
# ---------------------------------------------------------

def knn_predict(train_embeddings, train_labels, query_embeddings, k):
    similarities = query_embeddings @ train_embeddings.T

    k = min(k, train_embeddings.shape[0])

    # Obtain the top-k nearest training examples.
    top_indices = np.argpartition(
        similarities,
        -k,
        axis=1
    )[:, -k:]

    top_similarities = np.take_along_axis(
        similarities,
        top_indices,
        axis=1
    )

    # Sort top-k neighbours from highest to lowest similarity.
    order = np.argsort(
        top_similarities,
        axis=1
    )[:, ::-1]

    top_indices = np.take_along_axis(
        top_indices,
        order,
        axis=1
    )

    top_similarities = np.take_along_axis(
        top_similarities,
        order,
        axis=1
    )

    top_labels = train_labels[top_indices]

    predictions = []
    scores = []

    for labels, similarities_row in zip(
        top_labels,
        top_similarities
    ):
        # Similarity-weighted voting.
        votes = defaultdict(float)

        for label, similarity in zip(
            labels,
            similarities_row
        ):
            votes[str(label)] += max(
                float(similarity),
                0.0
            )

        predicted_class = max(
            votes,
            key=votes.get
        )

        predictions.append(predicted_class)

        # Mean top-k cosine similarity is the OOD score.
        scores.append(
            float(np.mean(similarities_row))
        )

    return (
        np.asarray(predictions),
        np.asarray(scores, dtype=np.float32)
    )


# ---------------------------------------------------------
# METRICS
# ---------------------------------------------------------

def safe_accuracy(predictions, labels, mask):
    selected = np.where(mask)[0]

    if len(selected) == 0:
        return None

    return float(
        np.mean(
            predictions[selected] == labels[selected]
        )
    )


def evaluate_configuration(
    k,
    percentile,
    calibration_scores,
    heldout,
    ood,
    calibration_predictions,
    heldout_knn_predictions,
    heldout_knn_scores,
    ood_knn_predictions,
    ood_knn_scores,
):
    threshold = float(
        np.percentile(
            calibration_scores,
            percentile
        )
    )

    supported_accepted = (
        heldout_knn_scores >= threshold
    )

    ood_accepted = (
        ood_knn_scores >= threshold
    )

    accepted_count = int(
        supported_accepted.sum()
    )

    ood_accepted_count = int(
        ood_accepted.sum()
    )

    supported_coverage = (
        accepted_count / len(heldout_knn_scores)
    )

    ood_false_acceptance = (
        ood_accepted_count / len(ood_knn_scores)
    )

    classifier_accuracy = safe_accuracy(
        heldout["classifier_predictions"],
        heldout["labels"],
        supported_accepted
    )

    knn_accuracy = safe_accuracy(
        heldout_knn_predictions,
        heldout["labels"],
        supported_accepted
    )

    per_class = {}

    for class_name in sorted(
        set(heldout["labels"].tolist())
    ):
        class_mask = (
            heldout["labels"] == class_name
        )

        class_accepted = (
            class_mask & supported_accepted
        )

        class_total = int(class_mask.sum())
        class_accepted_count = int(class_accepted.sum())

        per_class[class_name] = {
            "total": class_total,
            "accepted": class_accepted_count,
            "coverage_percent": round(
                100 * class_accepted_count / class_total,
                2
            ) if class_total else None,
        }

    ood_by_category = {}

    for category in sorted(
        set(ood["labels"].tolist())
    ):
        category_mask = (
            ood["labels"] == category
        )

        accepted = int(
            (category_mask & ood_accepted).sum()
        )

        total = int(category_mask.sum())

        ood_by_category[category] = {
            "accepted": accepted,
            "total": total,
        }

    return {
        "k": k,
        "calibration_percentile": percentile,
        "threshold": threshold,
        "supported_total": len(heldout_knn_scores),
        "supported_accepted": accepted_count,
        "supported_coverage_percent": round(
            supported_coverage * 100,
            2
        ),
        "accepted_classifier_accuracy_percent": (
            round(classifier_accuracy * 100, 2)
            if classifier_accuracy is not None
            else None
        ),
        "accepted_knn_accuracy_percent": (
            round(knn_accuracy * 100, 2)
            if knn_accuracy is not None
            else None
        ),
        "ood_total": len(ood_knn_scores),
        "ood_accepted": ood_accepted_count,
        "ood_false_acceptance_percent": round(
            ood_false_acceptance * 100,
            2
        ),
        "per_class_coverage": per_class,
        "ood_by_category": ood_by_category,
    }


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():
    print("\nKNN SENSITIVITY EXPERIMENT")
    print("=========================")

    predictor = PlantDiseasePredictor()

    if not predictor.ready:
        raise RuntimeError(
            f"Model is not ready: {predictor.error_message}"
        )

    print("Model ready:", predictor.ready)
    print("Device:", predictor.device)
    print("Classes:", predictor.classes)

    print("\nDiscovering datasets...")

    train_records = discover_images(TRAIN_DIR)
    val_records = discover_images(VAL_DIR)
    ood_records = discover_images(OOD_DIR)

    print("Training images:", len(train_records))
    print("Validation images:", len(val_records))
    print("OOD images:", len(ood_records))

    train_classes = set(
        record["label"] for record in train_records
    )

    if train_classes != set(predictor.classes):
        raise RuntimeError(
            "Training dataset classes do not match model classes."
        )

    val_classes = set(
        record["label"] for record in val_records
    )

    if val_classes != set(predictor.classes):
        raise RuntimeError(
            "Validation dataset classes do not match model classes."
        )

    print("\nExtracting training embeddings...")
    train = extract_embeddings(
        predictor,
        train_records,
        "Training"
    )

    print("\nExtracting validation embeddings...")
    validation = extract_embeddings(
        predictor,
        val_records,
        "Validation"
    )

    print("\nExtracting PlantDoc OOD embeddings...")
    ood = extract_embeddings(
        predictor,
        ood_records,
        "PlantDoc OOD"
    )

    # -----------------------------------------------------
    # FIXED CALIBRATION / HELD-OUT SPLIT
    # -----------------------------------------------------

    rng = np.random.default_rng(RANDOM_SEED)

    indices = rng.permutation(
        len(validation["labels"])
    )

    midpoint = len(indices) // 2

    calibration_indices = indices[:midpoint]
    heldout_indices = indices[midpoint:]

    calibration = {
        key: value[calibration_indices]
        for key, value in validation.items()
        if isinstance(value, np.ndarray)
    }

    heldout = {
        key: value[heldout_indices]
        for key, value in validation.items()
        if isinstance(value, np.ndarray)
    }

    print("\nDataset split:")
    print("Calibration:", len(calibration_indices))
    print("Held-out:", len(heldout_indices))
    print("PlantDoc OOD:", len(ood["labels"]))

    # -----------------------------------------------------
    # RUN ALL K VALUES
    # -----------------------------------------------------

    all_results = []

    for k in KS:
        print(f"\n{'=' * 55}")
        print(f"EVALUATING K = {k}")
        print(f"{'=' * 55}")

        calibration_predictions, calibration_scores = (
            knn_predict(
                train["embeddings"],
                train["labels"],
                calibration["embeddings"],
                k
            )
        )

        heldout_knn_predictions, heldout_knn_scores = (
            knn_predict(
                train["embeddings"],
                train["labels"],
                heldout["embeddings"],
                k
            )
        )

        ood_knn_predictions, ood_knn_scores = (
            knn_predict(
                train["embeddings"],
                train["labels"],
                ood["embeddings"],
                k
            )
        )

        print(
            "Calibration samples:",
            len(calibration_scores)
        )

        print(
            "Held-out samples:",
            len(heldout_knn_scores)
        )

        print(
            "OOD samples:",
            len(ood_knn_scores)
        )

        for percentile in PERCENTILES:
            result = evaluate_configuration(
                k=k,
                percentile=percentile,
                calibration_scores=calibration_scores,
                heldout=heldout,
                ood=ood,
                calibration_predictions=calibration_predictions,
                heldout_knn_predictions=heldout_knn_predictions,
                heldout_knn_scores=heldout_knn_scores,
                ood_knn_predictions=ood_knn_predictions,
                ood_knn_scores=ood_knn_scores,
            )

            all_results.append(result)

            print(
                f"\nK={k} | Percentile={percentile}%"
            )
            print(
                f"Threshold: {result['threshold']:.4f}"
            )
            print(
                "Supported coverage:",
                f"{result['supported_coverage_percent']}%"
            )
            print(
                "Accepted classifier accuracy:",
                result["accepted_classifier_accuracy_percent"]
            )
            print(
                "Accepted kNN accuracy:",
                result["accepted_knn_accuracy_percent"]
            )
            print(
                "OOD false acceptance:",
                f"{result['ood_false_acceptance_percent']}%"
            )
            print(
                "OOD accepted:",
                f"{result['ood_accepted']}/{result['ood_total']}"
            )

    # -----------------------------------------------------
    # SUMMARY TABLE
    # -----------------------------------------------------

    print("\n\nFINAL KNN SENSITIVITY SUMMARY")
    print("=============================")

    print(
        f"{'K':<5}"
        f"{'Pctl':<8}"
        f"{'Coverage':<12}"
        f"{'OOD FA':<12}"
        f"{'Classifier':<14}"
        f"{'kNN Acc':<12}"
        f"{'Threshold':<12}"
    )

    for result in all_results:
        print(
            f"{result['k']:<5}"
            f"{result['calibration_percentile']:<8}"
            f"{str(result['supported_coverage_percent']) + '%':<12}"
            f"{str(result['ood_false_acceptance_percent']) + '%':<12}"
            f"{str(result['accepted_classifier_accuracy_percent']) + '%':<14}"
            f"{str(result['accepted_knn_accuracy_percent']) + '%':<12}"
            f"{result['threshold']:<12.4f}"
        )

    # -----------------------------------------------------
    # SAVE JSON REPORT
    # -----------------------------------------------------

    report = {
        "experiment": "KNN sensitivity analysis",
        "model": "EfficientNet-B0",
        "device": str(predictor.device),
        "training_images": len(train["labels"]),
        "calibration_images": len(calibration_indices),
        "heldout_images": len(heldout_indices),
        "ood_images": len(ood["labels"]),
        "random_seed": RANDOM_SEED,
        "k_values": KS,
        "percentiles": PERCENTILES,
        "results": all_results,
        "feature_extraction_seconds": {
            "training": train["elapsed_seconds"],
            "validation": validation["elapsed_seconds"],
            "ood": ood["elapsed_seconds"],
        },
    }

    json_path = (
        REPORT_DIR / "knn_sensitivity_analysis.json"
    )

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            report,
            file,
            indent=2
        )

    # -----------------------------------------------------
    # SAVE CSV SUMMARY
    # -----------------------------------------------------

    csv_path = (
        REPORT_DIR / "knn_sensitivity_summary.csv"
    )

    csv_fields = [
        "k",
        "calibration_percentile",
        "threshold",
        "supported_total",
        "supported_accepted",
        "supported_coverage_percent",
        "accepted_classifier_accuracy_percent",
        "accepted_knn_accuracy_percent",
        "ood_total",
        "ood_accepted",
        "ood_false_acceptance_percent",
    ]

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=csv_fields
        )

        writer.writeheader()

        for result in all_results:
            writer.writerow({
                key: result[key]
                for key in csv_fields
            })

    print("\nREPORTS SAVED")
    print("-------------")
    print(json_path)
    print(csv_path)

    print("\nKNN SENSITIVITY EXPERIMENT COMPLETE")


if __name__ == "__main__":
    main()
