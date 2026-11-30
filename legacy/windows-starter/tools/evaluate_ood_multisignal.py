
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFile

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
REPORT_DIR.mkdir(parents=True, exist_ok=True)

KS = [5, 10]
SIMILARITY_PERCENTILE = 20
CONFIDENCE_PERCENTILES = [5, 10, 20]
SEED = 42
BATCH_SIZE = 32
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

ImageFile.LOAD_TRUNCATED_IMAGES = False


def discover_images(folder):
    if not folder.is_dir():
        raise FileNotFoundError(f"Missing directory: {folder}")

    records = [
        (path, path.parent.name)
        for path in sorted(folder.rglob("*"))
        if path.is_file() and path.suffix.lower() in EXTENSIONS
    ]

    if not records:
        raise RuntimeError(f"No images found in {folder}")

    return records


def extract_features(predictor, records, name):
    model = predictor.model
    model.eval()
    device = predictor.device

    features = []
    labels = []
    predictions = []
    confidences = []
    paths = []
    skipped = []

    started = time.perf_counter()

    for start in range(0, len(records), BATCH_SIZE):
        batch_records = records[start:start + BATCH_SIZE]
        tensors = []
        valid = []

        for path, label in batch_records:
            try:
                with Image.open(path) as source:
                    image = source.convert("RGB")
                    _, tensor = predictor.preprocess(image)

                tensors.append(tensor.squeeze(0))
                valid.append((path, label))
            except Exception as exc:
                skipped.append({
                    "path": str(path),
                    "error": str(exc)
                })

        if not tensors:
            continue

        batch = torch.stack(tensors).to(device)

        with torch.inference_mode():
            maps = model.features(batch)
            pooled = model.avgpool(maps)
            vectors = torch.flatten(pooled, 1)

            # In eval mode, this is the same classifier head
            # used by EfficientNet's standard forward pass.
            logits = model.classifier(vectors)
            probs = torch.softmax(logits, dim=1)
            confidence, indices = probs.max(dim=1)

            vectors = F.normalize(vectors, p=2, dim=1)

        features.extend(vectors.cpu().numpy())

        for i, (path, label) in enumerate(valid):
            labels.append(label)
            predictions.append(
                predictor.classes[int(indices[i].item())]
            )
            confidences.append(float(confidence[i].item()))
            paths.append(str(path))

        print(
            f"\r{name}: {min(start + BATCH_SIZE, len(records))}"
            f"/{len(records)}",
            end="",
            flush=True
        )

    print()

    if skipped:
        raise RuntimeError(
            f"{name}: {len(skipped)} images failed processing. "
            f"First error: {skipped[0]}"
        )

    return {
        "features": np.asarray(features, dtype=np.float32),
        "labels": np.asarray(labels),
        "predictions": np.asarray(predictions),
        "confidences": np.asarray(confidences, dtype=np.float32),
        "paths": np.asarray(paths),
        "elapsed_seconds": time.perf_counter() - started,
    }


def subset(data, indices):
    return {
        key: value[indices]
        for key, value in data.items()
        if isinstance(value, np.ndarray)
    }


def knn_predict(train, query, k):
    similarities = query["features"] @ train["features"].T

    indices = np.argpartition(
        similarities, -k, axis=1
    )[:, -k:]

    top_scores = np.take_along_axis(
        similarities, indices, axis=1
    )

    order = np.argsort(top_scores, axis=1)[:, ::-1]
    indices = np.take_along_axis(indices, order, axis=1)
    top_scores = np.take_along_axis(
        top_scores, order, axis=1
    )

    labels = train["labels"][indices]
    knn_predictions = []

    for row_labels, row_scores in zip(labels, top_scores):
        votes = {}

        for label, score in zip(row_labels, row_scores):
            key = str(label)
            votes[key] = votes.get(key, 0.0) + max(
                float(score), 0.0
            )

        knn_predictions.append(
            max(votes, key=votes.get)
        )

    return {
        "predictions": np.asarray(knn_predictions),
        "scores": np.mean(top_scores, axis=1),
    }


def evaluate_rule(name, supported, ood, supported_mask, ood_mask):
    supported_count = int(supported_mask.sum())
    ood_count = int(ood_mask.sum())

    if supported_count:
        classifier_accuracy = float(np.mean(
            supported["predictions"][supported_mask]
            == supported["labels"][supported_mask]
        )) * 100
    else:
        classifier_accuracy = None

    per_class = {}

    for label in sorted(set(supported["labels"])):
        class_mask = supported["labels"] == label
        accepted = int(np.sum(class_mask & supported_mask))
        total = int(class_mask.sum())

        per_class[str(label)] = {
            "accepted": accepted,
            "total": total,
            "coverage_percent": round(
                100 * accepted / total, 2
            )
        }

    return {
        "rule": name,
        "supported_accepted": supported_count,
        "supported_total": len(supported["labels"]),
        "supported_coverage_percent": round(
            100 * supported_count / len(supported["labels"]), 2
        ),
        "accepted_classifier_accuracy_percent": (
            round(classifier_accuracy, 2)
            if classifier_accuracy is not None else None
        ),
        "ood_accepted": ood_count,
        "ood_total": len(ood["labels"]),
        "ood_false_acceptance_percent": round(
            100 * ood_count / len(ood["labels"]), 2
        ),
        "per_class_coverage": per_class,
    }


def main():
    print("\nAGRIVISION AI - MULTI-SIGNAL OOD EXPERIMENT")
    print("=" * 55)

    predictor = PlantDiseasePredictor()

    if not predictor.ready:
        raise RuntimeError(predictor.error_message)

    print("Model:", type(predictor.model).__name__)
    print("Device:", predictor.device)

    train_records = discover_images(TRAIN_DIR)
    val_records = discover_images(VAL_DIR)
    ood_records = discover_images(OOD_DIR)

    print("Training images:", len(train_records))
    print("Validation images:", len(val_records))
    print("OOD images:", len(ood_records))

    if set(label for _, label in train_records) != set(predictor.classes):
        raise RuntimeError("Training classes do not match checkpoint")

    if set(label for _, label in val_records) != set(predictor.classes):
        raise RuntimeError("Validation classes do not match checkpoint")

    print("\nExtracting embeddings...")

    train = extract_features(predictor, train_records, "Train")
    val = extract_features(predictor, val_records, "Validation")
    ood = extract_features(predictor, ood_records, "PlantDoc")

    # Match the previous sensitivity experiment:
    # random seed 42, 664 calibration and 664 held-out.
    rng = np.random.default_rng(SEED)
    indices = rng.permutation(len(val["labels"]))
    midpoint = len(indices) // 2

    calibration = subset(val, indices[:midpoint])
    heldout = subset(val, indices[midpoint:])

    print("\nCalibration:", len(calibration["labels"]))
    print("Held-out:", len(heldout["labels"]))
    print("OOD:", len(ood["labels"]))

    all_results = []
    accepted_ood_paths = {}

    detailed_rows = []

    for k in KS:
        print(f"\n{'=' * 55}")
        print(f"K = {k}")
        print("=" * 55)

        started = time.perf_counter()

        cal_knn = knn_predict(train, calibration, k)
        held_knn = knn_predict(train, heldout, k)
        ood_knn = knn_predict(train, ood, k)

        knn_seconds = time.perf_counter() - started

        sim_threshold = float(np.percentile(
            cal_knn["scores"], SIMILARITY_PERCENTILE
        ))

        held_similarity_ok = held_knn["scores"] >= sim_threshold
        ood_similarity_ok = ood_knn["scores"] >= sim_threshold

        held_agreement = (
            held_knn["predictions"] == heldout["predictions"]
        )
        ood_agreement = (
            ood_knn["predictions"] == ood["predictions"]
        )

        rules = [
            (
                "similarity_only",
                held_similarity_ok,
                ood_similarity_ok
            ),
            (
                "similarity_plus_agreement",
                held_similarity_ok & held_agreement,
                ood_similarity_ok & ood_agreement
            )
        ]

        # Confidence thresholds are calibrated only from
        # supported calibration images, not PlantDoc.
        for percentile in CONFIDENCE_PERCENTILES:
            conf_threshold = float(np.percentile(
                calibration["confidences"], percentile
            ))

            rules.append((
                f"similarity_plus_confidence_p{percentile}",
                held_similarity_ok & (
                    heldout["confidences"] >= conf_threshold
                ),
                ood_similarity_ok & (
                    ood["confidences"] >= conf_threshold
                )
            ))

        for rule_name, held_mask, ood_mask in rules:
            result = evaluate_rule(
                rule_name,
                heldout,
                ood,
                held_mask,
                ood_mask
            )

            result["k"] = k
            result["similarity_threshold"] = sim_threshold
            result["knn_query_seconds"] = round(knn_seconds, 4)

            if "confidence_p" in rule_name:
                percentile = int(rule_name.split("_p")[-1])
                result["confidence_threshold"] = float(
                    np.percentile(
                        calibration["confidences"], percentile
                    )
                )

            all_results.append(result)

            print(
                f"{rule_name:<35} "
                f"coverage={result['supported_coverage_percent']:>6.2f}% "
                f"OOD_FA={result['ood_false_acceptance_percent']:>6.2f}% "
                f"OOD={result['ood_accepted']:>3}/151"
            )

            if rule_name == "similarity_only":
                accepted_ood_paths[k] = set(
                    ood["paths"][ood_mask].tolist()
                )

        for i in range(len(ood["labels"])):
            detailed_rows.append({
                "k": k,
                "path": str(ood["paths"][i]),
                "category": str(ood["labels"][i]),
                "classifier_prediction": str(
                    ood["predictions"][i]
                ),
                "classifier_confidence": float(
                    ood["confidences"][i]
                ),
                "knn_prediction": str(
                    ood_knn["predictions"][i]
                ),
                "knn_similarity": float(
                    ood_knn["scores"][i]
                ),
                "classifier_knn_agree": bool(
                    ood_agreement[i]
                ),
                "similarity_accepted": bool(
                    ood_similarity_ok[i]
                )
            })

    overlap = accepted_ood_paths[5] & accepted_ood_paths[10]
    only_5 = accepted_ood_paths[5] - accepted_ood_paths[10]
    only_10 = accepted_ood_paths[10] - accepted_ood_paths[5]

    print("\nOOD FAILURE OVERLAP")
    print("=" * 55)
    print("Accepted by K=5:", len(accepted_ood_paths[5]))
    print("Accepted by K=10:", len(accepted_ood_paths[10]))
    print("Accepted by both:", len(overlap))
    print("Only K=5:", len(only_5))
    print("Only K=10:", len(only_10))

    print("\nShared false accepts by crop category:")

    categories = {
        str(path): str(label)
        for path, label in zip(ood["paths"], ood["labels"])
    }

    for category, count in sorted(
        Counter(categories[path] for path in overlap).items()
    ):
        print(f"  {category}: {count}")

    report = {
        "experiment": "Multi-signal OOD diagnostic",
        "model": "EfficientNet-B0",
        "seed": SEED,
        "calibration_count": len(calibration["labels"]),
        "heldout_count": len(heldout["labels"]),
        "ood_count": len(ood["labels"]),
        "similarity_percentile": SIMILARITY_PERCENTILE,
        "confidence_percentiles": CONFIDENCE_PERCENTILES,
        "results": all_results,
        "ood_failure_overlap": {
            "accepted_by_both": sorted(overlap),
            "only_k5": sorted(only_5),
            "only_k10": sorted(only_10),
        },
        "feature_extraction_seconds": {
            "train": train["elapsed_seconds"],
            "validation": val["elapsed_seconds"],
            "ood": ood["elapsed_seconds"],
        },
        "limitations": [
            "PlantDoc is a small exploratory OOD sample.",
            "The same OOD sample was used in earlier analyses.",
            "No independent external test set is used.",
            "Leaf-map fallback identifiers do not guarantee "
            "physical-leaf independence.",
            "These results are not production safety validation."
        ]
    }

    json_path = REPORT_DIR / "ood_multisignal_analysis.json"
    csv_path = REPORT_DIR / "ood_multisignal_summary.csv"
    failures_path = REPORT_DIR / "ood_multisignal_failures.csv"

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    fields = [
        "k", "rule", "similarity_threshold",
        "supported_accepted", "supported_total",
        "supported_coverage_percent",
        "accepted_classifier_accuracy_percent",
        "ood_accepted", "ood_total",
        "ood_false_acceptance_percent"
    ]

    with csv_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for result in all_results:
            writer.writerow({
                key: result.get(key)
                for key in fields
            })

    failure_fields = [
        "k", "path", "category",
        "classifier_prediction", "classifier_confidence",
        "knn_prediction", "knn_similarity",
        "classifier_knn_agree", "similarity_accepted"
    ]

    with failures_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=failure_fields
        )
        writer.writeheader()
        writer.writerows(detailed_rows)

    print("\nREPORTS")
    print(json_path)
    print(csv_path)
    print(failures_path)

    print("\nMULTI-SIGNAL EXPERIMENT COMPLETE")


if __name__ == "__main__":
    main()
