
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


ROOT = Path(__file__).resolve().parents[1]

VAL_DIR = ROOT / "dataset_leafsafe" / "val"

ORIGINAL_MODEL = ROOT / "models" / "plant_disease_model.pth"
ORIGINAL_CLASSES = ROOT / "models" / "classes.json"

NEW_MODEL = ROOT / "models" / "leafsafe_v1" / "best_model.pth"
NEW_CLASSES = ROOT / "models" / "leafsafe_v1" / "classes.json"

OUTPUT_DIR = ROOT / "reports" / "model_comparison"

IMAGE_SIZE = 224
BATCH_SIZE = 16

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def calculate_metrics(confusion):
    results = []
    precisions = []
    recalls = []
    f1_scores = []

    for i in range(len(confusion)):
        tp = int(confusion[i, i])
        predicted = int(confusion[:, i].sum())
        actual = int(confusion[i, :].sum())

        precision = tp / predicted if predicted else 0.0
        recall = tp / actual if actual else 0.0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )

        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)

        results.append({
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": actual,
        })

    total = int(confusion.sum())
    correct = int(np.trace(confusion))

    return {
        "accuracy": correct / total if total else 0.0,
        "macro_precision": float(np.mean(precisions)),
        "macro_recall": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1_scores)),
        "per_class": results,
        "confusion_matrix": confusion.tolist(),
    }


def load_model(model_path, classes, device):
    model = models.efficientnet_b0(weights=None)

    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(
        in_features,
        len(classes),
    )

    state = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()

    return model


def evaluate_model(model, loader, device, class_count):
    confusion = np.zeros(
        (class_count, class_count),
        dtype=np.int64,
    )

    records = []

    with torch.inference_mode():
        for images, labels, paths in loader:
            images = images.to(device)

            logits = model(images)

            probabilities = torch.softmax(logits, dim=1)

            scores, predictions = probabilities.max(dim=1)

            predictions = predictions.cpu().tolist()
            scores = scores.cpu().tolist()
            labels = labels.tolist()

            for path, actual, predicted, confidence in zip(
                paths,
                labels,
                predictions,
                scores,
            ):
                confusion[actual, predicted] += 1

                records.append({
                    "image": str(path),
                    "actual_index": actual,
                    "predicted_index": predicted,
                    "confidence": confidence,
                    "correct": actual == predicted,
                })

    return calculate_metrics(confusion), records


def save_predictions(path, records, classes):
    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image",
                "actual_class",
                "predicted_class",
                "confidence",
                "correct",
            ],
        )

        writer.writeheader()

        for record in records:
            writer.writerow({
                "image": record["image"],
                "actual_class": classes[record["actual_index"]],
                "predicted_class": classes[record["predicted_index"]],
                "confidence": f"{record['confidence']:.6f}",
                "correct": record["correct"],
            })


def main():
    print("=" * 65)
    print("AGRIVISION AI — MODEL COMPARISON")
    print("=" * 65)

    required = [
        VAL_DIR,
        ORIGINAL_MODEL,
        ORIGINAL_CLASSES,
        NEW_MODEL,
        NEW_CLASSES,
    ]

    for path in required:
        if not path.exists():
            raise SystemExit(f"Required path missing: {path}")

    original_classes = json.loads(
        ORIGINAL_CLASSES.read_text(encoding="utf-8")
    )

    new_classes = json.loads(
        NEW_CLASSES.read_text(encoding="utf-8")
    )

    if original_classes != new_classes:
        raise SystemExit(
            "Model class orders differ. Comparison stopped."
        )

    classes = original_classes

    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    base_dataset = datasets.ImageFolder(
        VAL_DIR,
        transform=transform,
    )

    if base_dataset.classes != classes:
        raise SystemExit(
            "Validation dataset class order mismatch."
        )

    if len(base_dataset) == 0:
        raise SystemExit("Validation dataset is empty.")

    # Include image paths in each batch.
    class DatasetWithPaths(torch.utils.data.Dataset):
        def __init__(self, dataset):
            self.dataset = dataset

        def __len__(self):
            return len(self.dataset)

        def __getitem__(self, index):
            image, label = self.dataset[index]
            path, _ = self.dataset.samples[index]
            return image, label, path

    dataset = DatasetWithPaths(base_dataset)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)
    print("Validation images:", len(dataset))
    print("Classes:", classes)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

    models_to_test = [
        ("original", ORIGINAL_MODEL),
        ("leafsafe_v1", NEW_MODEL),
    ]

    all_results = {}

    for name, model_path in models_to_test:
        print("\nEvaluating:", name)

        model = load_model(
            model_path,
            classes,
            device,
        )

        metrics, records = evaluate_model(
            model,
            loader,
            device,
            len(classes),
        )

        all_results[name] = metrics

        save_predictions(
            OUTPUT_DIR / f"{name}_predictions.csv",
            records,
            classes,
        )

        del model

        print(
            f"Accuracy: {metrics['accuracy']:.4f} | "
            f"Macro F1: {metrics['macro_f1']:.4f}"
        )

    # Save a comparison JSON.
    (OUTPUT_DIR / "comparison.json").write_text(
        json.dumps(all_results, indent=2),
        encoding="utf-8",
    )

    # Save a human-readable report.
    lines = [
        "AGRIVISION AI — MODEL COMPARISON REPORT",
        "=" * 65,
        f"Validation dataset: {VAL_DIR}",
        f"Validation images: {len(dataset)}",
        f"Device: {device}",
        "",
        "OVERALL METRICS",
        "-" * 65,
        f"{'Metric':25s} {'Original':>14s} {'Leafsafe V1':>14s}",
    ]

    metric_names = [
        ("accuracy", "Accuracy"),
        ("macro_precision", "Macro precision"),
        ("macro_recall", "Macro recall"),
        ("macro_f1", "Macro F1"),
    ]

    for key, label in metric_names:
        old = all_results["original"][key]
        new = all_results["leafsafe_v1"][key]

        lines.append(
            f"{label:25s} {old:14.4f} {new:14.4f}"
        )

    lines.extend([
        "",
        "PER-CLASS F1 COMPARISON",
        "-" * 65,
        f"{'Class':30s} {'Original':>12s} {'Leafsafe V1':>12s}",
    ])

    for i, class_name in enumerate(classes):
        old_f1 = all_results["original"]["per_class"][i]["f1"]
        new_f1 = all_results["leafsafe_v1"]["per_class"][i]["f1"]

        lines.append(
            f"{class_name:30s} {old_f1:12.4f} {new_f1:12.4f}"
        )

    for name in ["original", "leafsafe_v1"]:
        matrix = all_results[name]["confusion_matrix"]

        lines.extend([
            "",
            f"{name.upper()} CONFUSION MATRIX",
            "Rows = actual; columns = predicted",
            str(np.array(matrix)),
        ])

    report_path = OUTPUT_DIR / "comparison_report.txt"

    report_path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("MODEL COMPARISON COMPLETE")
    print("=" * 65)
    print("Report:", report_path)
    print("JSON:", OUTPUT_DIR / "comparison.json")
    print("CSV predictions:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
