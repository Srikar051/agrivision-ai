
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "dataset" / "val"
MODEL_PATH = ROOT / "models" / "plant_disease_model.pth"
CLASSES_PATH = ROOT / "models" / "classes.json"
REPORT_PATH = ROOT / "models" / "evaluation_report.txt"

IMAGE_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
BATCH_SIZE = 16


def main():
    if not DATA_DIR.is_dir():
        raise SystemExit(f"Validation directory not found: {DATA_DIR}")

    if not MODEL_PATH.is_file():
        raise SystemExit(f"Model file not found: {MODEL_PATH}")

    if not CLASSES_PATH.is_file():
        raise SystemExit(f"Class labels not found: {CLASSES_PATH}")

    classes = json.loads(CLASSES_PATH.read_text(encoding="utf-8"))

    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    dataset = datasets.ImageFolder(
        DATA_DIR,
        transform=transform,
    )

    if dataset.classes != classes:
        raise SystemExit(
            "Class order mismatch. Evaluation stopped to avoid "
            "reporting incorrect results.\n"
            f"Saved model classes: {classes}\n"
            f"Validation folder classes: {dataset.classes}"
        )

    if len(dataset) == 0:
        raise SystemExit("No validation images were found.")

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Device: {device}")
    print(f"Validation images: {len(dataset)}")
    print(f"Classes: {classes}")

    model = models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, len(classes))

    state = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True,
    )
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    # Rows = actual class; columns = predicted class.
    confusion = np.zeros(
        (len(classes), len(classes)),
        dtype=np.int64,
    )

    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            predictions = logits.argmax(dim=1)

            for actual, predicted in zip(
                labels.cpu().tolist(),
                predictions.cpu().tolist(),
            ):
                confusion[actual, predicted] += 1

    total = int(confusion.sum())
    correct = int(np.trace(confusion))
    accuracy = correct / total if total else 0.0

    lines = [
        "AGRIVISION AI - VALIDATION EVALUATION",
        "=" * 64,
        f"Model: {MODEL_PATH.name}",
        f"Dataset: {DATA_DIR}",
        f"Device: {device}",
        f"Total validation images: {total}",
        f"Correct predictions: {correct}",
        f"Incorrect predictions: {total - correct}",
        f"Overall accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)",
        "",
        "PER-CLASS METRICS",
        "-" * 64,
        f"{'Class':30s} {'Precision':>10s} {'Recall':>10s} "
        f"{'F1-score':>10s} {'Support':>8s}",
    ]

    for index, class_name in enumerate(classes):
        true_positive = int(confusion[index, index])
        actual_count = int(confusion[index, :].sum())
        predicted_count = int(confusion[:, index].sum())

        precision = (
            true_positive / predicted_count
            if predicted_count else 0.0
        )
        recall = (
            true_positive / actual_count
            if actual_count else 0.0
        )
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        lines.append(
            f"{class_name:30s} "
            f"{precision:10.4f} {recall:10.4f} "
            f"{f1:10.4f} {actual_count:8d}"
        )

    # Macro average gives every class equal weight.
    precisions = []
    recalls = []
    f1_scores = []

    for index in range(len(classes)):
        tp = int(confusion[index, index])
        actual_count = int(confusion[index, :].sum())
        predicted_count = int(confusion[:, index].sum())

        p = tp / predicted_count if predicted_count else 0.0
        r = tp / actual_count if actual_count else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0

        precisions.append(p)
        recalls.append(r)
        f1_scores.append(f)

    lines.extend([
        "",
        f"Macro precision: {np.mean(precisions):.4f}",
        f"Macro recall:    {np.mean(recalls):.4f}",
        f"Macro F1-score:  {np.mean(f1_scores):.4f}",
        "",
        "CONFUSION MATRIX",
        "Rows = actual class; columns = predicted class",
        "",
    ])

    name_width = max(24, max(len(name) for name in classes) + 2)

    lines.append(
        f"{'Actual \\ Predicted':{name_width}s}"
        + "".join(f"{name[:12]:>14s}" for name in classes)
    )

    for index, class_name in enumerate(classes):
        lines.append(
            f"{class_name:{name_width}s}"
            + "".join(f"{int(value):14d}" for value in confusion[index])
        )

    report = "\n".join(lines)
    print("\n" + report)

    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"\nReport saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
