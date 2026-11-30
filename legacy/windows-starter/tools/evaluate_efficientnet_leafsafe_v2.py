
import csv
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT = (
    ROOT / "experiments"
    / "efficientnet_leafsafe_v2"
    / "best_model.pth"
)

TRAINING_MANIFEST = (
    ROOT / "experiments"
    / "efficientnet_leafsafe_v2"
    / "split_manifest.csv"
)

VAL_DIR = ROOT / "dataset_leafsafe" / "val"

CLASSES_PATH = ROOT / "models" / "classes.json"

OUTPUT_DIR = (
    ROOT / "experiments"
    / "efficientnet_leafsafe_v2"
    / "evaluation"
)

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225],
    ),
])


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def collect_validation(classes):
    records = []

    for label, class_name in enumerate(classes):
        folder = VAL_DIR / class_name

        if not folder.is_dir():
            raise FileNotFoundError(folder)

        for path in sorted(folder.rglob("*")):
            if path.is_file() and path.suffix.lower() in EXTENSIONS:
                records.append({
                    "path": path,
                    "true_label": label,
                    "sha256": sha256_file(path),
                })

    if not records:
        raise RuntimeError("No validation images found.")

    return records


def verify_no_training_overlap(records):
    if not TRAINING_MANIFEST.is_file():
        raise FileNotFoundError(TRAINING_MANIFEST)

    with TRAINING_MANIFEST.open(
        newline="", encoding="utf-8"
    ) as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise RuntimeError("Training manifest is empty.")

    training_hashes = {
        row["sha256"]
        for row in rows
        if row["split"] in {"train", "internal_dev"}
    }

    validation_hashes = {
        record["sha256"] for record in records
    }

    shared = training_hashes & validation_hashes

    if shared:
        raise RuntimeError(
            f"DATA LEAKAGE: {len(shared)} shared SHA-256 hashes."
        )

    print("Exact-hash overlap with training/development: 0")


class ValidationDataset(Dataset):
    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]

        with Image.open(record["path"]) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            tensor = TRANSFORM(image)

        return tensor, record["true_label"]


def build_model(class_count):
    model = models.efficientnet_b0(weights=None)

    features = model.classifier[1].in_features

    model.classifier[1] = nn.Linear(
        features,
        class_count,
    )

    state = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(state, strict=True)
    model.eval()

    return model


def safe_div(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def compute_metrics(true_labels, predicted_labels, classes):
    n = len(classes)
    confusion = [[0] * n for _ in range(n)]

    for true, predicted in zip(true_labels, predicted_labels):
        confusion[true][predicted] += 1

    per_class = []

    for i, name in enumerate(classes):
        tp = confusion[i][i]
        support = sum(confusion[i])
        predicted_total = sum(confusion[j][i] for j in range(n))

        precision = safe_div(tp, predicted_total)
        recall = safe_div(tp, support)
        f1 = safe_div(
            2 * precision * recall,
            precision + recall,
        )

        per_class.append({
            "class_name": name,
            "support": support,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        })

    accuracy = safe_div(
        sum(confusion[i][i] for i in range(n)),
        len(true_labels),
    )

    return {
        "total_images": len(true_labels),
        "accuracy": accuracy,
        "macro_precision": sum(
            x["precision"] for x in per_class
        ) / n,
        "macro_recall": sum(
            x["recall"] for x in per_class
        ) / n,
        "macro_f1": sum(
            x["f1"] for x in per_class
        ) / n,
        "per_class": per_class,
        "confusion_matrix": confusion,
    }


def main():
    start = time.time()

    classes = json.loads(
        CLASSES_PATH.read_text(encoding="utf-8")
    )

    if len(classes) != 6 or len(set(classes)) != 6:
        raise RuntimeError("Expected six unique classes.")

    if not CHECKPOINT.is_file():
        raise FileNotFoundError(CHECKPOINT)

    records = collect_validation(classes)

    print("EFFICIENTNET-B0 V2 RESERVED VALIDATION")
    print("=" * 55)
    print("Images:", len(records))
    print("Checkpoint:", CHECKPOINT)
    print("Device: CPU")

    verify_no_training_overlap(records)

    if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
        raise RuntimeError(
            "Evaluation directory already contains files. "
            "Preserve previous results before rerunning."
        )

    model = build_model(len(classes))

    loader = DataLoader(
        ValidationDataset(records),
        batch_size=16,
        shuffle=False,
        num_workers=0,
    )

    true_labels = []
    predicted_labels = []
    confidences = []

    with torch.inference_mode():
        for images, labels in loader:
            logits = model(images)
            probabilities = torch.softmax(logits, dim=1)

            scores, predictions = probabilities.max(dim=1)

            true_labels.extend(labels.tolist())
            predicted_labels.extend(predictions.tolist())
            confidences.extend(scores.tolist())

    metrics = compute_metrics(
        true_labels,
        predicted_labels,
        classes,
    )

    metrics["checkpoint"] = str(CHECKPOINT.relative_to(ROOT))
    metrics["evaluation_partition"] = "dataset_leafsafe/val"
    metrics["exact_hash_training_overlap"] = 0
    metrics["elapsed_seconds"] = round(time.time() - start, 2)
    metrics["limitations"] = [
        "Exact SHA-256 separation does not guarantee physical-leaf independence.",
        "Some images lack original leaf-group provenance metadata.",
        "PlantVillage-like validation is not equivalent to field deployment.",
        "This validation partition must not be reused for repeated model selection.",
    ]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    report_path = OUTPUT_DIR / "evaluation_report.json"

    report_path.write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    with (OUTPUT_DIR / "confusion_matrix.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.writer(f)
        writer.writerow(["true/predicted", *classes])

        for name, row in zip(
            classes, metrics["confusion_matrix"]
        ):
            writer.writerow([name, *row])

    with (OUTPUT_DIR / "misclassified_images.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.writer(f)

        writer.writerow([
            "path",
            "true_class",
            "predicted_class",
            "confidence",
        ])

        for record, true, predicted, score in zip(
            records,
            true_labels,
            predicted_labels,
            confidences,
        ):
            if true != predicted:
                writer.writerow([
                    str(record["path"].relative_to(ROOT)),
                    classes[true],
                    classes[predicted],
                    round(score, 6),
                ])

    print("\nRESULTS")
    print("=" * 55)
    print(f"Accuracy:        {metrics['accuracy']:.2%}")
    print(f"Macro precision: {metrics['macro_precision']:.2%}")
    print(f"Macro recall:    {metrics['macro_recall']:.2%}")
    print(f"Macro F1:        {metrics['macro_f1']:.2%}")

    errors = sum(
        true != predicted
        for true, predicted in zip(
            true_labels, predicted_labels
        )
    )

    print("Misclassified:", errors)

    print("\nPER-CLASS RESULTS")
    for row in metrics["per_class"]:
        print(
            f"{row['class_name']}: "
            f"precision={row['precision']:.2%}, "
            f"recall={row['recall']:.2%}, "
            f"F1={row['f1']:.2%}, "
            f"support={row['support']}"
        )

    print("\nSaved:", report_path)
    print("Production checkpoint unchanged.")


if __name__ == "__main__":
    main()
