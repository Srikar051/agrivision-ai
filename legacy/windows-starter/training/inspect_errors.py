
import csv
import json
import shutil
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


ROOT = Path(__file__).resolve().parents[1]
VAL_DIR = ROOT / "dataset" / "val"
MODEL_PATH = ROOT / "models" / "plant_disease_model.pth"
CLASSES_PATH = ROOT / "models" / "classes.json"
OUTPUT_DIR = ROOT / "models" / "misclassified_review"
CSV_PATH = ROOT / "models" / "misclassified_images.csv"

IMAGE_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def main():
    if not VAL_DIR.is_dir():
        raise SystemExit(f"Validation folder not found: {VAL_DIR}")

    if not MODEL_PATH.is_file() or not CLASSES_PATH.is_file():
        raise SystemExit("Model checkpoint or classes.json is missing.")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Device: {device}")

    classes = json.loads(
        CLASSES_PATH.read_text(encoding="utf-8")
    )

    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    dataset = datasets.ImageFolder(
        VAL_DIR,
        transform=transform
    )

    if dataset.classes != classes:
        raise SystemExit(
            "Class order mismatch!\n"
            f"Model classes: {classes}\n"
            f"Dataset classes: {dataset.classes}"
        )

    if len(dataset) == 0:
        raise SystemExit("No validation images found.")

    loader = DataLoader(
        dataset,
        batch_size=16,
        shuffle=False,
        num_workers=0
    )

    model = models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(
        in_features, len(classes)
    )

    state = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(state)
    model.to(device)
    model.eval()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    total = 0
    correct = 0

    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            probabilities = torch.softmax(logits, dim=1)

            confidences, predictions = probabilities.max(dim=1)
            top_count = min(3, len(classes))
            top_probs, top_indices = probabilities.topk(
                top_count, dim=1
            )

            for i in range(len(labels)):
                actual_index = int(labels[i].item())
                predicted_index = int(predictions[i].item())

                actual = classes[actual_index]
                predicted = classes[predicted_index]
                confidence = float(confidences[i].item())

                total += 1

                if actual_index == predicted_index:
                    correct += 1
                    continue

                original_path = Path(
                    dataset.samples[total - 1][0]
                )

                review_folder = (
                    OUTPUT_DIR / f"{actual}__predicted_as__{predicted}"
                )
                review_folder.mkdir(
                    parents=True, exist_ok=True
                )

                # Prefix the filename to avoid collisions.
                copied_name = (
                    f"{total:04d}_{original_path.name}"
                )
                copied_path = review_folder / copied_name

                shutil.copy2(original_path, copied_path)

                top3 = []
                for probability, class_index in zip(
                    top_probs[i].tolist(),
                    top_indices[i].tolist()
                ):
                    top3.append(
                        f"{classes[class_index]}:"
                        f"{probability * 100:.2f}%"
                    )

                rows.append({
                    "image_number": total,
                    "actual_class": actual,
                    "predicted_class": predicted,
                    "prediction_confidence_percent":
                        round(confidence * 100, 2),
                    "top_3_predictions": " | ".join(top3),
                    "original_image": str(original_path),
                    "review_copy": str(copied_path),
                })

            print(
                f"\rProcessed {total}/{len(dataset)} images",
                end="",
                flush=True
            )

    fieldnames = [
        "image_number",
        "actual_class",
        "predicted_class",
        "prediction_confidence_percent",
        "top_3_predictions",
        "original_image",
        "review_copy",
    ]

    with CSV_PATH.open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=fieldnames
        )
        writer.writeheader()
        writer.writerows(rows)

    accuracy = correct / total if total else 0.0

    print("\n\nMISCLASSIFICATION INSPECTION COMPLETE")
    print("=" * 55)
    print(f"Validation images: {total}")
    print(f"Correct predictions: {correct}")
    print(f"Incorrect predictions: {len(rows)}")
    print(f"Accuracy: {accuracy:.4%}")
    print(f"\nCSV report: {CSV_PATH}")
    print(f"Image review folders: {OUTPUT_DIR}")

    print("\nErrors by actual -> predicted class:")
    counts = {}

    for row in rows:
        key = (
            row["actual_class"],
            row["predicted_class"]
        )
        counts[key] = counts.get(key, 0) + 1

    for (actual, predicted), count in sorted(
        counts.items(),
        key=lambda item: (-item[1], item[0])
    ):
        print(f"{actual} -> {predicted}: {count}")


if __name__ == "__main__":
    main()
