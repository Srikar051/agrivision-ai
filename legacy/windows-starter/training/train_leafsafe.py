
import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "dataset_leafsafe"
OUTPUT_DIR = ROOT / "models" / "leafsafe_v1"

IMAGE_SIZE = 224

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def calculate_metrics(confusion):
    class_count = confusion.shape[0]

    precisions = []
    recalls = []
    f1_scores = []

    correct = int(np.trace(confusion))
    total = int(confusion.sum())

    for i in range(class_count):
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

    return {
        "accuracy": correct / total if total else 0.0,
        "macro_precision": float(np.mean(precisions)),
        "macro_recall": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1_scores)),
        "confusion_matrix": confusion.tolist(),
    }


def evaluate(model, loader, criterion, device, class_count):
    model.eval()

    loss_sum = 0.0
    total = 0

    confusion = np.zeros(
        (class_count, class_count),
        dtype=np.int64,
    )

    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            predictions = logits.argmax(dim=1)

            loss_sum += loss.item() * images.size(0)
            total += labels.size(0)

            for actual, predicted in zip(
                labels.cpu().tolist(),
                predictions.cpu().tolist(),
            ):
                confusion[actual, predicted] += 1

    metrics = calculate_metrics(confusion)
    metrics["loss"] = loss_sum / max(total, 1)

    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="Train AgriVision AI using leaf-aware dataset"
    )

    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=5)

    parser.add_argument(
        "--weights",
        choices=["default", "none"],
        default="default",
        help="Use ImageNet pretrained weights or train without them.",
    )

    args = parser.parse_args()

    train_dir = DATA_DIR / "train"
    val_dir = DATA_DIR / "val"

    if not train_dir.is_dir() or not val_dir.is_dir():
        raise SystemExit(
            f"Leaf-safe dataset not found: {DATA_DIR}"
        )

    if OUTPUT_DIR.exists():
        raise SystemExit(
            f"Output directory already exists: {OUTPUT_DIR}\n"
            "Inspect it first. Do not overwrite a previous training run."
        )

    seed_everything(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 65)
    print("AGRIVISION AI — LEAF-AWARE MODEL TRAINING")
    print("=" * 65)

    print("Device:", device)
    print("Dataset:", DATA_DIR)
    print("Seed:", args.seed)

    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(12),
        transforms.ColorJitter(
            brightness=0.12,
            contrast=0.12,
            saturation=0.10,
        ),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    validation_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    train_dataset = datasets.ImageFolder(
        train_dir,
        transform=train_transform,
    )

    val_dataset = datasets.ImageFolder(
        val_dir,
        transform=validation_transform,
    )

    if train_dataset.classes != val_dataset.classes:
        raise SystemExit(
            "Train/validation class order mismatch.\n"
            f"Train: {train_dataset.classes}\n"
            f"Validation: {val_dataset.classes}"
        )

    if len(train_dataset) == 0 or len(val_dataset) == 0:
        raise SystemExit("Training or validation dataset is empty.")

    classes = train_dataset.classes
    class_count = len(classes)

    if class_count != 6:
        raise SystemExit(
            f"Expected six classes, found {class_count}: {classes}"
        )

    print("\nClasses:")
    for index, name in enumerate(classes):
        print(f"{index}: {name}")

    print("\nTraining images:", len(train_dataset))
    print("Validation images:", len(val_dataset))

    print("\nTraining class counts:")

    class_counts = np.bincount(
        train_dataset.targets,
        minlength=class_count,
    )

    for name, count in zip(classes, class_counts):
        print(f"{name}: {int(count)}")

    if np.any(class_counts == 0):
        raise SystemExit("At least one training class is empty.")

    # Gentle inverse-square-root weighting.
    # This reduces the impact of class imbalance without
    # aggressively oversampling the smallest class.
    weights = 1.0 / np.sqrt(class_counts.astype(np.float32))
    weights = weights / weights.mean()

    class_weights = torch.tensor(
        weights,
        dtype=torch.float32,
        device=device,
    )

    generator = torch.Generator()
    generator.manual_seed(args.seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        generator=generator,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    # -----------------------------------------------------
    # MODEL
    # -----------------------------------------------------

    print("\nLoading EfficientNet-B0...")

    if args.weights == "default":
        try:
            model = models.efficientnet_b0(
                weights=models.EfficientNet_B0_Weights.DEFAULT
            )
        except Exception as exc:
            raise SystemExit(
                "Could not load ImageNet pretrained weights.\n"
                "Check internet access or use --weights none.\n"
                f"Details: {exc}"
            )
    else:
        model = models.efficientnet_b0(weights=None)

    in_features = model.classifier[1].in_features

    model.classifier[1] = nn.Linear(
        in_features,
        class_count,
    )

    model = model.to(device)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-4,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2,
    )

    # -----------------------------------------------------
    # OUTPUT SETUP
    # -----------------------------------------------------

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

    classes_path = OUTPUT_DIR / "classes.json"

    classes_path.write_text(
        json.dumps(classes, indent=2),
        encoding="utf-8",
    )

    config = {
        "architecture": "EfficientNet-B0",
        "dataset": str(DATA_DIR),
        "training_images": len(train_dataset),
        "validation_images": len(val_dataset),
        "classes": classes,
        "image_size": IMAGE_SIZE,
        "mean": MEAN,
        "std": STD,
        "epochs_requested": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "seed": args.seed,
        "patience": args.patience,
        "pretrained_weights": args.weights,
        "class_weighting": "inverse_square_root",
        "device": str(device),
    }

    (OUTPUT_DIR / "training_config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )

    history = []

    best_macro_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0

    best_model_path = OUTPUT_DIR / "best_model.pth"

    # -----------------------------------------------------
    # TRAINING
    # -----------------------------------------------------

    for epoch in range(1, args.epochs + 1):
        model.train()

        train_loss_sum = 0.0
        train_correct = 0
        train_total = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = criterion(logits, labels)

            loss.backward()
            optimizer.step()

            train_loss_sum += loss.item() * images.size(0)

            train_correct += (
                logits.argmax(dim=1) == labels
            ).sum().item()

            train_total += labels.size(0)

        train_loss = train_loss_sum / max(train_total, 1)
        train_accuracy = train_correct / max(train_total, 1)

        val_metrics = evaluate(
            model,
            val_loader,
            criterion,
            device,
            class_count,
        )

        scheduler.step(val_metrics["macro_f1"])

        current_lr = optimizer.param_groups[0]["lr"]

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_precision": val_metrics["macro_precision"],
            "val_macro_recall": val_metrics["macro_recall"],
            "val_macro_f1": val_metrics["macro_f1"],
            "learning_rate": current_lr,
        }

        history.append(row)

        print(
            f"\nEpoch {epoch:02d}/{args.epochs} | "
            f"Train loss: {train_loss:.4f} | "
            f"Train acc: {train_accuracy:.4f} | "
            f"Val loss: {val_metrics['loss']:.4f} | "
            f"Val acc: {val_metrics['accuracy']:.4f} | "
            f"Val macro F1: {val_metrics['macro_f1']:.4f}"
        )

        # Select the best checkpoint using macro F1,
        # not accuracy alone.
        if val_metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            epochs_without_improvement = 0

            temporary_path = OUTPUT_DIR / "best_model.tmp"

            torch.save(
                model.state_dict(),
                temporary_path,
            )

            temporary_path.replace(best_model_path)

            best_metrics = val_metrics

            print(
                "Saved new best checkpoint. "
                f"Macro F1: {best_macro_f1:.4f}"
            )

        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= args.patience:
            print("\nEarly stopping: validation macro F1 did not improve.")
            break

    # -----------------------------------------------------
    # SAVE HISTORY
    # -----------------------------------------------------

    history_path = OUTPUT_DIR / "training_history.csv"

    with history_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(history[0].keys()),
        )
        writer.writeheader()
        writer.writerows(history)

    # -----------------------------------------------------
    # FINAL REPORT
    # -----------------------------------------------------

    report_lines = [
        "AGRIVISION AI — LEAF-AWARE TRAINING REPORT",
        "=" * 65,
        f"Architecture: EfficientNet-B0",
        f"Dataset: {DATA_DIR}",
        f"Device: {device}",
        f"Best epoch: {best_epoch}",
        f"Training images: {len(train_dataset)}",
        f"Validation images: {len(val_dataset)}",
        f"Best validation macro F1: {best_macro_f1:.4f}",
        f"Validation accuracy at best epoch: {best_metrics['accuracy']:.4f}",
        f"Macro precision: {best_metrics['macro_precision']:.4f}",
        f"Macro recall: {best_metrics['macro_recall']:.4f}",
        "",
        "PER-CLASS METRICS",
        "-" * 65,
    ]

    confusion = np.array(
        best_metrics["confusion_matrix"],
        dtype=np.int64,
    )

    for i, class_name in enumerate(classes):
        tp = int(confusion[i, i])
        actual = int(confusion[i, :].sum())
        predicted = int(confusion[:, i].sum())

        precision = tp / predicted if predicted else 0.0
        recall = tp / actual if actual else 0.0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )

        report_lines.append(
            f"{class_name}: "
            f"precision={precision:.4f}, "
            f"recall={recall:.4f}, "
            f"F1={f1:.4f}, "
            f"support={actual}"
        )

    report_lines.extend([
        "",
        "CONFUSION MATRIX",
        "Rows = actual class; columns = predicted class",
        "",
        str(confusion),
        "",
        "Checkpoint: best_model.pth",
        "Class order: classes.json",
    ])

    report_path = OUTPUT_DIR / "training_report.txt"

    report_path.write_text(
        "\n".join(report_lines),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("TRAINING COMPLETE")
    print("=" * 65)

    print("Best epoch:", best_epoch)
    print("Best validation macro F1:", f"{best_macro_f1:.4f}")
    print("Checkpoint:", best_model_path)
    print("Classes:", classes_path)
    print("History:", history_path)
    print("Report:", report_path)

    print("\nOriginal model was not modified.")


if __name__ == "__main__":
    main()
