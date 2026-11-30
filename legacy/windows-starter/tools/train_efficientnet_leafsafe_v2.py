
import argparse
import csv
import hashlib
import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "dataset_leafsafe" / "train"
OUTPUT_DIR = ROOT / "experiments" / "efficientnet_leafsafe_v2"
CLASSES_PATH = ROOT / "models" / "classes.json"

SEED = 42
IMAGE_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(min(4, os.cpu_count() or 1))


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_records(classes):
    records = []
    for label, name in enumerate(classes):
        folder = DATA_DIR / name
        if not folder.is_dir():
            raise FileNotFoundError(folder)

        for path in sorted(folder.rglob("*")):
            if path.is_file() and path.suffix.lower() in EXTENSIONS:
                records.append({
                    "path": path,
                    "label": label,
                    "class_name": name,
                    "sha256": file_hash(path),
                })

    if not records:
        raise RuntimeError("No training images found.")

    return records


def create_internal_split(records):
    """
    Groups exact duplicates together, then makes a
    deterministic stratified development split.

    This is NOT a physical-leaf-group split.
    """
    by_class = defaultdict(lambda: defaultdict(list))

    for record in records:
        by_class[record["label"]][record["sha256"]].append(record)

    rng = random.Random(SEED)
    train, dev = [], []

    for label in sorted(by_class):
        groups = list(by_class[label].values())
        rng.shuffle(groups)

        if len(groups) < 2:
            raise RuntimeError(
                f"Not enough independent hashes in class {label}"
            )

        dev_count = max(1, round(len(groups) * 0.15))
        dev_count = min(dev_count, len(groups) - 1)

        for group in groups[:dev_count]:
            dev.extend(group)

        for group in groups[dev_count:]:
            train.extend(group)

    train_hashes = {r["sha256"] for r in train}
    dev_hashes = {r["sha256"] for r in dev}

    if train_hashes & dev_hashes:
        raise RuntimeError("Internal split contains exact duplicates.")

    return train, dev


TRAIN_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(
        brightness=0.15,
        contrast=0.15,
        saturation=0.10,
    ),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


class LeafDataset(Dataset):
    def __init__(self, records, transform):
        self.records = records
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]

        with Image.open(record["path"]) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            tensor = self.transform(image)

        return tensor, record["label"]


def create_model(pretrained):
    if pretrained:
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
    else:
        weights = None

    model = models.efficientnet_b0(weights=weights)
    features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(features, 6)
    return model


def run_epoch(model, loader, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    correct = 0
    count = 0

    context = torch.enable_grad() if training else torch.no_grad()

    with context:
        for images, labels in loader:
            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = criterion(logits, labels)

            if training:
                loss.backward()
                optimizer.step()

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            correct += (logits.argmax(1) == labels).sum().item()
            count += batch_size

    return {
        "loss": total_loss / count,
        "accuracy": correct / count,
    }


def save_manifest(path, records, split):
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        for record in records:
            writer.writerow([
                split,
                str(record["path"].relative_to(ROOT)),
                record["class_name"],
                record["sha256"],
            ])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument(
        "--pretrained",
        action="store_true",
        help="Use generic ImageNet pretrained weights",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate data and split without training",
    )
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        parser.error("Invalid training arguments.")

    set_seed(SEED)

    classes = json.loads(CLASSES_PATH.read_text(encoding="utf-8"))
    if len(classes) != 6 or len(set(classes)) != 6:
        raise RuntimeError("Expected six unique class labels.")

    records = load_records(classes)
    train_records, dev_records = create_internal_split(records)

    print("EFFICIENTNET-B0 LEAFSAFE V2")
    print("=" * 55)
    print("Total available:", len(records))
    print("Training:", len(train_records))
    print("Internal development:", len(dev_records))
    print("Reserved external validation: NOT ACCESSED")
    print("Pretrained ImageNet:", args.pretrained)
    print("Device: CPU")

    if args.dry_run:
        print("\nDRY RUN PASSED")
        print("No checkpoint created.")
        return

    if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
        raise RuntimeError(
            "Output directory is not empty. "
            "Preserve the existing run before starting another."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    manifest_path = OUTPUT_DIR / "split_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([
            "split", "path", "class_name", "sha256"
        ])

    save_manifest(manifest_path, train_records, "train")
    save_manifest(manifest_path, dev_records, "internal_dev")

    train_loader = DataLoader(
        LeafDataset(train_records, TRAIN_TRANSFORM),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )

    dev_loader = DataLoader(
        LeafDataset(dev_records, EVAL_TRANSFORM),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = create_model(args.pretrained)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=0.0001,
    )

    best_accuracy = -1.0
    history = []
    start = time.time()

    for epoch in range(1, args.epochs + 1):
        train_result = run_epoch(
            model, train_loader, criterion, optimizer
        )
        dev_result = run_epoch(
            model, dev_loader, criterion
        )

        entry = {
            "epoch": epoch,
            "train_loss": train_result["loss"],
            "train_accuracy": train_result["accuracy"],
            "dev_loss": dev_result["loss"],
            "dev_accuracy": dev_result["accuracy"],
        }
        history.append(entry)

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train loss {train_result['loss']:.4f} | "
            f"train acc {train_result['accuracy']:.2%} | "
            f"dev loss {dev_result['loss']:.4f} | "
            f"dev acc {dev_result['accuracy']:.2%}",
            flush=True,
        )

        if dev_result["accuracy"] > best_accuracy:
            best_accuracy = dev_result["accuracy"]
            torch.save(
                model.state_dict(),
                OUTPUT_DIR / "best_model.pth",
            )
            print("  New best checkpoint saved.", flush=True)

    report = {
        "architecture": "efficientnet_b0",
        "classes": classes,
        "seed": SEED,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "pretrained_imagenet": args.pretrained,
        "training_images": len(train_records),
        "internal_dev_images": len(dev_records),
        "best_internal_dev_accuracy": best_accuracy,
        "elapsed_seconds": round(time.time() - start, 1),
        "external_validation_used": False,
        "split_limitation": (
            "Internal split groups exact file hashes only. "
            "Physical-leaf group independence is not established."
        ),
        "history": history,
    }

    (OUTPUT_DIR / "training_report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\nTRAINING COMPLETE")
    print("Best checkpoint:", OUTPUT_DIR / "best_model.pth")
    print("Report:", OUTPUT_DIR / "training_report.json")
    print("Existing production checkpoint untouched.")


if __name__ == "__main__":
    main()
