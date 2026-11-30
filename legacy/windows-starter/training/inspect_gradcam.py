
import csv
import json
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torch import nn
from torchvision import models, transforms


# --------------------------------------------------
# PROJECT PATHS AND IMPORT CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

# Make the project root available to Python before
# importing modules from the app package.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.gradcam import make_gradcam
from app.predictor import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMAGE_SIZE,
)

MODEL_PATH = ROOT / "models" / "plant_disease_model.pth"
CLASSES_PATH = ROOT / "models" / "classes.json"
ERRORS_CSV = ROOT / "models" / "misclassified_images.csv"
OUTPUT_DIR = ROOT / "models" / "gradcam_review"


# --------------------------------------------------
# IMAGE PREPROCESSING
# Must match app.predictor.py
# --------------------------------------------------

TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


# --------------------------------------------------
# MAIN FUNCTION
# --------------------------------------------------

def main():
    # Verify required files.
    for path in (MODEL_PATH, CLASSES_PATH, ERRORS_CSV):
        if not path.is_file():
            raise SystemExit(f"Required file not found: {path}")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Device: {device}")
    print(f"Project root: {ROOT}")

    # Load class names.
    classes = json.loads(
        CLASSES_PATH.read_text(encoding="utf-8")
    )

    if not classes:
        raise SystemExit("No classes found in classes.json.")

    # Build the same EfficientNet-B0 architecture used
    # by the existing AgriVision AI predictor.
    model = models.efficientnet_b0(weights=None)

    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(
        in_features,
        len(classes),
    )

    # Load the existing checkpoint without modifying it.
    state = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True,
    )

    model.load_state_dict(state)
    model.to(device)
    model.eval()

    # Read misclassified validation images.
    with ERRORS_CSV.open(
        "r",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        errors = list(csv.DictReader(file))

    if not errors:
        print("No misclassified images found.")
        return

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(f"Misclassified images: {len(errors)}")
    print(f"Output folder: {OUTPUT_DIR}")
    print("-" * 60)

    successful = 0
    failures = []

    # --------------------------------------------------
    # GENERATE GRAD-CAM FOR EACH MISCLASSIFIED IMAGE
    # --------------------------------------------------

    for number, row in enumerate(errors, start=1):
        original_path = Path(row["original_image"])

        try:
            actual = row["actual_class"]
            predicted = row["predicted_class"]

            if actual not in classes:
                raise ValueError(
                    f"Actual class not found in classes.json: {actual}"
                )

            if predicted not in classes:
                raise ValueError(
                    f"Predicted class not found in classes.json: {predicted}"
                )

            if not original_path.is_file():
                raise FileNotFoundError(
                    f"Image not found: {original_path}"
                )

            # Load the original image.
            with Image.open(original_path) as image_file:
                original = image_file.convert("RGB")

            # Prepare the model input.
            input_tensor = TRANSFORM(original).unsqueeze(0)

            # Explain the class the model actually predicted.
            predicted_index = classes.index(predicted)

            overlay = make_gradcam(
                model=model,
                input_tensor=input_tensor,
                original_image=original,
                class_index=predicted_index,
                device=device,
            )

            # ------------------------------------------
            # CREATE SIDE-BY-SIDE COMPARISON
            # ------------------------------------------

            width, height = original.size
            header_height = 125

            panel = Image.new(
                "RGB",
                (width * 2, height + header_height),
                (255, 255, 255),
            )

            panel.paste(original, (0, header_height))
            panel.paste(overlay, (width, header_height))

            draw = ImageDraw.Draw(panel)

            draw.text(
                (10, 10),
                f"Actual: {actual}",
                fill=(0, 0, 0),
            )

            draw.text(
                (10, 35),
                f"Predicted: {predicted}",
                fill=(0, 0, 0),
            )

            draw.text(
                (10, 60),
                "Confidence: "
                f"{row['prediction_confidence_percent']}%",
                fill=(0, 0, 0),
            )

            draw.text(
                (10, 85),
                "LEFT: Original image",
                fill=(0, 0, 0),
            )

            draw.text(
                (width + 10, 10),
                "RIGHT: Grad-CAM overlay",
                fill=(180, 0, 0),
            )

            draw.text(
                (width + 10, 35),
                "Highlights regions contributing",
                fill=(0, 0, 0),
            )

            draw.text(
                (width + 10, 55),
                "to the predicted class",
                fill=(0, 0, 0),
            )

            # Save each result separately.
            safe_stem = "".join(
                character if character.isalnum() or character in "-_"
                else "_"
                for character in original_path.stem
            )

            output_name = (
                f"{number:03d}_{safe_stem}_gradcam.jpg"
            )

            output_path = OUTPUT_DIR / output_name

            panel.save(
                output_path,
                format="JPEG",
                quality=92,
            )

            successful += 1

            print(
                f"[{number}/{len(errors)}] "
                f"Saved: {output_name}"
            )

        except Exception as exc:
            message = (
                f"{original_path.name}: "
                f"{type(exc).__name__}: {exc}"
            )

            failures.append(message)
            print(f"[{number}/{len(errors)}] FAILED: {message}")

    # --------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("AGRIVISION AI - GRAD-CAM INSPECTION COMPLETE")
    print("=" * 60)
    print(f"Total misclassified images: {len(errors)}")
    print(f"Heatmaps generated: {successful}")
    print(f"Failures: {len(failures)}")
    print(f"Results saved to: {OUTPUT_DIR}")

    if failures:
        print("\nFailed images:")
        for failure in failures:
            print(f"- {failure}")


if __name__ == "__main__":
    main()
