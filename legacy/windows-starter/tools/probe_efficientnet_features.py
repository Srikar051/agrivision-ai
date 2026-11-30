
from pathlib import Path
import sys
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.predictor import PlantDiseasePredictor

DATASET = ROOT / "dataset_leafsafe" / "train"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

def main():
    predictor = PlantDiseasePredictor()

    if not predictor.ready:
        raise RuntimeError(predictor.error_message)

    model = predictor.model
    model.eval()

    images = sorted(
        path for path in DATASET.rglob("*")
        if path.is_file() and path.suffix.lower() in EXTENSIONS
    )[:10]

    if not images:
        raise RuntimeError("No training images found.")

    print("MODEL:", type(model).__name__)
    print("DEVICE:", predictor.device)
    print("TEST IMAGES:", len(images))

    with torch.inference_mode():
        for path in images:
            with Image.open(path) as image:
                _, tensor = predictor.preprocess(image)

            tensor = tensor.to(predictor.device)

            # Extract EfficientNet-B0 feature representation.
            features = model.features(tensor)
            pooled = model.avgpool(features)
            embedding = torch.flatten(pooled, 1)

            # Compare with normal classifier output.
            logits = model.classifier(embedding)
            predictions = predictor.predict(tensor)

            if embedding.ndim != 2:
                raise RuntimeError("Unexpected embedding dimensions.")

            if embedding.shape[1] != 1280:
                raise RuntimeError(
                    f"Expected 1280 features, got {embedding.shape[1]}"
                )

            if not torch.isfinite(embedding).all():
                raise RuntimeError("Non-finite feature values detected.")

            print("\nIMAGE:", path.name)
            print("CLASS:", path.parent.name)
            print("FEATURE SHAPE:", tuple(embedding.shape))
            print("LOGITS SHAPE:", tuple(logits.shape))
            print("FEATURE NORM:", round(embedding.norm().item(), 4))
            print("TOP PREDICTION:", predictions[0])

    print("\nFEATURE EXTRACTION PROBE: PASS")

if __name__ == "__main__":
    main()
