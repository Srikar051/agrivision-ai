
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PIL import Image
from app.predictor import PlantDiseasePredictor

DATASET = (
    ROOT / "datasets" / "external"
    / "PlantDoc-Extracted" / "unsupported_crops"
)

predictor = PlantDiseasePredictor()

if not predictor.ready:
    raise RuntimeError(
        f"Model failed to load: {predictor.error_message}"
    )

images = sorted(
    path for path in DATASET.rglob("*")
    if path.is_file()
    and path.suffix.lower() in {
        ".jpg", ".jpeg", ".png", ".webp"
    }
)

if not images:
    raise RuntimeError("No PlantDoc images found.")

sample = images[0]

with Image.open(sample) as image:
    processed_image, tensor = predictor.preprocess(image)

results = predictor.predict(tensor)

print("\nOOD PREDICTION PROBE")
print("====================")
print("Image:", sample.relative_to(ROOT))
print("Model ready:", predictor.ready)
print("Device:", predictor.device)
print("Classes:", predictor.classes)
print("Processed image:", type(processed_image))
print("Tensor type:", type(tensor))
print("Tensor shape:", tuple(tensor.shape))
print("Output type:", type(results).__name__)
print("Predictions:")

for item in results:
    print(item)
