"""CPU ONNX inference for the optional multicrop field candidate."""

import json
import re
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps


def load_pixels(path):
    with Image.open(path) as source:
        photo = ImageOps.exif_transpose(source).convert("RGB")
        photo = photo.resize((224, 224), Image.Resampling.BILINEAR)
        return np.ascontiguousarray(np.asarray(photo).transpose(2, 0, 1)[None, ...])


def crop_name(label):
    name = " ".join(re.findall(r"[a-z0-9]+", label.split("___", 1)[0].casefold()))
    return {
        "corn maize": "corn", "maize": "corn",
        "pepper bell": "bell pepper", "cherry including sour": "cherry",
    }.get(name, name)

class FieldCandidatePredictor:
    def __init__(self, folder=None):
        folder = folder or (Path(__file__).resolve().parents[1] / "models/field_candidate_v1")
        metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
        self.labels = metadata["classes"]
        self.label_crops = tuple(crop_name(label) for label in self.labels)
        self.available_crops = frozenset(self.label_crops)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(folder / "model.onnx"), sess_options=options,
            providers=["CPUExecutionProvider"],
        )

    def predict(self, path, top_k=3, *, crop_hint=""):
        logits = self.session.run(["logits"], {"pixels": load_pixels(path)})[0][0]
        if logits.shape != (len(self.labels),) or not np.isfinite(logits).all():
            raise ValueError("Invalid field candidate logits")
        probabilities = np.exp(logits - logits.max())
        probabilities /= probabilities.sum()
        ranking = np.argsort(-probabilities, kind="stable")
        if crop_hint:
            if crop_hint not in self.available_crops:
                raise ValueError(f"Unsupported crop hint: {crop_hint}")
            ranking = [index for index in ranking if self.label_crops[index] == crop_hint]
        indices = ranking[:top_k]
        return {
            **({"crop_hint": crop_hint} if crop_hint else {}),
            "top_predictions": [
                {"class_name": self.labels[index], "score": float(probabilities[index])}
                for index in indices
            ],
            "model_variant": "field_candidate_v1",
            "field_validated": False,
            "farmer_advisory_authorized": False,
        }
