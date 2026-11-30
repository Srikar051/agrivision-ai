
import json
import logging
import math

from pathlib import Path

import torch
from PIL import Image, ImageOps
from torchvision import models, transforms
from torch import nn


# ============================================================
# LOGGING
# ============================================================

logger = logging.getLogger(__name__)


# ============================================================
# PATH CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "plant_disease_model.pth"
CLASSES_PATH = ROOT / "models" / "classes.json"


# ============================================================
# MODEL CONFIGURATION
# ============================================================

IMAGE_SIZE = 224

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

TOP_K = 3


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

INFERENCE_TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        IMAGENET_MEAN,
        IMAGENET_STD,
    ),
])


# ============================================================
# CUSTOM PREDICTION ERROR
# ============================================================

class PredictionError(RuntimeError):
    """Raised when model inference cannot produce valid results."""


# ============================================================
# PLANT DISEASE PREDICTOR
# ============================================================

class PlantDiseasePredictor:

    def __init__(self):

        # ----------------------------------------------------
        # INITIAL STATE
        # ----------------------------------------------------

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.model = None
        self.classes = []

        self.ready = False
        self.error_message = None

        logger.info(
            "Initializing PlantDiseasePredictor on %s",
            self.device,
        )

        # ----------------------------------------------------
        # LOAD MODEL SAFELY
        # ----------------------------------------------------

        try:
            self._load_model()

        except Exception as exc:

            self.ready = False
            self.model = None
            self.classes = []

            self.error_message = (
                f"Model initialization failed: {exc}"
            )

            logger.exception(
                "Plant disease model initialization failed."
            )

    # ========================================================
    # MODEL LOADING
    # ========================================================

    def _load_model(self):

        # ----------------------------------------------------
        # CHECK REQUIRED FILES
        # ----------------------------------------------------

        if not MODEL_PATH.is_file():

            raise FileNotFoundError(
                f"Model checkpoint not found: {MODEL_PATH}"
            )

        if not CLASSES_PATH.is_file():

            raise FileNotFoundError(
                f"Class configuration not found: {CLASSES_PATH}"
            )

        # ----------------------------------------------------
        # LOAD AND VALIDATE CLASS LABELS
        # ----------------------------------------------------

        try:

            class_data = json.loads(
                CLASSES_PATH.read_text(encoding="utf-8")
            )

        except (json.JSONDecodeError, UnicodeDecodeError) as exc:

            raise ValueError(
                "classes.json contains invalid JSON or encoding."
            ) from exc

        if not isinstance(class_data, list):

            raise ValueError(
                "classes.json must contain a JSON list of class names."
            )

        if not class_data:

            raise ValueError(
                "classes.json contains no class labels."
            )

        if not all(
            isinstance(name, str) and name.strip()
            for name in class_data
        ):

            raise ValueError(
                "Every class label must be a non-empty string."
            )

        if len(set(class_data)) != len(class_data):

            raise ValueError(
                "Duplicate class labels found in classes.json."
            )

        self.classes = class_data

        logger.info(
            "Loaded %d class labels.",
            len(self.classes),
        )

        # ----------------------------------------------------
        # CREATE EFFICIENTNET-B0 ARCHITECTURE
        # ----------------------------------------------------

        model = models.efficientnet_b0(
            weights=None
        )

        in_features = model.classifier[1].in_features

        model.classifier[1] = nn.Linear(
            in_features,
            len(self.classes),
        )

        # ----------------------------------------------------
        # LOAD CHECKPOINT
        # ----------------------------------------------------

        try:

            state = torch.load(
                MODEL_PATH,
                map_location="cpu",
                weights_only=True,
            )

        except Exception as exc:

            raise RuntimeError(
                "Unable to load the model checkpoint."
            ) from exc

        if not isinstance(state, dict):

            raise ValueError(
                "Model checkpoint must contain a state dictionary."
            )

        # Ensure that the checkpoint is a direct state dictionary.
        # This matches the existing training pipeline.
        if not all(
            isinstance(key, str) and torch.is_tensor(value)
            for key, value in state.items()
        ):

            raise ValueError(
                "Checkpoint format is invalid or incompatible. "
                "Expected a direct PyTorch state dictionary."
            )

        # Strict loading detects missing and unexpected parameters.
        try:

            model.load_state_dict(
                state,
                strict=True,
            )

        except RuntimeError as exc:

            raise RuntimeError(
                "Checkpoint parameters do not match the "
                "EfficientNet-B0 architecture or class count."
            ) from exc

        # ----------------------------------------------------
        # MOVE MODEL TO DEVICE
        # ----------------------------------------------------

        model.to(self.device)
        model.eval()

        # ----------------------------------------------------
        # VERIFY CLASSIFIER OUTPUT DIMENSIONS
        # ----------------------------------------------------

        output_features = model.classifier[1].out_features

        if output_features != len(self.classes):

            raise ValueError(
                "Model output count does not match the "
                "number of configured classes."
            )

        # ----------------------------------------------------
        # FINALIZE MODEL
        # ----------------------------------------------------

        self.model = model
        self.ready = True
        self.error_message = None

        logger.info(
            "EfficientNet-B0 loaded successfully. "
            "Classes: %d | Device: %s",
            len(self.classes),
            self.device,
        )

    # ========================================================
    # IMAGE PREPROCESSING
    # ========================================================

    def preprocess(self, image: Image.Image):

        if not isinstance(image, Image.Image):

            raise ValueError(
                "Input must be a valid PIL image."
            )

        try:

            image = ImageOps.exif_transpose(
                image
            ).convert("RGB")

            tensor = INFERENCE_TRANSFORM(
                image
            ).unsqueeze(0)

        except Exception as exc:

            raise ValueError(
                "Image preprocessing failed."
            ) from exc

        if tensor.shape != (1, 3, IMAGE_SIZE, IMAGE_SIZE):

            raise ValueError(
                "Unexpected image tensor dimensions."
            )

        if not torch.isfinite(tensor).all():

            raise ValueError(
                "Image preprocessing produced invalid tensor values."
            )

        return image, tensor

    # ========================================================
    # MODEL PREDICTION
    # ========================================================

    @torch.inference_mode()
    def predict(self, tensor):

        # ----------------------------------------------------
        # MODEL AVAILABILITY
        # ----------------------------------------------------

        if not self.ready or self.model is None:

            raise PredictionError(
                self.error_message
                or "Plant disease model is not available."
            )

        # ----------------------------------------------------
        # INPUT VALIDATION
        # ----------------------------------------------------

        if not torch.is_tensor(tensor):

            raise PredictionError(
                "Prediction input must be a PyTorch tensor."
            )

        if tensor.ndim != 4:

            raise PredictionError(
                "Expected a four-dimensional image tensor."
            )

        if tensor.shape[1:] != (
            3,
            IMAGE_SIZE,
            IMAGE_SIZE,
        ):

            raise PredictionError(
                "Unexpected prediction input dimensions."
            )

        if tensor.shape[0] != 1:

            raise PredictionError(
                "Only one image per prediction is currently supported."
            )

        if not torch.is_floating_point(tensor):

            raise PredictionError(
                "Prediction input must contain floating-point values."
            )

        if not torch.isfinite(tensor).all():

            raise PredictionError(
                "Prediction input contains invalid numerical values."
            )

        # ----------------------------------------------------
        # RUN INFERENCE
        # ----------------------------------------------------

        try:

            input_tensor = tensor.to(
                self.device
            )

            logits = self.model(
                input_tensor
            )

        except Exception as exc:

            logger.exception(
                "Model inference failed."
            )

            raise PredictionError(
                "The model encountered an error during inference."
            ) from exc

        # ----------------------------------------------------
        # OUTPUT VALIDATION
        # ----------------------------------------------------

        if not torch.is_tensor(logits):

            raise PredictionError(
                "The model returned an invalid output."
            )

        if logits.ndim != 2:

            raise PredictionError(
                "The model returned an unexpected output shape."
            )

        if logits.shape[0] != 1:

            raise PredictionError(
                "The model returned an unexpected batch size."
            )

        if logits.shape[1] != len(self.classes):

            raise PredictionError(
                "Model output count does not match class labels."
            )

        if not torch.isfinite(logits).all():

            raise PredictionError(
                "Model produced invalid numerical outputs."
            )

        # ----------------------------------------------------
        # SOFTMAX PROBABILITIES
        # ----------------------------------------------------

        probabilities = torch.softmax(
            logits.float(),
            dim=1,
        )[0]

        if not torch.isfinite(probabilities).all():

            raise PredictionError(
                "Model produced invalid prediction scores."
            )

        if not torch.all(probabilities >= 0):

            raise PredictionError(
                "Model produced negative prediction scores."
            )

        probability_sum = probabilities.sum()

        if not torch.isclose(
            probability_sum,
            torch.tensor(
                1.0,
                device=probabilities.device,
                dtype=probabilities.dtype,
            ),
            atol=1e-4,
        ):

            raise PredictionError(
                "Prediction probabilities failed validation."
            )

        # ----------------------------------------------------
        # TOP-K PREDICTIONS
        # ----------------------------------------------------

        k = min(
            TOP_K,
            len(self.classes),
        )

        values, indices = torch.topk(
            probabilities,
            k=k,
        )

        results = [
            {
                "class_name": self.classes[int(index)],
                "score": float(value),
            }
            for value, index in zip(
                values.cpu(),
                indices.cpu(),
            )
        ]

        # ----------------------------------------------------
        # FINAL RESULT VALIDATION
        # ----------------------------------------------------

        if not results:

            raise PredictionError(
                "The model did not produce any predictions."
            )

        for result in results:

            if not math.isfinite(result["score"]):

                raise PredictionError(
                    "Prediction contains a non-finite score."
                )

            if not 0.0 <= result["score"] <= 1.0:

                raise PredictionError(
                    "Prediction score is outside the valid range."
                )

        return results
