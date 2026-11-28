"""Experimental IP102 ONNX inference. Biological names unverified."""

from pathlib import Path
import threading

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps


class PestONNXRuntime:
    def __init__(self, model_path, threads=4):
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(
            str(Path(model_path)),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        inp = self.session.get_inputs()[0]
        if inp.shape != [1, 3, 640, 640] or inp.type != "tensor(float)":
            raise ValueError("Unexpected model input")
        self.input_name = inp.name
        self.lock = threading.Lock()

    @staticmethod
    def preprocess(image):
        image = ImageOps.exif_transpose(image).convert("RGB")
        width, height = image.size
        if not (
            0 < width <= 6000 and 0 < height <= 6000
            and width * height <= 20_000_000
        ):
            raise ValueError("Image dimensions exceed supported limits")

        ratio = min(640 / width, 640 / height)
        nw, nh = max(1, round(width * ratio)), max(1, round(height * ratio))
        left, top = (640 - nw) // 2, (640 - nh) // 2

        resized = image.resize((nw, nh), Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (640, 640), (114, 114, 114))
        canvas.paste(resized, (left, top))
        array = np.asarray(canvas, dtype=np.float32) / 255.0
        tensor = np.ascontiguousarray(array.transpose(2, 0, 1)[None])
        return tensor, (width, height, left, top, nw / width, nh / height)

    @staticmethod
    def nms(boxes, scores, threshold):
        order = np.argsort(-scores, kind="stable")
        keep = []
        while order.size:
            current = int(order[0])
            keep.append(current)
            rest = order[1:]
            if not rest.size:
                break
            low = np.maximum(boxes[current, :2], boxes[rest, :2])
            high = np.minimum(boxes[current, 2:], boxes[rest, 2:])
            intersection = np.maximum(high - low, 0).prod(axis=1)
            areas = np.maximum(boxes[rest, 2:] - boxes[rest, :2], 0).prod(axis=1)
            area = np.maximum(boxes[current, 2:] - boxes[current, :2], 0).prod()
            iou = intersection / np.maximum(area + areas - intersection, 1e-9)
            order = rest[iou <= threshold]
        return keep

    def predict(self, image, confidence=0.25, iou=0.45, max_detections=100):
        if not (0 < confidence <= 1 and 0 < iou <= 1):
            raise ValueError("Invalid confidence or IoU threshold")
        if not isinstance(max_detections, int) or not 1 <= max_detections <= 300:
            raise ValueError("Invalid detection limit")

        tensor, geometry = self.preprocess(image)
        with self.lock:
            raw = self.session.run(None, {self.input_name: tensor})[0]

        if raw.shape != (1, 106, 8400) or not np.isfinite(raw).all():
            raise RuntimeError("Unexpected or nonfinite model output")

        predictions = raw[0].T
        classes = predictions[:, 4:].argmax(axis=1)
        scores = predictions[np.arange(len(predictions)), 4 + classes]
        selected = np.flatnonzero(scores >= confidence)

        # Bound postprocessing work; retain highest-scoring candidates.
        selected = selected[
            np.argsort(-scores[selected], kind="stable")[:3000]
        ]
        classes, scores = classes[selected], scores[selected]
        xywh = predictions[selected, :4]
        boxes = np.column_stack((
            xywh[:, 0] - xywh[:, 2] / 2,
            xywh[:, 1] - xywh[:, 3] / 2,
            xywh[:, 0] + xywh[:, 2] / 2,
            xywh[:, 1] + xywh[:, 3] / 2,
        ))

        keep = []
        for class_id in np.unique(classes):
            indices = np.flatnonzero(classes == class_id)
            keep.extend(indices[self.nms(boxes[indices], scores[indices], iou)])
        keep = sorted(keep, key=lambda k: (-float(scores[k]), int(k)))
        keep = keep[:max_detections]

        width, height, left, top, sx, sy = geometry
        detections = []
        for index in keep:
            box = boxes[index].astype(np.float64)
            box[[0, 2]] = np.clip((box[[0, 2]] - left) / sx, 0, width)
            box[[1, 3]] = np.clip((box[[1, 3]] - top) / sy, 0, height)
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            class_id = int(classes[index])
            detections.append({
                "class_id": class_id,
                "label": f"ip102_{class_id:03d}",
                "confidence": float(scores[index]),
                "box_xyxy": box.tolist(),
            })

        return {
            "status": "experimental_pest_detection",
            "image_width": width,
            "image_height": height,
            "coordinate_system": "exif_oriented_image_pixels",
            "detections": detections,
            "confidence_threshold": confidence,
            "iou_threshold": iou,
            "class_names_verified": False,
            "field_validated": False,
            "farmer_advisory_authorized": False,
            "notice": (
                "Scores are uncalibrated. No detections does not establish "
                "that the crop is pest-free."
            ),
        }
