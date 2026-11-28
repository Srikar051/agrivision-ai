import numpy as np
import torch
from PIL import Image

from app.predictor import IMAGENET_MEAN, IMAGENET_STD, IMAGE_SIZE


def make_gradcam(model, input_tensor, original_image, class_index, device):
    """
    Grad-CAM for torchvision EfficientNet-B0. Returns an RGB PIL image overlay.
    Hooks the last convolutional feature block and always removes hooks afterwards.
    """
    activations = []
    gradients = []
    target_layer = model.features[-1]

    def forward_hook(_module, _inputs, output):
        activations.append(output)

    def backward_hook(_module, _grad_input, grad_output):
        gradients.append(grad_output[0])

    h1 = target_layer.register_forward_hook(forward_hook)
    h2 = target_layer.register_full_backward_hook(backward_hook)
    try:
        model.eval()
        x = input_tensor.to(device).detach().requires_grad_(True)
        model.zero_grad(set_to_none=True)
        logits = model(x)
        score = logits[0, class_index]
        score.backward()

        acts = activations[0][0]
        grads = gradients[0][0]
        weights = grads.mean(dim=(1, 2))
        cam = (weights[:, None, None] * acts).sum(dim=0).relu()
        cam = cam.detach().cpu().numpy()
        if cam.max() > cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        else:
            cam = np.zeros_like(cam)

        heat = Image.fromarray(np.uint8(cam * 255)).resize(original_image.size, Image.Resampling.BILINEAR)
        # Pure-PIL blend keeps OpenCV optional.
        heat_rgb = Image.new("RGB", original_image.size, (255, 0, 0))
        alpha = np.asarray(heat, dtype=np.float32) / 255.0 * 0.45
        base = np.asarray(original_image.convert("RGB"), dtype=np.float32)
        red = np.asarray(heat_rgb, dtype=np.float32)
        overlay = (base * (1 - alpha[..., None]) + red * alpha[..., None]).clip(0, 255).astype(np.uint8)
        return Image.fromarray(overlay)
    finally:
        h1.remove()
        h2.remove()
