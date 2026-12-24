"""Grad-CAM: show which parts of the photo pushed the model to its answer."""

import torch
import torch.nn.functional as F
from matplotlib import colormaps
from PIL import Image

from .transforms import eval_transform


def grad_cam(model, image, class_index=None):
    """Return a heatmap (height x width, values 0 to 1) for a MobileNet model.

    The last block outputs many small feature maps. The gradient says how much
    each map matters for the chosen class, so the heatmap is the sum of the
    maps weighted by importance.
    """
    saved = {}

    def keep(_module, _inputs, output):
        output.retain_grad()
        saved["maps"] = output

    hook = model.blocks[-1].register_forward_hook(keep)
    try:
        scores = model(eval_transform(image).unsqueeze(0))
        if class_index is None:
            class_index = scores.argmax(1).item()
        model.zero_grad()
        scores[0, class_index].backward()
    finally:
        hook.remove()

    maps = saved["maps"]
    importance = maps.grad.mean(dim=(2, 3), keepdim=True)
    heatmap = F.relu((importance * maps).sum(dim=1, keepdim=True)).detach()
    heatmap = F.interpolate(heatmap, size=(image.height, image.width), mode="bilinear", align_corners=False)[0, 0]
    return heatmap / heatmap.max() if heatmap.max() > 0 else heatmap


def overlay(image, heatmap, strength=0.45):
    """Blend the heatmap over the photo (red = most influence)."""
    colours = Image.fromarray(colormaps["jet"](heatmap.numpy(), bytes=True)).convert("RGB")
    return Image.blend(image, colours, strength)
