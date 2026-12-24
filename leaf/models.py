"""The two models that are compared, plus saving and loading."""

import timm
import torch
from torch import nn

from .data import CLASS_NAMES


class SmallCNN(nn.Module):
    """A convolutional network trained from scratch, as the baseline.

    Each block looks for patterns (convolution), keeps the useful ones (ReLU)
    and halves the image size (pooling).
    """

    def __init__(self, num_classes=len(CLASS_NAMES)):
        super().__init__()

        def block(inputs, outputs):
            return nn.Sequential(
                nn.Conv2d(inputs, outputs, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(outputs),
                nn.ReLU(),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(block(3, 16), block(16, 32), block(32, 64), block(64, 128))
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build_model(name, pretrained=False, weights_file=None):
    """name: "small_cnn" or "mobilenet" (MobileNetV3-Small)."""
    if name == "small_cnn":
        return SmallCNN()
    if name == "mobilenet":
        extra = {"pretrained_cfg_overlay": {"file": weights_file}} if weights_file else {}
        return timm.create_model(
            "mobilenetv3_small_100.lamb_in1k",
            pretrained=pretrained, num_classes=len(CLASS_NAMES), **extra,
        )
    raise ValueError(f"Unknown model: {name}")


def save_model(model, name, path):
    """Save in half precision, which halves the file size."""
    state = {k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()}
    torch.save({"model": name, "classes": CLASS_NAMES, "state": state}, path)


def load_model(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["classes"] != CLASS_NAMES:
        raise ValueError("This model was trained with a different list of classes.")
    model = build_model(checkpoint["model"])
    model.load_state_dict(checkpoint["state"])
    return model.eval()
