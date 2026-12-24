"""Predict the disease shown in a photo.

    python -m leaf.predict examples/late_blight.jpg
"""

import argparse

import torch
from PIL import Image, ImageOps

from .data import CLASS_NAMES
from .models import load_model
from .transforms import eval_transform

DEFAULT_MODEL = "models/mobilenet.pt"


def open_image(file):
    """Open a photo the right way up. Phones store rotation separately."""
    return ImageOps.exif_transpose(Image.open(file)).convert("RGB")


def predict(model, image, top_k=3):
    """Return the top_k (class name, probability) pairs, most likely first."""
    batch = eval_transform(image).unsqueeze(0)
    with torch.no_grad():
        probabilities = model(batch).softmax(dim=1)[0]
    values, indices = probabilities.topk(top_k)
    return [(CLASS_NAMES[i], v) for i, v in zip(indices.tolist(), values.tolist())]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="+")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()

    model = load_model(args.model)
    for path in args.images:
        print(path)
        for name, probability in predict(model, open_image(path)):
            print(f"  {probability:6.1%}  {name}")


if __name__ == "__main__":
    main()
