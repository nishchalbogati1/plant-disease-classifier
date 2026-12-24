"""How well can the disease be guessed WITHOUT looking at the leaf?

    python -m leaf.background_check

A simple classifier sees only 8 pixels from the edge of each photo (corners
and edge midpoints), which are almost always background. If it beats random
guessing by a lot, the dataset contains shortcuts, and accuracy on it says
less about real farms than it seems to.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier

from .data import CLASS_NAMES, DATA_DIR, make_splits


def edge_pixels(path):
    with Image.open(path) as image:
        pixels = np.asarray(image.convert("RGB"))
    rows = [0, pixels.shape[0] // 2, pixels.shape[0] - 1]
    cols = [0, pixels.shape[1] // 2, pixels.shape[1] - 1]
    points = [(r, c) for r in rows for c in cols if (r, c) != (rows[1], cols[1])]
    return np.concatenate([pixels[r, c] for r, c in points])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=DATA_DIR)
    args = parser.parse_args()

    splits = make_splits(args.data)
    features = {name: np.stack([edge_pixels(p) for p, _ in splits[name]]) for name in ("train", "test")}
    labels = {name: [label for _, label in splits[name]] for name in ("train", "test")}

    forest = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
    forest.fit(features["train"], labels["train"])
    accuracy = forest.score(features["test"], labels["test"])
    chance = 1 / len(CLASS_NAMES)
    print(f"Accuracy from 8 edge pixels: {accuracy:.1%} (random guessing: about {chance:.0%})")
    Path("results/background_check.json").write_text(json.dumps({"accuracy": accuracy, "chance": chance}))


if __name__ == "__main__":
    main()
