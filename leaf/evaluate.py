"""Measure a trained model on the test photos, which it has never seen.

    python -m leaf.evaluate --model mobilenet
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader

from .data import CLASS_NAMES, DATA_DIR, LeafDataset, make_splits
from .models import load_model
from .transforms import eval_transform


def plot_confusion(matrix, path):
    shares = matrix / matrix.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    ax.imshow(shares, cmap="Greens", vmin=0, vmax=1)
    ax.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    for row in range(len(matrix)):
        for col in range(len(matrix)):
            if matrix[row, col]:
                ax.text(col, row, matrix[row, col], ha="center", va="center",
                        color="white" if shares[row, col] > 0.6 else "black")
    ax.set_title("Test photos by actual and predicted class")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["mobilenet", "small_cnn"], default="mobilenet")
    parser.add_argument("--data", default=DATA_DIR)
    args = parser.parse_args()

    model = load_model(f"models/{args.model}.pt")
    loader = DataLoader(LeafDataset(make_splits(args.data)["test"], eval_transform), 64)
    actual, predicted = [], []
    with torch.no_grad():
        for images, labels in loader:
            predicted += model(images).argmax(1).tolist()
            actual += labels.tolist()

    print(classification_report(actual, predicted, target_names=CLASS_NAMES, digits=3))
    report = classification_report(actual, predicted, target_names=CLASS_NAMES, output_dict=True)
    Path("results").mkdir(exist_ok=True)
    Path(f"results/{args.model}_test.json").write_text(json.dumps(report, indent=2))
    plot_confusion(confusion_matrix(actual, predicted), f"results/{args.model}_confusion.png")


if __name__ == "__main__":
    main()
