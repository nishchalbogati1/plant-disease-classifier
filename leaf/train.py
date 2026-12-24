"""Train a model.

    python -m leaf.train --model mobilenet
    python -m leaf.train --model small_cnn --epochs 12 --lr 0.002
"""

import argparse
import json
import random
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import DATA_DIR, LeafDataset, make_splits
from .models import build_model, save_model
from .transforms import eval_transform, train_transform


def run_epoch(model, loader, loss_fn, device, optimizer=None, scheduler=None):
    """One pass over the data. Learns only when an optimizer is given."""
    training = optimizer is not None
    model.train(training)
    total_loss = correct = seen = 0

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            scores = model(images)             # 1. predict
            loss = loss_fn(scores, labels)     # 2. measure how wrong it is
            if training:
                optimizer.zero_grad()
                loss.backward()                # 3. find how each weight contributed
                optimizer.step()               # 4. adjust the weights
                scheduler.step()
            total_loss += loss.item() * len(labels)
            correct += (scores.argmax(1) == labels).sum().item()
            seen += len(labels)
    return total_loss / seen, correct / seen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["mobilenet", "small_cnn"], default="mobilenet")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--data", default=DATA_DIR)
    parser.add_argument("--weights-file", help="local copy of the pretrained weights")
    args = parser.parse_args()

    random.seed(42)
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    splits = make_splits(args.data)
    print({name: len(items) for name, items in splits.items()}, "on", device, flush=True)
    train_loader = DataLoader(LeafDataset(splits["train"], train_transform), args.batch_size,
                              shuffle=True, drop_last=True, num_workers=args.workers)
    val_loader = DataLoader(LeafDataset(splits["val"], eval_transform), 64, num_workers=args.workers)

    model = build_model(args.model, pretrained=True, weights_file=args.weights_file).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=len(train_loader))

    Path("models").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    history, best = [], 0.0
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        train_loss, train_acc = run_epoch(model, train_loader, loss_fn, device, optimizer, scheduler)
        val_loss, val_acc = run_epoch(model, val_loader, loss_fn, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
                        "val_loss": val_loss, "val_acc": val_acc})
        print(f"epoch {epoch}: train {train_acc:.3f}  val {val_acc:.3f}  ({time.time() - start:.0f}s)", flush=True)

        # Keep the version that did best on validation data, not the last one.
        if val_acc > best:
            best = val_acc
            save_model(model, args.model, f"models/{args.model}.pt")
    Path(f"results/{args.model}_history.json").write_text(json.dumps(history, indent=2))


if __name__ == "__main__":
    main()
