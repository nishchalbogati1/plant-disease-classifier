"""Find the images, work out which photos show the same leaf, and split them.

PlantVillage contains several photos of each leaf. If photos of one leaf end
up in both training and test data, the model can score well by recognising the
leaf instead of the disease. So the split is made by leaf, never by photo.
"""

import json
import random
import re
from collections import defaultdict
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset

DATA_DIR = Path("data/PlantVillage-Dataset")

# Folder name in the dataset -> name shown to people. The order fixes the
# class numbers the model learns, so never reorder it after training.
CLASSES = {
    "Tomato___Bacterial_spot": "Bacterial spot",
    "Tomato___Early_blight": "Early blight",
    "Tomato___Late_blight": "Late blight",
    "Tomato___Leaf_Mold": "Leaf mold",
    "Tomato___Septoria_leaf_spot": "Septoria leaf spot",
    "Tomato___Spider_mites Two-spotted_spider_mite": "Spider mites",
    "Tomato___Target_Spot": "Target spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "Yellow leaf curl virus",
    "Tomato___Tomato_mosaic_virus": "Mosaic virus",
    "Tomato___healthy": "Healthy",
}
CLASS_NAMES = list(CLASSES.values())

# Photos without leaf information are grouped in runs of this many camera
# numbers, because neighbouring photos often show the same leaf.
BLOCK_SIZE = 20


def leaf_id(filename, folder, leaf_map):
    """Return an id shared by all photos that (probably) show the same leaf."""
    name = filename.split("___")[-1].rsplit(".", 1)[0].strip()

    # 1. The dataset's own leaf map, when it covers this photo.
    for entry in leaf_map.get(name.lower(), []):
        if entry.split(":::")[0][:18] == folder[:18]:
            return f"map:{entry}"

    # 2. Names such as "GHLB2 Leaf 115.1" contain the leaf number.
    match = re.match(r"(.*\bLeaf \d+)", name, flags=re.IGNORECASE)
    if match:
        return f"{folder}:{match.group(1).lower()}"

    # 3. Otherwise group neighbouring camera numbers.
    match = re.search(r"(\d+)\D*$", name)
    if match:
        prefix = name[:match.start()].strip().lower()
        return f"{folder}:{prefix}:block{int(match.group(1)) // BLOCK_SIZE}"
    return f"{folder}:{name.lower()}"


def make_splits(data_dir=DATA_DIR, max_per_class=1000, val=0.15, test=0.15, seed=42):
    """Return {"train": [...], "val": [...], "test": [...]} of (path, class number)."""
    data_dir = Path(data_dir)
    leaf_map = json.loads((data_dir / "leaf-map.json").read_text(encoding="utf-8"))
    rng = random.Random(seed)
    splits = {"train": [], "val": [], "test": []}

    for label, folder in enumerate(CLASSES):
        groups = defaultdict(list)
        for path in sorted((data_dir / "raw" / "color" / folder).iterdir()):
            groups[leaf_id(path.name, folder, leaf_map)].append(path)
        for name, items in split_groups(groups, max_per_class, val, test, rng).items():
            splits[name] += [(path, label) for path in items]
    return splits


def split_groups(groups, max_items, val, test, rng):
    """Share out whole groups, so no group is ever in two splits."""
    order = sorted(groups)
    rng.shuffle(order)

    kept, total = [], 0
    for key in order:
        if total >= max_items:
            break
        kept.append(key)
        total += len(groups[key])

    result = {"train": [], "val": [], "test": []}
    for key in kept:
        if len(result["test"]) < test * total:
            target = "test"
        elif len(result["val"]) < val * total:
            target = "val"
        else:
            target = "train"
        result[target] += groups[key]
    return result


class LeafDataset(Dataset):
    def __init__(self, items, transform):
        self.items = items
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        path, label = self.items[index]
        with Image.open(path) as image:
            return self.transform(image.convert("RGB")), label
