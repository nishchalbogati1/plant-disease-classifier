"""Download the tomato photos from PlantVillage (about 300 MB). Needs git.

    python -m leaf.download
"""

import subprocess

from .data import CLASSES, DATA_DIR

REPO = "https://github.com/spMohanty/PlantVillage-Dataset"


def main():
    if DATA_DIR.exists():
        print(f"{DATA_DIR} already exists. Delete it to download again.")
        return
    DATA_DIR.parent.mkdir(parents=True, exist_ok=True)
    folders = [f"raw/color/{folder}" for folder in CLASSES]

    def git(*args):
        subprocess.run(["git", *args], check=True)

    # Fetch only the folders that are needed, not all 180,000 files.
    git("clone", "--depth", "1", "--filter=blob:none", "--no-checkout", REPO, str(DATA_DIR))
    git("-C", str(DATA_DIR), "sparse-checkout", "set", "--cone", *folders)
    git("-C", str(DATA_DIR), "checkout")
    print("Done.")


if __name__ == "__main__":
    main()
