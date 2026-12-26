from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import random

ROOT = Path("balanced_dataset_raw")

groups = [
    ("real", "face"),
    ("ai", "face"),
    ("real", "coco"),
    ("ai", "coco"),
    ("real", "landscape"),
    ("ai", "landscape")
]

random.seed(42)

fig, axes = plt.subplots(6, 6, figsize=(16, 16))

for row, (label, group) in enumerate(groups):

    files = sorted(
        p for p in (ROOT / label / group).iterdir()
        if p.suffix.lower() in [".jpg", ".png", ".webp"]
    )

    print(f"{label}/{group}: {len(files)} gorsel")

    selected = random.sample(files, 6)

    for col, path in enumerate(selected):

        with Image.open(path) as img:
            axes[row, col].imshow(img.convert("RGB"))

        axes[row, col].set_title(f"{label} / {group}")
        axes[row, col].axis("off")

plt.tight_layout()
plt.savefig("balanced_preview.png", dpi=150)
plt.show()