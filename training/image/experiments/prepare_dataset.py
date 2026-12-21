from datasets import load_dataset
from pathlib import Path
from PIL import Image
from collections import Counter
import hashlib
import io

DATASET_NAME = "OwensLab/CommunityForensics-Small"

TARGET_PER_CLASS = 100

OUTPUT_DIR = Path("dataset_raw")

counts = Counter()
seen_hashes = set()

for label, class_name in [(0, "real"), (1, "ai")]:

    folder = OUTPUT_DIR / class_name
    folder.mkdir(parents=True, exist_ok=True)

    print(f"\n{class_name.upper()} gorselleri aliniyor...",
          flush=True)

    dataset = load_dataset(
        DATASET_NAME,
        split="train",
        streaming=True,
        columns=["image_data", "label"],
        filters=[("label", "==", label)],
        batch_size=16
    )

    for sample in dataset:

        if int(sample["label"]) != label:
            continue

        image_bytes = sample["image_data"]

        try:
            with Image.open(io.BytesIO(image_bytes)) as image:
                image_format = image.format
                image.verify()
        except Exception:
            continue

        image_hash = hashlib.sha256(image_bytes).hexdigest()

        if image_hash in seen_hashes:
            continue

        extension = {
            "JPEG": ".jpg",
            "PNG": ".png",
            "WEBP": ".webp",
            "BMP": ".bmp"
        }.get(image_format)

        if extension is None:
            continue

        file_path = folder / f"{image_hash}{extension}"
        file_path.write_bytes(image_bytes)

        seen_hashes.add(image_hash)
        counts[label] += 1

        print(
            f"{class_name}: {counts[label]}/{TARGET_PER_CLASS}",
            flush=True
        )

        if counts[label] >= TARGET_PER_CLASS:
            break

print("\n--- SONUC ---")
print("REAL:", counts[0])
print("AI:", counts[1])
print("TOPLAM:", sum(counts.values()))

if counts[0] == counts[1] == TARGET_PER_CLASS:
    print("Dengeli veri seti hazir!")
else:
    print("Hedef sayiya ulasilamadi.")