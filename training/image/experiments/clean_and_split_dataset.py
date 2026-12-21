from pathlib import Path
from PIL import Image, ImageOps
from collections import defaultdict
from scipy.fft import dctn
import numpy as np
import hashlib
import random
import os
import shutil
import csv

ROOT = Path("balanced_dataset_raw")
OUTPUT = Path("dataset_pilot_split")

random.seed(42)

if OUTPUT.exists():
    raise RuntimeError("Cikti klasoru zaten mevcut.")

records = []
parents = []
exact_hashes = {}
buckets = defaultdict(list)
hashes = []

THRESHOLD = 4


def find(x):
    while parents[x] != x:
        parents[x] = parents[parents[x]]
        x = parents[x]
    return x


def union(a, b):
    parents[find(a)] = find(b)


def phash(image):
    gray = image.convert("L").resize(
        (32, 32), Image.Resampling.LANCZOS
    )

    values = dctn(
        np.asarray(gray, dtype=float),
        norm="ortho"
    )[:8, :8].flatten()[1:]

    bits = values > np.median(values)

    result = 0

    for bit in bits:
        result = (result << 1) | int(bit)

    return result


print("Gorseller kontrol ediliyor...")

for label in ["real", "ai"]:

    for category in ["face", "coco", "landscape"]:

        folder = ROOT / label / category

        for path in sorted(folder.iterdir()):

            if path.suffix.lower() not in [
                ".png", ".jpg", ".webp"
            ]:
                continue

            try:
                with Image.open(path) as image:

                    image = ImageOps.exif_transpose(
                        image
                    ).convert("RGB")

                    pixel_hash = hashlib.sha256(
                        str(image.size).encode()
                        + image.tobytes()
                    ).hexdigest()

                    h = phash(image)

            except Exception:
                print("Bozuk gorsel:", path)
                continue

            index = len(records)

            records.append((label, category, path))
            parents.append(index)
            hashes.append(h)

            if pixel_hash in exact_hashes:
                union(index, exact_hashes[pixel_hash])
            else:
                exact_hashes[pixel_hash] = index

            candidates = set()

            for shift in range(0, 64, 13):

                key = (shift, (h >> shift) & 8191)
                candidates.update(buckets[key])

            for other in candidates:

                distance = (h ^ hashes[other]).bit_count()

                if distance <= THRESHOLD:
                    union(index, other)

            for shift in range(0, 64, 13):

                key = (shift, (h >> shift) & 8191)
                buckets[key].append(index)

            if len(records) % 1000 == 0:
                print(len(records), "gorsel kontrol edildi")


# Benzer gorselleri gruplandir
components = defaultdict(list)

for index in range(len(records)):
    components[find(index)].append(index)

clean = defaultdict(list)

for component in components.values():

    labels = {
        records[i][0] for i in component
    }

    # Iki sinifta da bulunan benzer gorsel
    # gruplarini pilot egitimden cikart
    if len(labels) > 1:
        continue

    i = random.choice(component)
    label, category, path = records[i]

    clean[(label, category)].append(path)


# Dengeli veri setini olustur
print("\n--- TEMIZLEME SONUCU ---")

for category in ["face", "coco", "landscape"]:

    print(
        category,
        "REAL:", len(clean[("real", category)]),
        "AI:", len(clean[("ai", category)])
    )

    target = min(
        len(clean[("real", category)]),
        len(clean[("ai", category)])
    )

    target = (target // 10) * 10

    if target == 0:
        raise RuntimeError(
            f"{category} icin yeterli gorsel yok."
        )

    for label in ["real", "ai"]:

        files = clean[(label, category)]
        random.shuffle(files)

        files = files[:target]

        train_end = int(target * 0.8)
        val_end = int(target * 0.9)

        clean[(label, category)] = files


OUTPUT.mkdir()

with open(
    OUTPUT / "split_manifest.csv",
    "w", newline="", encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "path", "original_path",
        "split", "label", "category"
    ])

    for (label, category), files in clean.items():

        n = len(files)

        splits = {
            "train": files[:n * 8 // 10],
            "validation": files[n * 8 // 10:n * 9 // 10],
            "test": files[n * 9 // 10:]
        }

        for split, images in splits.items():

            folder = OUTPUT / split / label / category
            folder.mkdir(parents=True, exist_ok=True)

            for source in images:

                destination = folder / source.name

                try:
                    os.link(source, destination)
                except OSError:
                    shutil.copy2(source, destination)

                writer.writerow([
                    str(destination),
                    str(source),
                    split,
                    label,
                    category
                ])

            print(
                split, label, category,
                ":", len(images)
            )

print("\nVeri seti ayrimi tamamlandi!")