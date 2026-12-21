from datasets import load_dataset
from pathlib import Path
from collections import Counter
from PIL import Image
import hashlib
import io

DATASET = "OwensLab/CommunityForensics-Small"
OUTPUT = Path("balanced_dataset_raw")

TARGETS = {
    "face": 1000,
    "coco": 3500,
    "landscape": 500
}

print("Real kaynaklari kontrol ediliyor...", flush=True)

metadata = load_dataset(
    DATASET,
    split="train",
    streaming=True,
    columns=["label", "model_name"],
    filters=[("label", "==", 0)]
)

sources = Counter(
    str(sample["model_name"]) for sample in metadata
)

print("Bulunan kaynaklar:", sources, flush=True)

real_groups = {
    "face": [s for s in sources if "ffhq" in s.lower()],
    "coco": [s for s in sources if "coco" in s.lower()],
    "landscape": [
        s for s in sources if "landscape" in s.lower()
    ]
}

ai_groups = {
    "face": ["ffhq"],
    "coco": ["coco"],
    "landscape": ["landscape"]
}

for group, target in TARGETS.items():
    available = sum(
        sources[s] for s in real_groups[group]
    )
    if available < target:
        raise RuntimeError(
            f"{group}: Yeterli real gorsel bulunamadi."
        )

OUTPUT.mkdir(exist_ok=True)

seen = {
    p.stem for p in OUTPUT.rglob("*")
    if p.is_file()
}

for label, class_name in [(0, "real"), (1, "ai")]:

    for group, target in TARGETS.items():

        folder = OUTPUT / class_name / group
        folder.mkdir(parents=True, exist_ok=True)

        count = sum(
            p.is_file() for p in folder.iterdir()
        )

        if count >= target:
            continue

        field = "model_name" if label == 0 else "real_source"

        values = (
            real_groups[group]
            if label == 0
            else ai_groups[group]
        )

        print(
            f"\n{class_name}/{group}: {count}/{target}",
            flush=True
        )

        dataset = load_dataset(
            DATASET,
            split="train",
            streaming=True,
            columns=[
                "image_data", "label",
                "model_name", "real_source"
            ],
            filters=[
                ("label", "==", label),
                (field, "in", values)
            ],
            batch_size=16
        )

        dataset = dataset.shuffle(
            seed=42,
            buffer_size=64
        )

        for sample in dataset:

            data = sample["image_data"]

            try:
                with Image.open(io.BytesIO(data)) as img:
                    fmt = img.format
                    img.verify()
            except Exception:
                continue

            digest = hashlib.sha256(data).hexdigest()

            if digest in seen:
                continue

            extensions = {
                "JPEG": ".jpg",
                "PNG": ".png",
                "WEBP": ".webp"
            }

            if fmt not in extensions:
                continue

            path = folder / (digest + extensions[fmt])
            path.write_bytes(data)

            seen.add(digest)
            count += 1

            if count == 1 or count % 100 == 0:
                print(
                    f"{class_name}/{group}: "
                    f"{count}/{target}",
                    flush=True
                )

            if count >= target:
                break

        print(
            f"{class_name}/{group} SONUC: "
            f"{count}/{target}",
            flush=True
        )

        if count < target:
            raise RuntimeError(
                "Hedef sayiya ulasilamadi."
            )

print("\n10.000 gorsellik veri seti hazir!")