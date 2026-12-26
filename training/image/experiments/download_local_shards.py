from huggingface_hub import HfApi, HfFileSystem, hf_hub_download
from pathlib import Path
from collections import Counter
from tempfile import TemporaryDirectory
from PIL import Image
import pyarrow.parquet as pq
import hashlib
import random
import json
import io

REPO = "OwensLab/CommunityForensics-Small"
OUTPUT = Path("balanced_dataset_raw")

TARGETS = {
    "face": 1000,
    "coco": 3500,
    "landscape": 500
}

EXTENSIONS = {
    "JPEG": ".jpg",
    "PNG": ".png",
    "WEBP": ".webp"
}

CLASSES = {0: "real", 1: "ai"}

counts = Counter()
seen = set()

for name in CLASSES.values():
    for group in TARGETS:
        folder = OUTPUT / name / group
        folder.mkdir(parents=True, exist_ok=True)

        for path in folder.iterdir():
            if path.suffix.lower() in EXTENSIONS.values():
                seen.add(path.stem)
                counts[(name, group)] += 1


def get_group(sample):

    label = int(sample["label"])

    field = (
        "model_name" if label == 0
        else "real_source"
    )

    source = str(sample[field]).lower()

    if source == "ffhq":
        return "face"

    if source == "coco":
        return "coco"

    if source in ("landscape", "landscapeshq"):
        return "landscape"

    return None


def completed():
    return all(
        counts[(name, group)] >= target
        for name in CLASSES.values()
        for group, target in TARGETS.items()
    )


api = HfApi()
fs = HfFileSystem()

files = [
    f for f in api.list_repo_files(
        REPO, repo_type="dataset"
    )
    if f.endswith(".parquet")
]

random.Random(42).shuffle(files)

print(f"Toplam {len(files)} dosya bulundu.", flush=True)

for number, filename in enumerate(files, start=1):

    if completed():
        break

    print(
        f"\n[{number}/{len(files)}] Kontrol: {filename}",
        flush=True
    )

    remote_path = f"datasets/{REPO}/{filename}"

    with fs.open(remote_path, "rb") as remote_file:
        metadata = pq.ParquetFile(remote_file).read(
            columns=[
                "label", "model_name", "real_source"
            ]
        ).to_pylist()

    needed = False

    for sample in metadata:

        group = get_group(sample)

        if group is None:
            continue

        name = CLASSES[int(sample["label"])]

        if counts[(name, group)] < TARGETS[group]:
            needed = True
            break

    if not needed:
        print("Bu dosya atlandi.", flush=True)
        continue

    print("Parquet dosyasi indiriliyor...", flush=True)

    with TemporaryDirectory(prefix="ai_sentinel_") as temp:

        local_file = hf_hub_download(
            repo_id=REPO,
            repo_type="dataset",
            filename=filename,
            local_dir=temp
        )

        parquet = pq.ParquetFile(local_file)

        print("Gorseller kaydediliyor...", flush=True)

        for batch in parquet.iter_batches(
            batch_size=32,
            columns=[
                "image_data", "label",
                "model_name", "real_source"
            ]
        ):

            for sample in batch.to_pylist():

                group = get_group(sample)

                if group is None:
                    continue

                name = CLASSES[int(sample["label"])]
                key = (name, group)

                if counts[key] >= TARGETS[group]:
                    continue

                data = sample["image_data"]
                digest = hashlib.sha256(data).hexdigest()

                if digest in seen:
                    continue

                try:
                    with Image.open(io.BytesIO(data)) as img:
                        fmt = img.format
                        img.verify()
                except Exception:
                    continue

                if fmt not in EXTENSIONS:
                    continue

                path = (
                    OUTPUT / name / group /
                    (digest + EXTENSIONS[fmt])
                )

                path.write_bytes(data)

                seen.add(digest)
                counts[key] += 1

                with open(
                    OUTPUT / "metadata.jsonl",
                    "a", encoding="utf-8"
                ) as file:
                    file.write(json.dumps({
                        "path": str(path),
                        "label": sample["label"],
                        "model_name": sample["model_name"],
                        "real_source": sample["real_source"],
                        "parquet_file": filename
                    }) + "\n")

                if counts[key] % 100 == 0:
                    print(
                        f"{name}/{group}: "
                        f"{counts[key]}/{TARGETS[group]}",
                        flush=True
                    )

            if completed():
                break

        parquet.close()

    print("Gecici Parquet dosyasi temizlendi.")

print("\n--- SONUC ---")

for name in CLASSES.values():
    for group, target in TARGETS.items():
        print(
            f"{name}/{group}: "
            f"{counts[(name, group)]}/{target}"
        )

if completed():
    print("Dengeli veri seti hazir!")
else:
    print("Bazi hedeflere ulasilamadi.")