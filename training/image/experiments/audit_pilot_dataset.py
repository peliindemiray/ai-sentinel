import json
import csv
from pathlib import Path
from collections import Counter
from PIL import Image

metadata = {}

with open(
    "balanced_dataset_raw/metadata.jsonl",
    encoding="utf-8"
) as file:

    for line in file:
        item = json.loads(line)
        name = Path(item["path"]).stem
        metadata[name] = item

formats = {
    "real": Counter(),
    "ai": Counter()
}

resolutions = {
    "real": Counter(),
    "ai": Counter()
}

generators = Counter()
missing_metadata = 0

with open(
    "dataset_pilot_split/split_manifest.csv",
    encoding="utf-8"
) as file:

    for item in csv.DictReader(file):

        if item["split"] != "train":
            continue

        path = Path(item["path"])
        label = item["label"]

        with Image.open(path) as image:
            formats[label][image.format] += 1
            resolutions[label][image.size] += 1

        if label == "ai":

            info = metadata.get(path.stem)

            if info:
                generators[str(info["model_name"])] += 1
            else:
                missing_metadata += 1

print("\n--- AI URETICI MODELLERI ---")

for name, count in generators.most_common(20):
    print(name, ":", count)

print("Farkli model sayisi:", len(generators))
print("Eksik metadata:", missing_metadata)

print("\n--- DOSYA FORMATLARI ---")

for label in ["real", "ai"]:
    print(label, ":", formats[label])

print("\n--- EN YAYGIN COZUNURLUKLER ---")

for label in ["real", "ai"]:
    print(label, ":", resolutions[label].most_common(10))