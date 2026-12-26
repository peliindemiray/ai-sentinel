from datasets import load_dataset
from collections import Counter

print("Veri kaynaklari analiz ediliyor...", flush=True)

dataset = load_dataset(
    "OwensLab/CommunityForensics-Small",
    split="train",
    streaming=True,
    columns=[
        "label",
        "real_source",
        "model_name",
        "architecture"
    ]
)

real_sources = Counter()
ai_sources = Counter()
ai_models = Counter()
ai_architectures = Counter()

for i, sample in enumerate(dataset, start=1):

    label = int(sample["label"])
    source = str(sample["real_source"])

    if label == 0:
        real_sources[source] += 1

    elif label == 1:
        ai_sources[source] += 1
        ai_models[str(sample["model_name"])] += 1
        ai_architectures[str(sample["architecture"])] += 1

    if i == 1 or i % 5000 == 0:
        print(f"{i} kayit incelendi...", flush=True)

print("\n--- REAL GORSEL KAYNAKLARI ---")
for source, count in real_sources.most_common():
    print(source, ":", count)

print("\n--- AI GORSEL KAYNAKLARI ---")
for source, count in ai_sources.most_common():
    print(source, ":", count)

print("\n--- AI MIMARILERI ---")
for architecture, count in ai_architectures.most_common():
    print(architecture, ":", count)

print("\n--- EN COK GORSEL URETEN 15 MODEL ---")
for model, count in ai_models.most_common(15):
    print(model, ":", count)

print("\nTOPLAM REAL:", sum(real_sources.values()))
print("TOPLAM AI:", sum(ai_sources.values()))
print("FARKLI AI MODEL SAYISI:", len(ai_models))

print("\nAnaliz tamamlandi.")