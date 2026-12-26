from datasets import load_dataset
from collections import Counter

print("Veri setine baglaniliyor...")

dataset = load_dataset(
    "OwensLab/CommunityForensics-Small",
    split="train",
    streaming=True,
    columns=["label", "format", "resolution"]
)

print("Baglanti basarili!")

label_counts = Counter()

for i, sample in enumerate(dataset.take(20)):
    print(i + 1, sample)
    label_counts[int(sample["label"])] += 1

print("\nREAL:", label_counts[0])
print("AI:", label_counts[1])
print("TOPLAM:", sum(label_counts.values()))