
from datasets import load_dataset
from collections import Counter

print("Veri seti analiz ediliyor...")

dataset = load_dataset(
    "TheKernel01/AIGC-Detection-Benchmark",
    split="test",
    streaming=True
)

label_counts = Counter()
generator_counts = Counter()

# Ilk 1000 gorseli inceleyelim
for sample in dataset.take(1000):
    label_counts[sample["label"]] += 1
    generator_counts[sample["generator"]] += 1

print("\n--- SINIF DAGILIMI ---")
print("REAL:", label_counts[0])
print("FAKE:", label_counts[1])

print("\n--- GORSEL KAYNAKLARI ---")

generator_names = dataset.features["generator"].names

for generator_id, count in sorted(generator_counts.items()):
    print(generator_names[generator_id], ":", count)

print("\nAnaliz tamamlandi!")
