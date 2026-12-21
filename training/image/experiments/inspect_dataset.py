
from datasets import load_dataset

print("Veri setine baglaniliyor...")

dataset = load_dataset(
    "TheKernel01/AIGC-Detection-Benchmark",
    split="test",
    streaming=True
)

print("\nSutunlar:")
print(dataset.column_names)

print("\nVeri ozellikleri:")
print(dataset.features)

print("\nIlk ornegin bilgileri:")
sample = next(iter(dataset))

for key, value in sample.items():
    if key == "image":
        print("image:", type(value))
    else:
        print(key, ":", str(value)[:150])

print("\nVeri seti incelemesi tamamlandi!")
