
from datasets import load_dataset
import matplotlib.pyplot as plt

print("Veri setinden gorseller aliniyor...")

dataset = load_dataset(
    "TheKernel01/AIGC-Detection-Benchmark",
    split="test",
    streaming=True
)

real_image = None
fake_image = None

for sample in dataset:
    if sample["label"] == 0 and real_image is None:
        real_image = sample["image"].convert("RGB")

    if sample["label"] == 1 and fake_image is None:
        fake_image = sample["image"].convert("RGB")

    if real_image is not None and fake_image is not None:
        break

if real_image is None or fake_image is None:
    raise RuntimeError("Her iki siniftan da gorsel bulunamadi.")

fig, axes = plt.subplots(1, 2, figsize=(10, 5))

axes[0].imshow(real_image)
axes[0].set_title("REAL - Gercek Gorsel")
axes[0].axis("off")

axes[1].imshow(fake_image)
axes[1].set_title("FAKE - AI Gorsel")
axes[1].axis("off")

plt.tight_layout()
plt.savefig("preview.png", dpi=150)
plt.show()

print("Gorseller preview.png dosyasina kaydedildi!")
