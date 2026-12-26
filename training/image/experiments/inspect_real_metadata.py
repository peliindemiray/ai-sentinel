from datasets import load_dataset

dataset = load_dataset(
    "OwensLab/CommunityForensics-Small",
    split="train",
    streaming=True,
    columns=[
        "image_name",
        "label",
        "model_name",
        "real_source",
        "subset",
        "architecture"
    ],
    filters=[("label", "==", 0)]
)

for i, sample in enumerate(dataset.take(10), start=1):
    print(f"\nGorsel {i}")
    for key, value in sample.items():
        print(key, ":", value)