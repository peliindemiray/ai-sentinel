from pathlib import Path

import torch
import timm
import numpy as np
import matplotlib.pyplot as plt

from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from timm.data import create_transform

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score
)


def main():

    device = torch.device("cuda")

    checkpoint = torch.load(
        "models/best_convnext_pilot.pth",
        map_location="cpu"
    )

    model = timm.create_model(
        checkpoint["model_name"],
        pretrained=False,
        num_classes=2
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(device)
    model.eval()

    transform = create_transform(
        **checkpoint["data_config"],
        is_training=False
    )

    test_dataset = ImageFolder(
        "dataset_pilot_split/test",
        transform=transform
    )

    assert test_dataset.class_to_idx == checkpoint["class_to_idx"]

    test_loader = DataLoader(
        test_dataset,
        batch_size=16,
        shuffle=False,
        num_workers=2
    )

    ai_idx = checkpoint["class_to_idx"]["ai"]
    real_idx = checkpoint["class_to_idx"]["real"]

    y_true = []
    y_pred = []
    y_scores = []

    print("Test basliyor...")
    print("Test gorsel sayisi:", len(test_dataset))

    with torch.inference_mode():

        for images, labels in test_loader:

            images = images.to(device)

            outputs = model(images)
            probabilities = torch.softmax(outputs, dim=1)
            predictions = probabilities.argmax(dim=1)

            y_true.extend(labels.tolist())
            y_pred.extend(predictions.cpu().tolist())

            y_scores.extend(
                probabilities[:, ai_idx].cpu().tolist()
            )

    accuracy = accuracy_score(y_true, y_pred)

    print(f"\nTest Accuracy: {accuracy * 100:.2f}%")

    print("\nClassification Report:")

    print(classification_report(
        y_true,
        y_pred,
        labels=[real_idx, ai_idx],
        target_names=["Real", "AI"],
        digits=4
    ))

    auc = roc_auc_score(
        np.array(y_true) == ai_idx,
        y_scores
    )

    print(f"ROC-AUC: {auc:.4f}")

    print("\nKategori bazinda dogruluk:")

    for category in ["face", "coco", "landscape"]:

        indices = [
            i for i, (path, _) in
            enumerate(test_dataset.samples)
            if Path(path).parent.name == category
        ]

        score = accuracy_score(
            np.array(y_true)[indices],
            np.array(y_pred)[indices]
        )

        print(f"{category}: {score * 100:.2f}%")

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[real_idx, ai_idx]
    )

    print("\nConfusion Matrix:")
    print(cm)

    Path("results").mkdir(exist_ok=True)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Real", "AI"]
    )

    display.plot(cmap="Blues")

    plt.title("ConvNeXt-Tiny Pilot Test")
    plt.tight_layout()
    plt.savefig(
        "results/convnext_pilot_confusion.png",
        dpi=200
    )
    plt.show()


if __name__ == "__main__":
    main()