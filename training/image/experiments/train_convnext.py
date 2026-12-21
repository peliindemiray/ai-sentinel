from pathlib import Path
import random
import csv

import numpy as np
import torch
import torch.nn as nn
import timm

from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from timm.data import (
    resolve_model_data_config,
    create_transform
)
from tqdm import tqdm


DATASET = Path("dataset_pilot_split")

MODEL_NAME = "convnext_tiny"
BATCH_SIZE = 16
EPOCHS = 3
LEARNING_RATE = 0.0001
SEED = 42


def main():

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA kullanilamiyor!")

    device = torch.device("cuda")

    print("GPU:", torch.cuda.get_device_name(0))
    print("Model yukleniyor...")

    model = timm.create_model(
        MODEL_NAME,
        pretrained=True,
        num_classes=2
    ).to(device)

    config = resolve_model_data_config(model)

    train_transform = create_transform(
        **config,
        is_training=True,
        color_jitter=0.0
    )

    val_transform = create_transform(
        **config,
        is_training=False
    )

    train_dataset = ImageFolder(
        DATASET / "train",
        transform=train_transform
    )

    val_dataset = ImageFolder(
        DATASET / "validation",
        transform=val_transform
    )

    assert train_dataset.class_to_idx == val_dataset.class_to_idx

    print("Siniflar:", train_dataset.class_to_idx)
    print("Train:", len(train_dataset))
    print("Validation:", len(val_dataset))

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    scaler = torch.amp.GradScaler("cuda")

    output = Path("models")
    output.mkdir(exist_ok=True)

    best_val_loss = float("inf")

    with open(
        output / "pilot_training_history.csv",
        "w", newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "epoch",
            "train_loss",
            "train_accuracy",
            "val_loss",
            "val_accuracy"
        ])

        for epoch in range(EPOCHS):

            model.train()

            train_loss = 0
            train_correct = 0

            progress = tqdm(
                train_loader,
                desc=f"Epoch {epoch + 1}/{EPOCHS}"
            )

            for images, labels in progress:

                images = images.to(device)
                labels = labels.to(device)

                optimizer.zero_grad(set_to_none=True)

                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16
                ):
                    outputs = model(images)
                    loss = criterion(outputs, labels)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                train_loss += loss.item() * images.size(0)

                train_correct += (
                    outputs.argmax(1) == labels
                ).sum().item()

                progress.set_postfix(
                    loss=f"{loss.item():.4f}"
                )

            train_loss /= len(train_dataset)

            train_acc = (
                train_correct / len(train_dataset)
            ) * 100

            # VALIDATION
            model.eval()

            val_loss = 0
            val_correct = 0

            with torch.no_grad():

                for images, labels in val_loader:

                    images = images.to(device)
                    labels = labels.to(device)

                    with torch.autocast(
                        device_type="cuda",
                        dtype=torch.float16
                    ):
                        outputs = model(images)
                        loss = criterion(outputs, labels)

                    val_loss += (
                        loss.item() * images.size(0)
                    )

                    val_correct += (
                        outputs.argmax(1) == labels
                    ).sum().item()

            val_loss /= len(val_dataset)

            val_acc = (
                val_correct / len(val_dataset)
            ) * 100

            print(f"\nEpoch: {epoch + 1}")
            print(f"Train Loss: {train_loss:.4f}")
            print(f"Train Accuracy: {train_acc:.2f}%")
            print(f"Validation Loss: {val_loss:.4f}")
            print(f"Validation Accuracy: {val_acc:.2f}%")

            writer.writerow([
                epoch + 1,
                train_loss,
                train_acc,
                val_loss,
                val_acc
            ])

            file.flush()

            if val_loss < best_val_loss:

                best_val_loss = val_loss

                torch.save({
                    "model_name": MODEL_NAME,
                    "model_state_dict": model.state_dict(),
                    "class_to_idx": train_dataset.class_to_idx,
                    "data_config": config,
                    "epoch": epoch + 1,
                    "validation_accuracy": val_acc
                }, output / "best_convnext_pilot.pth")

                print("En iyi model kaydedildi!")

    print("\nEgitim tamamlandi!")


if __name__ == "__main__":
    main()