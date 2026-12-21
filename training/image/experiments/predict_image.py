import torch
import timm

from PIL import Image, ImageOps
from timm.data import create_transform
from tkinter import Tk, filedialog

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

classes = checkpoint["class_to_idx"]

root = Tk()
root.withdraw()

image_path = filedialog.askopenfilename(
    title="Analiz edilecek gorseli sec",
    filetypes=[
        ("Image files", "*.jpg *.jpeg *.png *.webp")
    ]
)

root.destroy()

if not image_path:
    print("Gorsel secilmedi.")
    exit()

with Image.open(image_path) as image:

    image = ImageOps.exif_transpose(
        image
    ).convert("RGB")

    tensor = transform(image)
    tensor = tensor.unsqueeze(0).to(device)

with torch.inference_mode():

    output = model(tensor)
    probabilities = torch.softmax(output, dim=1)[0]

    ai_score = probabilities[classes["ai"]].item()
    real_score = probabilities[classes["real"]].item()

print("\n--- AI SENTINEL ANALIZ SONUCU ---")
print("Secilen dosya:", image_path)
print("Sinif eslestirmesi:", classes)
print(f"AI skoru: %{ai_score * 100:.2f}")
print(f"Real skoru: %{real_score * 100:.2f}")

if ai_score > real_score:
    print("TAHMIN: AI GENERATED")
else:
    print("TAHMIN: REAL")