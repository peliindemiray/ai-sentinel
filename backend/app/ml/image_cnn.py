"""
CNN tabanlı görsel sınıflandırıcı (Real / AI-Generated) + Grad-CAM (FR-29, FR-30, FR-34).

Dosya: models/image/<mimari>/model.pt  (training/image/train_cnn.py üretir)
İçerik: {"arch", "classes", "img_size", "state_dict", "temperature", "version", "metrics", ...}
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .image_arch import build_model, eval_transform, gradcam_layer
from .imaging import overlay, resize_cam, to_data_url
from .labels import IMAGE_CLASSES, softmax

DISPLAY_NAMES = {"convnext_tiny": "ConvNeXt-Tiny", "resnet50": "ResNet-50", "efficientnet_b0": "EfficientNet-B0"}


class CnnImageModel:
    modality = "gorsel"

    def __init__(self, ckpt_path: Path, device: str):
        import torch

        self.torch = torch
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        self.arch: str = ckpt["arch"]
        self.classes: list[str] = list(ckpt.get("classes", IMAGE_CLASSES))
        self.img_size = int(ckpt.get("img_size", 224))
        self.temperature = float(ckpt.get("temperature", 1.0))
        self.version = str(ckpt.get("version", "pilot"))
        self.name = DISPLAY_NAMES.get(self.arch, self.arch)
        self.meta = {k: v for k, v in ckpt.items() if k != "state_dict"}
        self.device = device

        self.model = build_model(self.arch, len(self.classes), pretrained=False)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(device).eval()
        self.layer, self.layer_name = gradcam_layer(self.model, self.arch)
        self.preprocess = str(ckpt.get("preprocess", "legacy_v1"))
        self.transform = eval_transform(self.img_size, self.preprocess)

    def analyze(self, img: Image.Image) -> dict:
        """Tek ileri + geri geçişte tahmin ve Grad-CAM üretir.

        Grad-CAM (EK B.2): α_k = (1/Z) Σ_ij ∂y^c/∂A^k_ij ;  L^c = ReLU(Σ_k α_k A^k)
        y^c: tahmin edilen sınıfın logiti, A^k: hedef katmanın k. kanal aktivasyonu.
        """
        torch = self.torch
        store: dict = {}

        def fwd_hook(_module, _inp, out):
            store["act"] = out
            out.register_hook(lambda g: store.__setitem__("grad", g))

        handle = self.layer.register_forward_hook(fwd_hook)
        try:
            x = self.transform(img).unsqueeze(0).to(self.device)
            with torch.enable_grad():
                x.requires_grad_(True)
                logits = self.model(x)
                logits_np = logits[0].detach().float().cpu().numpy()
                probs = softmax(logits_np, self.temperature)
                target = int(np.argmax(probs))  # eşitlikte Real (indeks 0) seçilir
                self.model.zero_grad(set_to_none=True)
                logits[0, target].backward()
        finally:
            handle.remove()

        act = store["act"].detach()[0]       # [K, h, w]
        grad = store["grad"].detach()[0]     # [K, h, w]
        alpha = grad.mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((alpha * act).sum(dim=0)).float().cpu().numpy()

        uyari = None
        cam_full = resize_cam(cam, img.size)
        lo, hi = float(cam_full.min()), float(cam_full.max())
        if hi - lo < 1e-8:
            cam_full = np.zeros_like(cam_full)
            uyari = "Isı haritası sabit çıktı (model tüm bölgelere benzer ağırlık verdi); bölgesel açıklama yok."
        else:
            cam_full = (cam_full - lo) / (hi - lo)

        return {
            "probs": probs,
            "logits": logits_np,
            "target": target,
            "aciklama": {
                "yontem": "Grad-CAM",
                "katman": self.layer_name,
                "isi_haritasi": to_data_url(overlay(img, cam_full)),
                "uyari": uyari,
            },
        }

    def summary(self) -> str:
        return f"Grad-CAM, hedef katman {self.layer_name}, tahmin edilen sınıf için"
