"""
Görsel model mimarileri ve ön işleme — eğitim scriptleri de bu dosyayı kullanır.
Eğitim ve çıkarımda aynı ön işlemenin kullanılması burada garanti altına alınır.

Desteklenen mimariler (SRS 2.3): convnext_tiny (başlangıç), resnet50 (referans),
efficientnet_b0 (hafif alternatif). Grad-CAM için son evrişimli katman seçilir.
"""
from __future__ import annotations

IMG_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

ARCHS = ("convnext_tiny", "resnet50", "efficientnet_b0")


def build_model(arch: str, num_classes: int, pretrained: bool):
    import torch.nn as nn
    import torchvision.models as tvm

    if arch == "convnext_tiny":
        weights = tvm.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        m = tvm.convnext_tiny(weights=weights)
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, num_classes)
    elif arch == "resnet50":
        weights = tvm.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        m = tvm.resnet50(weights=weights)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif arch == "efficientnet_b0":
        weights = tvm.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        m = tvm.efficientnet_b0(weights=weights)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    else:
        raise ValueError(f"Bilinmeyen mimari: {arch}. Seçenekler: {ARCHS}")
    return m


def gradcam_layer(model, arch: str):
    """Grad-CAM hedef katmanı: son uzamsal özellik katmanı (EK B.2)."""
    if arch == "convnext_tiny":
        return model.features[-1], "features[-1] (stage 4, 768×7×7)"
    if arch == "resnet50":
        return model.layer4, "layer4 (2048×7×7)"
    if arch == "efficientnet_b0":
        return model.features[-1], "features[-1] (1280×7×7)"
    raise ValueError(arch)


LEGACY_PROFILE = "legacy_v1"
DIVERSE_PROFILE = "canonical_v1"


class CanonicalImage:
    """Class-independent input normalization; no crop, for Grad-CAM alignment.

    Decode as RGB, square resize to 256, JPEG roundtrip, then model resize.
    Training has additional class-independent compression and resampling.
    """
    def __init__(self, training=False):
        self.training = training

    def __call__(self, image):
        import io
        import random
        from PIL import Image
        image = image.convert("RGB").resize((256, 256), Image.Resampling.BICUBIC)
        quality = 90
        if self.training:
            if random.random() < 0.35:
                side = random.choice((160, 192, 224))
                image = image.resize((side, side), Image.Resampling.BILINEAR)
                image = image.resize((256, 256), Image.Resampling.BICUBIC)
            if random.random() < 0.5:
                quality = random.randint(65, 95)
        with io.BytesIO() as buffer:
            image.save(buffer, format="JPEG", quality=quality, subsampling=2)
            buffer.seek(0)
            with Image.open(buffer) as decoded:
                return decoded.convert("RGB")


def _transform(img_size, profile, training):
    from torchvision import transforms as T
    if profile not in (LEGACY_PROFILE, DIVERSE_PROFILE):
        raise ValueError(f"Unknown preprocessing profile: {profile}")
    ops = []
    if profile == DIVERSE_PROFILE:
        ops.append(CanonicalImage(training))
    ops.append(T.Resize((img_size, img_size)))
    if training:
        ops.append(T.RandomHorizontalFlip())
    ops.extend([T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    return T.Compose(ops)


def eval_transform(img_size: int = IMG_SIZE, profile: str = LEGACY_PROFILE):
    return _transform(img_size, profile, False)


def train_transform(img_size: int = IMG_SIZE, profile: str = LEGACY_PROFILE):
    return _transform(img_size, profile, True)
