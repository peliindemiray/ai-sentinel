"""Görsel yardımcıları: ısı haritası bindirme ve tarayıcıya gönderim için kodlama."""
from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image

try:  # OpenCV renk haritası için (yoksa basit bir JET yaklaşımı kullanılır)
    import cv2  # type: ignore
except Exception:  # pragma: no cover
    cv2 = None


def downscale(img: Image.Image, max_side: int) -> Image.Image:
    w, h = img.size
    scale = max_side / max(w, h)
    if scale >= 1:
        return img
    return img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.BICUBIC)


def to_data_url(img: Image.Image, fmt: str = "JPEG", quality: int = 88, max_side: int | None = 768) -> str:
    if max_side:
        img = downscale(img, max_side)
    buf = io.BytesIO()
    if fmt.upper() == "JPEG":
        img.convert("RGB").save(buf, format="JPEG", quality=quality)
        mime = "image/jpeg"
    else:
        img.save(buf, format="PNG")
        mime = "image/png"
    return f"data:{mime};base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def data_url_to_image(data_url: str) -> Image.Image:
    _, b64 = data_url.split(",", 1)
    return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")


def _jet(x: np.ndarray) -> np.ndarray:
    """cv2 yoksa kullanılan JET renk haritası (x: 0..1)."""
    r = np.clip(1.5 - np.abs(4 * x - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * x - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * x - 1), 0, 1)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def colorize(cam: np.ndarray) -> np.ndarray:
    """cam: HxW, 0..1 -> HxWx3 RGB uint8"""
    cam_u8 = np.uint8(np.clip(cam, 0, 1) * 255)
    if cv2 is not None:
        bgr = cv2.applyColorMap(cam_u8, cv2.COLORMAP_JET)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return _jet(cam_u8 / 255.0)


def resize_cam(cam: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Düşük çözünürlüklü haritayı (ör. 7x7) görsel boyutuna (w, h) büyütür."""
    w, h = size
    if cv2 is not None:
        return cv2.resize(cam.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    return np.asarray(Image.fromarray(cam.astype(np.float32)).resize((w, h), Image.BILINEAR))


def overlay(img: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Isı haritasını özgün görselin üzerine bindirir (FR-34: girdiyle hizalı harita)."""
    base = np.asarray(img.convert("RGB"), dtype=np.float32)
    heat = colorize(cam).astype(np.float32)
    out = (1 - alpha) * base + alpha * heat
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
