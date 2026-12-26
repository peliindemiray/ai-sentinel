"""Sınıf adları ve sıraları.

Sıra önemlidir: eşit skor durumunda ilk sınıf seçilir.
  FR-26: eşitlikte sırasıyla Human, AI-Generated, Hybrid
  FR-29: eşitlikte Real
np.argmax eşitlikte ilk indeksi döndürdüğü için bu sıra kuralı otomatik sağlanır.
"""
from __future__ import annotations

import numpy as np

TEXT_CLASSES = ["Human", "AI-Generated", "Hybrid"]
IMAGE_CLASSES = ["Real", "AI-Generated"]


def select_class(probs: np.ndarray, classes: list[str]) -> tuple[int, str]:
    idx = int(np.argmax(probs))
    return idx, classes[idx]


def scores_dict(probs: np.ndarray, classes: list[str]) -> dict[str, float]:
    return {c: float(round(float(p), 6)) for c, p in zip(classes, probs)}


def text_binary(probs: np.ndarray, classes: list[str]) -> tuple[str, dict[str, float]]:
    """Metin sonucunu kullanıcıya gösterilen iki sınıfa indirger (danışman geri bildirimi, 22.12.2026).

    Model içte 3 sınıflı kalır (Human / AI-Generated / Hybrid). Gösterimde:
        İnsan       = P(Human)
        Yapay zekâ  = P(AI-Generated) + P(Hybrid)   -> metnin tamamında veya bir kısmında yapay zekâ katkısı
    Eşitlikte İnsan seçilir (FR-26 sırası).
    """
    p = {c: float(v) for c, v in zip(classes, probs)}
    p_h = p.get("Human", 0.0)
    p_ai = sum(v for c, v in p.items() if c != "Human")
    cls = "AI-Generated" if p_ai > p_h else "Human"
    return cls, {"Human": round(p_h, 6), "AI-Generated": round(p_ai, 6)}


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-6)
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)
