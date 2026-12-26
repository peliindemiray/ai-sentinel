"""
Sıcaklık ölçeklemesi (temperature scaling) — Guo vd. 2017 [11], NFR-16.

Validation kümesindeki logitler üzerinde negatif log-olabilirliği (NLL)
en küçükleyen tek bir T > 0 aranır; olasılıklar softmax(z / T) ile hesaplanır.
T sınıf sıralamasını değiştirmez (accuracy/F1 aynı kalır), yalnız güven
skorlarını kalibre eder (ECE düşer). Test kümesi bu ayarda KULLANILMAZ.
"""
from __future__ import annotations

import numpy as np


def softmax(z: np.ndarray, t: float = 1.0) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64) / t
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def nll(logits: np.ndarray, y: np.ndarray, t: float) -> float:
    p = softmax(logits, t)
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean())


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Logaritmik ızgara + ince arama (türev gerektirmez, sağlam ve açıklaması kolay)."""
    y = np.asarray(y, dtype=int)
    grid = np.exp(np.linspace(np.log(0.05), np.log(20.0), 200))
    losses = [nll(logits, y, t) for t in grid]
    best = float(grid[int(np.argmin(losses))])
    fine = np.linspace(best * 0.8, best * 1.25, 100)
    losses = [nll(logits, y, t) for t in fine]
    return float(fine[int(np.argmin(losses))])
