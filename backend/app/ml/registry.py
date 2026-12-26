"""
Model kayıt defteri: uygulama açılırken modelleri bir kez belleğe yükler
(A.6.1 "Modeller belleğe yüklenmiş") ve durumlarını /api/health'e bildirir.

Model dosyası yoksa uygulama yine açılır; ilgili analiz uç noktası 503 ve
açıklayıcı mesaj döndürür. Böylece arayüz ve üyelik işlevleri model
eğitimi bitmeden de geliştirilebilir.
"""
from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

from ..config import Settings
from ..errors import ModelHazirDegil
from .lang import LanguageChecker
from .tokenization import ApproxTokenCounter, load_token_counter

log = logging.getLogger("ai_sentinel.models")


def _pick_device(pref: str) -> str:
    if pref in ("cpu", "cuda"):
        return pref
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


class ModelRegistry:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.text = None
        self.image = None
        self.text_error: str | None = "Henüz yüklenmedi"
        self.image_error: str | None = "Henüz yüklenmedi"
        self.token_counter = ApproxTokenCounter()
        self.lang = LanguageChecker(None)
        self.device = "cpu"
        self.lock = threading.Lock()  # GPU'da eşzamanlı çıkarımı sıraya koyar
        self.load_seconds: dict[str, float] = {}

    # ------------------------------------------------------------------ yükleme
    def _text_candidates(self) -> list[Path]:
        root = self.settings.models_dir / "text"
        if self.settings.text_model != "auto":
            return [root / self.settings.text_model]
        preferred = [root / "berturk"]
        others = sorted(p for p in root.glob("*") if p.is_dir() and p.name not in ("berturk", "tfidf"))
        return preferred + others + [root / "tfidf"]

    def _image_candidates(self) -> list[Path]:
        root = self.settings.models_dir / "image"
        if self.settings.image_model != "auto":
            return [root / self.settings.image_model]
        preferred = [root / "convnext_tiny"]
        return preferred + sorted(p for p in root.glob("*") if p.is_dir() and p.name != "convnext_tiny")

    def load_text(self) -> None:
        t0 = time.perf_counter()
        self.text, self.text_error = None, None
        for d in self._text_candidates():
            try:
                if (d / "config.json").exists():
                    from .text_berturk import TransformerTextModel

                    self.text = TransformerTextModel(d, self.device, self.settings.ig_steps, self.settings.ig_batch)
                    break
                if (d / "model.joblib").exists():
                    from .text_tfidf import TfidfTextModel

                    self.text = TfidfTextModel(d / "model.joblib")
                    break
            except Exception as exc:  # yükleme hatası: bir sonraki adaya geç
                log.exception("Metin modeli yüklenemedi: %s", d)
                self.text_error = f"{d.name} yüklenemedi: {exc}"
        if self.text is not None:
            self.text_error = None
        elif self.text_error is None:
            self.text_error = (
                "Eğitilmiş metin modeli bulunamadı (backend/models/text/berturk veya tfidf). "
                "README > 'Metin modelini eğitme' adımlarını izleyin."
            )
        # 512 token sınırı için tokenizer: BERTurk yüklüyse onunki, değilse temel BERTurk tokenizer'ı
        tok = getattr(self.text, "tokenizer", None)
        self.token_counter = load_token_counter(tok, self.settings.base_tokenizer)
        self.load_seconds["metin"] = round(time.perf_counter() - t0, 2)

    def load_image(self) -> None:
        t0 = time.perf_counter()
        self.image, self.image_error = None, None
        for d in self._image_candidates():
            ckpt = d / "model.pt"
            if not ckpt.exists():
                continue
            try:
                from .image_cnn import CnnImageModel

                self.image = CnnImageModel(ckpt, self.device)
                break
            except Exception as exc:
                log.exception("Görsel modeli yüklenemedi: %s", d)
                self.image_error = f"{d.name} yüklenemedi: {exc}"
        if self.image is not None:
            self.image_error = None
        elif self.image_error is None:
            self.image_error = (
                "Eğitilmiş görsel modeli bulunamadı (backend/models/image/convnext_tiny/model.pt). "
                "README > 'Görsel modelini eğitme' adımlarını izleyin."
            )
        self.load_seconds["gorsel"] = round(time.perf_counter() - t0, 2)

    def load_all(self) -> None:
        self.device = _pick_device(self.settings.device)
        self.lang = LanguageChecker(self.settings.models_dir)
        self.load_text()
        self.load_image()

    # ------------------------------------------------------------------ erişim
    def require_text(self):
        if self.text is None:
            raise ModelHazirDegil(f"Metin analizi şu an kullanılamıyor. {self.text_error}")
        return self.text

    def require_image(self):
        if self.image is None:
            raise ModelHazirDegil(f"Görsel analizi şu an kullanılamıyor. {self.image_error}")
        return self.image

    @staticmethod
    def _model_info(m, error):
        if m is None:
            return {"yuklu": False, "hata": error}
        meta = getattr(m, "meta", {}) or {}
        return {
            "yuklu": True,
            "ad": m.name,
            "surum": m.version,
            "tur": getattr(m, "kind", getattr(m, "arch", "")),
            "siniflar": m.classes,
            "sicaklik": round(float(getattr(m, "temperature", 1.0)), 4),
            "egitim_tarihi": meta.get("trained_at"),
            "veri": meta.get("data_summary"),
            "test_metrikleri": meta.get("metrics"),
        }

    def status(self) -> dict:
        return {
            "cihaz": self.device,
            "metin_modeli": self._model_info(self.text, self.text_error),
            "gorsel_modeli": self._model_info(self.image, self.image_error),
            "tokenizer": {"tur": self.token_counter.kind, "ad": getattr(self.token_counter, "name", "")},
            "dil_denetimi": self.lang.backend,
            "yukleme_suresi_sn": self.load_seconds,
        }
