"""
Türkçe dil denetimi (FR-01, EK A.6.1).

SRS önerisi fastText lid.176'dır: 'tr' en yüksek skor ve >= 0,80 olmalı.
Sıra: 1) fastText (models/lid.176.ftz varsa ve fasttext paketi kuruluysa)
      2) langdetect (saf Python, Windows'ta sorunsuz kurulur)
      3) basit sezgisel yöntem (son çare; /api/health'te görünür)
"""
from __future__ import annotations

import re
from pathlib import Path

TR_CHARS = set("çğıöşüÇĞİÖŞÜ")
TR_STOPWORDS = {
    "ve", "bir", "bu", "da", "de", "için", "ile", "olarak", "çok", "daha", "gibi", "ne", "ama", "ki",
    "en", "o", "şu", "her", "kadar", "sonra", "olan", "veya", "ancak", "değil", "mı", "mi", "ise",
    "bunu", "bunun", "olduğu", "üzerinde", "arasında", "göre", "tarafından", "yapılan", "büyük",
}
WORD_RE = re.compile(r"\w+", re.UNICODE)


class LanguageChecker:
    def __init__(self, models_dir: Path | None = None):
        self.backend = "heuristic"
        self._ft = None
        ft_path = (models_dir / "lid.176.ftz") if models_dir else None
        if ft_path and ft_path.exists():
            try:
                import fasttext  # type: ignore

                self._ft = fasttext.load_model(str(ft_path))
                self.backend = "fasttext-lid.176"
                return
            except Exception:
                self._ft = None
        try:
            from langdetect import DetectorFactory, detect_langs  # type: ignore

            DetectorFactory.seed = 0  # deterministik sonuç
            self._detect_langs = detect_langs
            self.backend = "langdetect"
        except Exception:
            self.backend = "heuristic"

    def detect(self, text: str) -> tuple[str, float]:
        """(en olası dil, Türkçe olasılığı) döndürür."""
        text = " ".join(text.split())
        if not text:
            return "", 0.0
        if self.backend.startswith("fasttext"):
            labels, probs = self._ft.predict(text, k=3)
            langs = [l.replace("__label__", "") for l in labels]
            tr = next((float(p) for l, p in zip(langs, probs) if l == "tr"), 0.0)
            return langs[0], tr
        if self.backend == "langdetect":
            try:
                res = self._detect_langs(text)
            except Exception:
                return "", 0.0
            tr = next((r.prob for r in res if r.lang == "tr"), 0.0)
            return res[0].lang, float(tr)
        return self._heuristic(text)

    @staticmethod
    def _heuristic(text: str) -> tuple[str, float]:
        words = [w.lower() for w in WORD_RE.findall(text)]
        if not words:
            return "", 0.0
        stop_ratio = sum(w in TR_STOPWORDS for w in words) / len(words)
        char_ratio = sum(ch in TR_CHARS for ch in text) / max(1, sum(ch.isalpha() for ch in text))
        score = min(1.0, stop_ratio * 4 + char_ratio * 8)
        return ("tr" if score >= 0.5 else "?"), score

    def is_turkish(self, text: str, min_conf: float) -> tuple[bool, str, float]:
        top, tr = self.detect(text)
        return (top == "tr" and tr >= min_conf), top, tr
