"""
Klasik baseline: TF-IDF + Logistic Regression (araştırma raporu 4.4, SRS 2.2).

Doğrusal model olduğu için açıklama kesin hesaplanır: bir sözcüğün hedef
sınıfa katkısı = tfidf_değeri × (w_hedef − ortalama_w). Bu, transformer'daki
Integrated Gradients'ın baseline karşılığıdır.

Dosya: models/text/tfidf/model.joblib (training/text/train_tfidf.py üretir)
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .labels import TEXT_CLASSES, softmax
from .text_preprocess import turkish_lower

TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")  # TfidfVectorizer varsayılan token_pattern


class TfidfTextModel:
    modality = "metin"
    kind = "tfidf"

    def __init__(self, path: Path):
        import joblib

        bundle = joblib.load(path)
        self.pipeline = bundle["pipeline"]
        self.classes: list[str] = bundle.get("classes", TEXT_CLASSES)
        self.temperature = float(bundle.get("temperature", 1.0))
        self.version = bundle.get("version", "baseline")
        self.name = bundle.get("display_name", "TF-IDF + Logistic Regression")
        self.meta = {k: v for k, v in bundle.items() if k != "pipeline"}
        self.vec = self.pipeline.named_steps["tfidf"]
        self.clf = self.pipeline.named_steps["clf"]
        # clf.classes_ sınıf kimlikleridir (0,1,2); sıralamayı TEXT_CLASSES'a göre sabitle
        self._order = [list(self.clf.classes_).index(i) for i in range(len(self.classes))]

    def predict(self, text: str) -> tuple[np.ndarray, np.ndarray]:
        proba = self.clf.predict_proba(self.vec.transform([turkish_lower(text)]))[0][self._order]
        log_p = np.log(np.clip(proba, 1e-12, 1.0))
        return softmax(log_p, self.temperature), log_p

    def explain(self, text: str, target) -> dict:
        """target int -> o sınıfın katkısı; "AI-Generated"/"Human" -> iki sınıflı karar.

        İki sınıflı kararda yön, log(P_YZ + P_Hibrit) − log(P_İnsan) ifadesinin özniteliklere göre
        türevidir: Σ_o q_o·w_o − w_İnsan (q: YZ ve Hibrit olasılıklarının kendi içinde oranı).
        """
        X = self.vec.transform([turkish_lower(text)])
        coef = self.clf.coef_
        if coef.shape[0] == 1:  # ikili durum (kullanılmıyor ama güvenli)
            coef = np.vstack([-coef[0], coef[0]])
        coef = coef[self._order]
        if isinstance(target, str):
            h = self.classes.index("Human")
            others = [i for i in range(len(self.classes)) if i != h]
            proba = self.clf.predict_proba(X)[0][self._order]
            q = proba[others] / max(float(proba[others].sum()), 1e-12)
            diff = (q[:, None] * coef[others]).sum(axis=0) - coef[h]
            if target == "Human":
                diff = -diff
        else:
            diff = coef[target] - coef.mean(axis=0)
        vocab = self.vec.vocabulary_
        row = X.tocsr()
        feat_val = dict(zip(row.indices.tolist(), row.data.tolist()))

        matches = list(TOKEN_RE.finditer(text))
        norms = [turkish_lower(m.group()) for m in matches]
        scores = np.zeros(len(matches))
        for i, w in enumerate(norms):
            j = vocab.get(w)
            if j is not None and j in feat_val:
                scores[i] += feat_val[j] * diff[j]
            if i > 0:  # iki sözcüklük öbek katkısı iki sözcüğe paylaştırılır
                j2 = vocab.get(norms[i - 1] + " " + w)
                if j2 is not None and j2 in feat_val:
                    c = feat_val[j2] * diff[j2] / 2
                    scores[i] += c
                    scores[i - 1] += c
        max_pos = scores.max() if len(scores) and scores.max() > 0 else 0.0
        vurgular = [
            {"baslangic": m.start(), "bitis": m.end(), "skor": round(float(s / max_pos), 4)}
            for m, s in zip(matches, scores)
            if max_pos > 0 and s > 0
        ]
        return {"yontem": "Doğrusal katkı (TF-IDF × katsayı farkı)", "vurgular": vurgular, "artik_hata": None}

    def summary(self) -> str:
        return "Doğrusal model katkısı (TF-IDF değeri × sınıf katsayısı farkı); kararı destekleyen sözcükler"
