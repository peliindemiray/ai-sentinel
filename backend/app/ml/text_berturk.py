"""
Transformer tabanlı Türkçe metin sınıflandırıcı (BERTurk; XLM-R ve DistilBERTurk
da aynı kodla çalışır) + Integrated Gradients açıklaması (FR-26, FR-27, FR-28).

Klasör yapısı (training/text/train_transformer.py üretir):
    models/text/berturk/
        config.json, model.safetensors, tokenizer dosyaları
        sentinel_meta.json   -> sınıflar, sıcaklık (kalibrasyon), sürüm, test metrikleri
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .labels import TEXT_CLASSES, softmax


class TransformerTextModel:
    modality = "metin"
    kind = "transformer"

    def __init__(self, model_dir: Path, device: str, ig_steps: int = 64, ig_batch: int = 16):
        import os

        os.environ.setdefault("USE_HUB_KERNELS", "NO")  # transformers 5: Hub'dan "kernel" kodu indirip çalıştırmayı kapat
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.model_dir = Path(model_dir)
        meta_path = self.model_dir / "sentinel_meta.json"
        self.meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        self.classes: list[str] = self.meta.get("classes", TEXT_CLASSES)
        self.temperature = float(self.meta.get("temperature", 1.0))
        self.name = self.meta.get("display_name", "BERTurk")
        self.version = self.meta.get("version", "pilot")
        self.max_len = int(self.meta.get("max_len", 512))
        self.device = device
        self.ig_steps = ig_steps
        self.ig_batch = ig_batch
        if str(device).startswith("cuda") and torch.cuda.get_device_properties(0).total_memory < 6e9:
            self.ig_batch = min(ig_batch, 4)  # 4 GB'lık kartlarda (ör. GTX 1650 Ti) bellek taşmasını önle

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_dir)
        self.model.to(device).eval()
        # Ağırlıkların türevine ihtiyaç yok; yalnız girişe göre türev alınacak (IG)
        for p in self.model.parameters():
            p.requires_grad_(False)

    # ------------------------------------------------------------------ yardımcılar
    def _encode(self, text: str):
        return self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_len,
            return_offsets_mapping=True,
            return_special_tokens_mask=True,
            return_tensors="pt",
        )

    def _logits_from_embeds(self, embeds, attention_mask):
        return self.model(inputs_embeds=embeds, attention_mask=attention_mask).logits

    # ------------------------------------------------------------------ tahmin
    def predict(self, text: str) -> tuple[np.ndarray, np.ndarray]:
        torch = self.torch
        enc = self._encode(text)
        with torch.no_grad():
            logits = self.model(
                input_ids=enc["input_ids"].to(self.device),
                attention_mask=enc["attention_mask"].to(self.device),
            ).logits[0].float().cpu().numpy()
        # Sıcaklık ölçeklemesi (NFR-16): skorlar toplamı 1 olan olasılık dağılımı
        return softmax(logits, self.temperature), logits

    # ------------------------------------------------------------------ açıklama
    def _objective(self, target):
        """IG'nin açıkladığı skaler F(logitler).

        target int  -> o sınıfın logiti (eski 3 sınıflı açıklama).
        target "AI-Generated" / "Human" -> iki sınıflı kararın log-olasılık oranı:
            F = log(P_YZ + P_Hibrit) − log(P_İnsan)   (sıcaklık ölçeklemesi dahil)
        "Human" için işaret ters çevrilir; böylece vurgular her zaman gösterilen kararı destekleyen sözcüklerdir.
        """
        torch = self.torch
        if isinstance(target, str):
            h = self.classes.index("Human")
            others = [i for i in range(len(self.classes)) if i != h]
            sign = 1.0 if target != "Human" else -1.0
            temp = max(self.temperature, 1e-6)

            def f(logits):
                z = logits.float() / temp
                return sign * (torch.logsumexp(z[:, others], dim=-1) - z[:, h])

            return f
        idx = int(target)
        return lambda logits: logits[:, idx]

    def explain(self, text: str, target) -> dict:
        """Integrated Gradients (EK B.2).

        IG_i(x) = (x_i - x'_i) * ∫_0^1 ∂F(x' + α(x - x')) / ∂x_i dα
        F: _objective(target) (iki sınıflı kararın log-olasılık oranı ya da bir sınıfın logiti),
        x: token gömmeleri, x': referans gömmeler
        (özel tokenlar korunur, içerik tokenları [MASK] ile değiştirilir).
        İntegral, ig_steps adımlı yamuk (trapez) kuralıyla yaklaşık hesaplanır.
        """
        torch = self.torch
        objective = self._objective(target)
        enc = self._encode(text)
        dev = self.device
        input_ids = enc["input_ids"].to(dev)
        attn = enc["attention_mask"].to(dev)
        special = enc["special_tokens_mask"][0].bool().to(dev)
        offsets = enc["offset_mapping"][0].tolist()
        word_ids = enc.word_ids(0)

        mask_id = self.tokenizer.mask_token_id
        if mask_id is None:
            mask_id = self.tokenizer.pad_token_id or 0
        baseline_ids = input_ids.clone()
        baseline_ids[0, ~special] = mask_id

        emb_layer = self.model.get_input_embeddings()
        with torch.no_grad():
            x = emb_layer(input_ids).float()       # [1, L, H]
            x0 = emb_layer(baseline_ids).float()   # [1, L, H]

        steps = max(2, int(self.ig_steps))
        alphas = torch.linspace(0.0, 1.0, steps + 1, device=dev)
        weights = torch.full((steps + 1,), 1.0 / steps, device=dev)
        weights[0] = weights[-1] = 0.5 / steps  # yamuk kuralı ağırlıkları

        delta = x - x0

        def integrate(batch: int):
            avg = torch.zeros_like(x)
            for i in range(0, steps + 1, batch):
                a = alphas[i : i + batch].view(-1, 1, 1)
                xi = (x0 + a * delta).detach().requires_grad_(True)
                with torch.enable_grad():
                    logits = self._logits_from_embeds(xi, attn.expand(xi.shape[0], -1))
                    (grad,) = torch.autograd.grad(objective(logits).sum(), xi)
                avg += (grad * weights[i : i + batch].view(-1, 1, 1)).sum(dim=0, keepdim=True)
            return avg

        # GPU belleği yetmezse adım grubunu yarıya indirip yeniden dene (sonuç değişmez, yalnız süre uzar)
        while True:
            try:
                avg_grad = integrate(self.ig_batch)
                break
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if self.ig_batch == 1:
                    raise
                self.ig_batch = max(1, self.ig_batch // 2)

        token_attr = (delta * avg_grad).sum(dim=-1)[0]  # [L]: gömme boyutları toplanır
        with torch.no_grad():
            f_x = objective(self._logits_from_embeds(x, attn))[0]
            f_x0 = objective(self._logits_from_embeds(x0, attn))[0]
        residual = float(token_attr.sum() - (f_x - f_x0))  # tamlık (completeness) artık hatası
        token_attr = token_attr.detach().float().cpu().numpy()

        # Alt sözcük (##) tokenlarını sözcük düzeyinde birleştir; özgün karakter konumlarına eşle
        words: list[dict] = []
        for ti, wid in enumerate(word_ids):
            if wid is None:
                continue
            s, e = offsets[ti]
            if e <= s:
                continue
            if words and words[-1]["wid"] == wid:
                words[-1]["bitis"] = e
                words[-1]["skor"] += float(token_attr[ti])
            else:
                words.append({"wid": wid, "baslangic": s, "bitis": e, "skor": float(token_attr[ti])})

        positives = [w for w in words if w["skor"] > 0]
        max_pos = max((w["skor"] for w in positives), default=0.0)
        vurgular = [
            {"baslangic": int(w["baslangic"]), "bitis": int(w["bitis"]), "skor": round(w["skor"] / max_pos, 4)}
            for w in positives
            if max_pos > 0 and 0 <= w["baslangic"] < w["bitis"] <= len(text)
        ]
        return {
            "yontem": "Integrated Gradients",
            "adim": steps,
            "referans": "[MASK] gömmeleri (özel tokenlar korunur)",
            "hedef": ("log(P_YZ + P_Hibrit) − log(P_İnsan)" + (" (işaret ters)" if target == "Human" else ""))
            if isinstance(target, str) else f"{self.classes[int(target)]} logiti",
            "artik_hata": round(residual, 5),
            "logit_farki": round(float(f_x - f_x0), 5),
            "vurgular": vurgular,
        }

    def summary(self) -> str:
        return f"Integrated Gradients, {self.ig_steps} adım, [MASK] referansı; kararı destekleyen sözcükler"
