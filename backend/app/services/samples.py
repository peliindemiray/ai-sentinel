"""
Örnek analizler (FR-17). Örnekler eğitimde kullanılmamış TEST kümesinden
seçilir (scripts/export_demo_samples.py) ve gerçek etiketleriyle birlikte
gösterilir. Kullanıcı örneği seçince analiz canlı olarak çalıştırılır.

backend/samples/manifest.json:
[{"id": "metin-1", "tur": "metin", "dosya": "metin-1.txt", "gercek_etiket": "Human",
  "baslik": "...", "kaynak": "Türkçe test kümesi"}]
"""
from __future__ import annotations

import json
from pathlib import Path

from ..config import settings
from ..errors import BulunamadiHatasi

MEDIA = {".txt": "text/plain; charset=utf-8", ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".pdf": "application/pdf"}


def _manifest() -> list[dict]:
    path = settings.samples_dir / "manifest.json"
    if not path.exists():
        return []
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []


def list_samples() -> list[dict]:
    out = []
    for item in _manifest():
        entry = {k: item.get(k) for k in ("id", "tur", "baslik", "gercek_etiket", "kaynak", "uretici")}
        if item.get("tur") == "metin":
            p = settings.samples_dir / item["dosya"]
            entry["metin"] = p.read_text(encoding="utf-8") if p.exists() else ""
        out.append(entry)
    return out


def sample_file(sample_id: str) -> tuple[Path, str]:
    for item in _manifest():
        if item.get("id") == sample_id:
            root = settings.samples_dir.resolve()
            p = (root / item["dosya"]).resolve()
            if root in p.parents and p.exists():  # klasör dışına çıkılamaz
                return p, MEDIA.get(p.suffix.lower(), "application/octet-stream")
    raise BulunamadiHatasi("Örnek bulunamadı.")
