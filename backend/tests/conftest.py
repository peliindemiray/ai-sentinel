"""Birim testleri için ortak ayarlar: geçici veritabanı ve sahte (fake) modeller.

Testler gerçek model dosyası gerektirmez; servis katmanının (doğrulama, kayıt,
geçmiş, favori, saklama, rapor) doğru çalıştığını sınar.
Çalıştırma:  cd backend  &&  python -m pytest -q
"""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

_TMP = tempfile.mkdtemp(prefix="ais_test_")
os.environ["AIS_DATA_DIR"] = _TMP
os.environ["AIS_PBKDF2_ITER"] = "1000"  # testleri hızlandırmak için
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import settings  # noqa: E402
from app.database import init_db  # noqa: E402
from app.ml.imaging import to_data_url  # noqa: E402
from app.ml.labels import IMAGE_CLASSES, TEXT_CLASSES  # noqa: E402
from app.ml.registry import ModelRegistry  # noqa: E402


class FakeTextModel:
    name, version, kind, meta = "FakeText", "test", "fake", {}
    classes = TEXT_CLASSES

    def predict(self, text):
        p = np.array([0.2, 0.7, 0.1])
        return p, np.log(p)

    def explain(self, text, target):
        return {"yontem": "fake", "vurgular": [{"baslangic": 0, "bitis": min(5, len(text)), "skor": 1.0}]}

    def summary(self):
        return "sahte açıklama"


class FakeImageModel:
    name, version, arch, meta = "FakeImage", "test", "fake", {}
    classes = IMAGE_CLASSES

    def analyze(self, img):
        return {"probs": np.array([0.3, 0.7]), "logits": np.zeros(2), "target": 1,
                "aciklama": {"yontem": "Grad-CAM", "katman": "x", "isi_haritasi": to_data_url(img), "uyari": None}}

    def summary(self):
        return "sahte grad-cam"


@pytest.fixture(autouse=True)
def fresh_db():
    if settings.db_path.exists():
        settings.db_path.unlink()
    init_db()
    from app.security import login_limiter

    login_limiter._failures.clear()
    yield


@pytest.fixture
def reg():
    r = ModelRegistry(settings)
    r.text = FakeTextModel()
    r.image = FakeImageModel()
    r.text_error = r.image_error = None
    return r


TR_TEXT = (
    "Bu çalışmada yapay zekâ tarafından üretilen metinlerin tespit edilmesi için bir yöntem önerilmektedir. "
    "Önerilen yöntem, Türkçe metinler üzerinde eğitilmiş bir dil modeli ile birlikte çalışır ve sonuçları "
    "kullanıcıya açıklanabilir biçimde sunar. Bu nedenle çalışmanın en önemli katkısı, Türkçe için ayrı bir veri "
    "seti oluşturulması ve modelin bu veri üzerinde değerlendirilmesidir."
)
EN_TEXT = (
    "This is an English paragraph that should be rejected by the language check because the system only "
    "accepts Turkish input for the text classifier and the model was trained on Turkish data only."
)
