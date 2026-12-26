"""
AI Sentinel - yapılandırma.

Tüm sınır değerleri SRS v0.8 EK A.6.1 tablosundan alınmıştır.
Değerler ortam değişkeni (veya backend/.env dosyası) ile değiştirilebilir.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path) -> None:
    """python-dotenv'e bağımlı olmamak için basit .env okuyucu (KEY=VALUE satırları)."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(BACKEND_DIR / ".env")


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def _env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def _env_bool(name: str, default: bool) -> bool:
    return os.environ.get(name, str(default)).lower() in {"1", "true", "yes", "evet"}


@dataclass(frozen=True)
class Settings:
    # --- Klasörler ---
    data_dir: Path = field(default_factory=lambda: Path(_env("AIS_DATA_DIR", str(BACKEND_DIR / "data"))))
    models_dir: Path = field(default_factory=lambda: Path(_env("AIS_MODELS_DIR", str(BACKEND_DIR / "models"))))
    samples_dir: Path = field(default_factory=lambda: Path(_env("AIS_SAMPLES_DIR", str(BACKEND_DIR / "samples"))))
    frontend_dist: Path = field(
        default_factory=lambda: Path(_env("AIS_FRONTEND_DIST", str(BACKEND_DIR.parent / "frontend" / "dist")))
    )

    # --- Model seçimi ---
    # auto: models/text/berturk varsa onu, yoksa models/text/tfidf kullanılır.
    text_model: str = field(default_factory=lambda: _env("AIS_TEXT_MODEL", "auto"))
    # Görsel model klasörü (models/image/<ad>/model.pt)
    image_model: str = field(default_factory=lambda: _env("AIS_IMAGE_MODEL", "auto"))
    device: str = field(default_factory=lambda: _env("AIS_DEVICE", "auto"))  # auto | cuda | cpu
    base_tokenizer: str = field(default_factory=lambda: _env("AIS_BASE_TOKENIZER", "dbmdz/bert-base-turkish-cased"))

    # --- Açıklanabilirlik (EK B.2) ---
    ig_steps: int = field(default_factory=lambda: _env_int("AIS_IG_STEPS", 64))
    ig_batch: int = field(default_factory=lambda: _env_int("AIS_IG_BATCH", 16))

    # --- Girdi sınırları (EK A.6.1) ---
    max_text_tokens: int = 512  # özel tokenlar dahil
    min_tr_confidence: float = field(default_factory=lambda: _env_float("AIS_MIN_TR_CONF", 0.80))
    max_image_bytes: int = 5_000_000  # 5 MB
    max_pdf_bytes: int = 5_000_000
    max_pdf_pages: int = 5
    max_pdf_images: int = 5
    max_pdf_text_tokens: int = 2_500  # özel tokenlar hariç
    min_pdf_image_side: int = 64  # daha küçük gömülü görseller (ikon vb.) desteklenmez

    # --- Saklama (NFR-12) ---
    content_retention_hours: float = field(default_factory=lambda: _env_float("AIS_CONTENT_HOURS", 24))
    summary_retention_days: float = field(default_factory=lambda: _env_float("AIS_SUMMARY_DAYS", 180))
    retention_interval_seconds: int = field(default_factory=lambda: _env_int("AIS_RETENTION_INTERVAL", 600))

    # --- Oturum ve güvenlik (NFR-09, NFR-10) ---
    session_hours: float = field(default_factory=lambda: _env_float("AIS_SESSION_HOURS", 24))
    cookie_name: str = "ais_oturum"
    cookie_secure: bool = field(default_factory=lambda: _env_bool("AIS_COOKIE_SECURE", False))  # HTTPS'te True
    pbkdf2_iterations: int = field(default_factory=lambda: _env_int("AIS_PBKDF2_ITER", 600_000))
    login_max_failures: int = 5
    login_window_seconds: int = 300
    cors_origins: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            o.strip() for o in _env("AIS_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if o.strip()
        )
    )

    @property
    def db_path(self) -> Path:
        return self.data_dir / "ai_sentinel.db"


settings = Settings()
