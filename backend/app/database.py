"""
SQLite veritabanı katmanı.

Tablolar raporun Şekil 2.2'deki mantıksal ER modeliyle birebir eşleşir:
  KULLANICI 1:N ANALİZ 1:N BİLEŞEN 1:0..1 SONUÇ N:1 MODEL_SÜRÜMÜ
  KULLANICI 1:N FAVORİ N:1 ANALİZ
Ek olarak oturum (FR-13/14) tablosu tutulur.

Silme kuralları (ER notu): analiz silinince bileşen, sonuç ve favoriler de
silinir (ON DELETE CASCADE). secure_delete açık olduğu için silinen içerik
veritabanı dosyasında sıfırlarla üzerine yazılır (NFR-12).
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from .config import settings

SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS kullanici (
    kullanici_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    e_posta           TEXT NOT NULL UNIQUE COLLATE NOCASE,
    parola_hash       TEXT NOT NULL,
    olusturma_tarihi  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS oturum (
    token_hash        TEXT PRIMARY KEY,           -- token'ın kendisi değil SHA-256 özeti saklanır
    kullanici_id      INTEGER NOT NULL REFERENCES kullanici(kullanici_id) ON DELETE CASCADE,
    olusturma_tarihi  TEXT NOT NULL,
    son_gecerlilik    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS model_surumu (
    model_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    ad         TEXT NOT NULL,
    surum      TEXT NOT NULL,
    modalite   TEXT NOT NULL CHECK (modalite IN ('metin', 'gorsel')),
    UNIQUE (ad, surum, modalite)
);

CREATE TABLE IF NOT EXISTS analiz (
    analiz_id               INTEGER PRIMARY KEY AUTOINCREMENT,
    kullanici_id            INTEGER NOT NULL REFERENCES kullanici(kullanici_id) ON DELETE CASCADE,
    tur                     TEXT NOT NULL CHECK (tur IN ('metin', 'gorsel', 'pdf')),
    tarih                   TEXT NOT NULL,
    durum                   TEXT NOT NULL CHECK (durum IN ('basarili', 'kismi', 'basarisiz')),
    icerik_silinme_tarihi   TEXT NOT NULL,        -- tarih + 24 saat (NFR-12)
    silinme_tarihi          TEXT NOT NULL,        -- tarih + 180 gün (NFR-12)
    icerik_silindi          INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS ix_analiz_kullanici_tarih ON analiz(kullanici_id, tarih);

CREATE TABLE IF NOT EXISTS bilesen (
    bilesen_id  INTEGER PRIMARY KEY AUTOINCREMENT,
    analiz_id   INTEGER NOT NULL REFERENCES analiz(analiz_id) ON DELETE CASCADE,
    sayfa_no    INTEGER,                          -- yalnız PDF bileşenlerinde dolu
    sira        INTEGER NOT NULL,
    tur         TEXT NOT NULL CHECK (tur IN ('metin', 'gorsel')),
    durum       TEXT NOT NULL CHECK (durum IN ('basarili', 'basarisiz')),
    hata        TEXT,
    icerik      TEXT                              -- ham metin / önizleme; 24 saat sonra NULL
);
CREATE INDEX IF NOT EXISTS ix_bilesen_analiz ON bilesen(analiz_id);

CREATE TABLE IF NOT EXISTS sonuc (
    bilesen_id      INTEGER PRIMARY KEY REFERENCES bilesen(bilesen_id) ON DELETE CASCADE,
    model_id        INTEGER NOT NULL REFERENCES model_surumu(model_id),
    sinif           TEXT NOT NULL,
    skorlar         TEXT NOT NULL,                -- JSON: {"Human": 0.1, ...}
    aciklama_ozeti  TEXT NOT NULL,                -- içeriksiz yöntem bilgisi (180 gün kalır)
    aciklama_detay  TEXT                          -- JSON: vurgular / ısı haritası; 24 saat sonra NULL
);

CREATE TABLE IF NOT EXISTS favori (
    kullanici_id    INTEGER NOT NULL REFERENCES kullanici(kullanici_id) ON DELETE CASCADE,
    analiz_id       INTEGER NOT NULL REFERENCES analiz(analiz_id) ON DELETE CASCADE,
    eklenme_tarihi  TEXT NOT NULL,
    PRIMARY KEY (kullanici_id, analiz_id)
);

-- ER notu: "Favori yalnız sahibinin analizine bağlanır." Bu kural veritabanı
-- düzeyinde de zorlanır; servis katmanındaki kontrol atlansa bile ihlal edilemez.
CREATE TRIGGER IF NOT EXISTS favori_sahip_kontrol
BEFORE INSERT ON favori
WHEN (SELECT kullanici_id FROM analiz WHERE analiz_id = NEW.analiz_id) IS NOT NEW.kullanici_id
BEGIN
    SELECT RAISE(ABORT, 'favori yalniz sahibinin analizine eklenebilir');
END;
"""


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def iso(dt: datetime) -> str:
    """Tarihleri UTC ISO-8601 metni olarak saklarız; metin karşılaştırması sıralamayı korur."""
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def parse_iso(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%dT%H:%M:%S.%fZ").replace(tzinfo=timezone.utc)


def _connect(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(path, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA secure_delete = ON")
    return conn


@contextmanager
def get_conn(path: Path | None = None) -> Iterator[sqlite3.Connection]:
    """Her işlem kendi bağlantısını açar; hata olursa işlem geri alınır."""
    conn = _connect(path or settings.db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(path: Path | None = None) -> None:
    db_path = path or settings.db_path
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = _connect(db_path)
    try:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.executescript(SCHEMA)
        conn.commit()
    finally:
        conn.close()


def get_or_create_model_id(conn: sqlite3.Connection, ad: str, surum: str, modalite: str) -> int:
    row = conn.execute(
        "SELECT model_id FROM model_surumu WHERE ad = ? AND surum = ? AND modalite = ?", (ad, surum, modalite)
    ).fetchone()
    if row:
        return int(row["model_id"])
    cur = conn.execute("INSERT INTO model_surumu (ad, surum, modalite) VALUES (?, ?, ?)", (ad, surum, modalite))
    return int(cur.lastrowid)
