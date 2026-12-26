import io
import sqlite3
from datetime import timedelta

import numpy as np
import pytest
from PIL import Image

from app.config import settings
from app.database import get_conn, iso, utcnow
from app.errors import (BulunamadiHatasi, CakismaHatasi, CokFazlaDeneme, DosyaCokBuyuk, GirdiHatasi,
                        ModelHazirDegil, YetkisizErisim)
from app.ml.pdf_parser import ParsedPdf as ParsedPdfStub
from app.ml.tokenization import ApproxTokenCounter
from app.services import analysis_service, auth_service, member_service
from app.services.report import build_report
from app.services.retention import run_retention
from app.validation import validate_image, validate_text

from conftest import EN_TEXT, TR_TEXT


def _png_bytes(size=(64, 48), color=(120, 160, 90)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _member(email="a@ornek.com"):
    auth_service.register(email, "parola123")
    token, user = auth_service.login(email, "parola123")
    return token, user


# ------------------------------------------------------------------ kimlik (FR-12/13/14)
def test_register_login_logout():
    token, user = _member()
    assert auth_service.user_from_token(token)["e_posta"] == "a@ornek.com"
    auth_service.logout(token)
    assert auth_service.user_from_token(token) is None  # FR-14: eski oturum geçersiz


def test_register_rules():
    auth_service.register("b@ornek.com", "parola123")
    with pytest.raises(CakismaHatasi):
        auth_service.register("B@Ornek.com", "parola123")  # büyük/küçük harf farkı aynı hesap
    with pytest.raises(GirdiHatasi):
        auth_service.register("gecersiz", "parola123")
    with pytest.raises(GirdiHatasi):
        auth_service.register("c@ornek.com", "kisa")
    with pytest.raises(GirdiHatasi):
        auth_service.register("", "parola123")


def test_password_not_stored_plain():
    auth_service.register("d@ornek.com", "parola123")
    with get_conn() as conn:
        h = conn.execute("SELECT parola_hash FROM kullanici").fetchone()[0]
    assert "parola123" not in h and h.startswith("pbkdf2_sha256$")


def test_wrong_password_and_rate_limit():
    auth_service.register("e@ornek.com", "parola123")
    for _ in range(settings.login_max_failures):
        with pytest.raises(YetkisizErisim):
            auth_service.login("e@ornek.com", "yanlis-parola")
    with pytest.raises(CokFazlaDeneme):
        auth_service.login("e@ornek.com", "parola123")


def test_change_password_keeps_this_session_only():
    token, user = _member("p@ornek.com")
    other, _ = auth_service.login("p@ornek.com", "parola123")  # ikinci cihaz
    uid = user["kullanici_id"]
    with pytest.raises(GirdiHatasi):
        auth_service.change_password(uid, "yanlis-parola", "yeniparola1", token)
    with pytest.raises(GirdiHatasi):
        auth_service.change_password(uid, "parola123", "kisa", token)
    with pytest.raises(GirdiHatasi):
        auth_service.change_password(uid, "parola123", "parola123", token)  # eskisiyle aynı
    auth_service.change_password(uid, "parola123", "yeniparola1", token)
    assert auth_service.user_from_token(token) is not None  # bu oturum açık kalır
    assert auth_service.user_from_token(other) is None  # diğer cihaz kapatılır
    with pytest.raises(YetkisizErisim):
        auth_service.login("p@ornek.com", "parola123")
    assert auth_service.login("p@ornek.com", "yeniparola1")[1]["kullanici_id"] == uid


def test_change_password_rate_limited():
    token, user = _member("r@ornek.com")
    for _ in range(settings.login_max_failures):
        with pytest.raises(GirdiHatasi):
            auth_service.change_password(user["kullanici_id"], "yanlis-parola", "yeniparola1", token)
    with pytest.raises(CokFazlaDeneme):
        auth_service.change_password(user["kullanici_id"], "parola123", "yeniparola1", token)


def test_change_email():
    token, user = _member("t@ornek.com")
    auth_service.register("dolu@ornek.com", "parola123")
    uid = user["kullanici_id"]
    with pytest.raises(GirdiHatasi):
        auth_service.change_email(uid, "yanlis-parola", "yeni@ornek.com")
    with pytest.raises(GirdiHatasi):
        auth_service.change_email(uid, "parola123", "gecersiz")
    with pytest.raises(GirdiHatasi):
        auth_service.change_email(uid, "parola123", "T@Ornek.com")  # aynı adres
    with pytest.raises(CakismaHatasi):
        auth_service.change_email(uid, "parola123", "Dolu@ornek.com")  # başka hesapta kayıtlı
    assert auth_service.change_email(uid, "parola123", " Yeni@Ornek.com ")["e_posta"] == "yeni@ornek.com"
    assert auth_service.user_from_token(token)["e_posta"] == "yeni@ornek.com"  # oturum açık kalır
    with pytest.raises(YetkisizErisim):
        auth_service.login("t@ornek.com", "parola123")
    assert auth_service.login("yeni@ornek.com", "parola123")[1]["kullanici_id"] == uid


def test_delete_account_removes_everything(reg):
    token, user = _member("s@ornek.com")
    uid = user["kullanici_id"]
    t = analysis_service.analyze_text(reg, TR_TEXT, uid)
    member_service.add_favorite(uid, t["analiz_id"])
    with pytest.raises(GirdiHatasi):
        auth_service.delete_account(uid, "yanlis-parola")
    auth_service.delete_account(uid, "parola123")
    assert auth_service.user_from_token(token) is None
    with get_conn() as conn:
        for table in ("kullanici", "oturum", "analiz", "bilesen", "sonuc", "favori"):
            assert conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0, table
    auth_service.register("s@ornek.com", "parola123")  # aynı e-postayla yeniden kayıt olunabilir


# ------------------------------------------------------------------ doğrulama (FR-01/02/19)
def test_text_validation(reg):
    with pytest.raises(GirdiHatasi):
        validate_text("   ", reg.token_counter, reg.lang)
    with pytest.raises(GirdiHatasi):
        validate_text("kelime " * 600, reg.token_counter, reg.lang)
    with pytest.raises(GirdiHatasi):
        validate_text(EN_TEXT, reg.token_counter, reg.lang)
    v = validate_text(TR_TEXT, reg.token_counter, reg.lang)
    assert v.tokens <= 512


def test_image_validation():
    assert validate_image(_png_bytes()).size == (64, 48)
    with pytest.raises(GirdiHatasi):
        validate_image(b"\x00" * 100)  # JPEG/PNG değil
    with pytest.raises(GirdiHatasi):
        validate_image(_png_bytes()[:40])  # kesik PNG
    with pytest.raises(GirdiHatasi):
        validate_image(b"GIF89a" + b"\x00" * 100)
    with pytest.raises(DosyaCokBuyuk):
        validate_image(b"\x89PNG\r\n\x1a\n" + b"\x00" * 5_000_001)


# ------------------------------------------------------------------ analiz akışı
def test_guest_result_not_stored(reg):
    res = analysis_service.analyze_text(reg, TR_TEXT, None)
    assert res["analiz_id"] is None and res["durum"] == "basarili"
    s = res["bilesenler"][0]["sonuc"]
    assert abs(sum(s["skorlar"].values()) - 1) < 1e-5 and s["sinif"] == "AI-Generated"
    assert set(s["skorlar"]) == {"Human", "AI-Generated"}  # gösterim iki sınıflı
    assert len(s["aciklama"]["uc_sinif_skorlari"]) == 3  # ham 3 sınıflı çıktı açıklamada saklanır
    with get_conn() as conn:
        assert conn.execute("SELECT COUNT(*) FROM analiz").fetchone()[0] == 0


def test_model_missing_returns_503(reg):
    reg.text = None
    reg.text_error = "yok"
    with pytest.raises(ModelHazirDegil):
        analysis_service.analyze_text(reg, TR_TEXT, None)


def test_member_history_favorites_compare(reg):
    _, user = _member()
    uid = user["kullanici_id"]
    t = analysis_service.analyze_text(reg, TR_TEXT, uid)
    g = analysis_service.analyze_image(reg, _png_bytes(), uid)
    assert t["analiz_id"] and g["analiz_id"]

    hist = member_service.history(uid, None, None, None)
    assert [h["tur"] for h in hist] == ["gorsel", "metin"]
    assert member_service.history(uid, "metin", None, None)[0]["analiz_id"] == t["analiz_id"]
    with pytest.raises(GirdiHatasi):
        member_service.history(uid, "video", None, None)

    d = member_service.detail(uid, t["analiz_id"])
    assert d["bilesenler"][0]["icerik"]["metin"] == TR_TEXT

    member_service.add_favorite(uid, t["analiz_id"])
    member_service.add_favorite(uid, t["analiz_id"])  # tekrar ekleme mükerrer yaratmaz
    favs = member_service.favorites(uid, None)
    assert len(favs) == 1 and favs[0]["favori"] is True
    assert member_service.favorites(uid, "gorsel") == []
    member_service.remove_favorite(uid, t["analiz_id"])
    assert member_service.favorites(uid, None) == []

    t2 = analysis_service.analyze_text(reg, TR_TEXT, uid)
    cmp = member_service.compare(uid, t["analiz_id"], t2["analiz_id"])
    assert cmp["tur"] == "metin"
    with pytest.raises(GirdiHatasi):
        member_service.compare(uid, t["analiz_id"], g["analiz_id"])  # farklı tür


def test_other_users_records_are_hidden(reg):
    _, u1 = _member("u1@ornek.com")
    _, u2 = _member("u2@ornek.com")
    a = analysis_service.analyze_text(reg, TR_TEXT, u1["kullanici_id"])
    with pytest.raises(BulunamadiHatasi):
        member_service.detail(u2["kullanici_id"], a["analiz_id"])
    with pytest.raises(BulunamadiHatasi):
        member_service.add_favorite(u2["kullanici_id"], a["analiz_id"])
    with pytest.raises(BulunamadiHatasi):
        member_service.delete(u2["kullanici_id"], a["analiz_id"])
    b = analysis_service.analyze_text(reg, TR_TEXT, u2["kullanici_id"])
    with pytest.raises(BulunamadiHatasi):
        member_service.compare(u2["kullanici_id"], a["analiz_id"], b["analiz_id"])
    # Veritabanı tetikleyicisi: servis atlansa bile başkasının analizine favori eklenemez
    with pytest.raises(sqlite3.IntegrityError):
        with get_conn() as conn:
            conn.execute("INSERT INTO favori VALUES (?, ?, ?)", (u2["kullanici_id"], a["analiz_id"], iso(utcnow())))


def test_date_filter_inclusive(reg):
    _, user = _member()
    uid = user["kullanici_id"]
    a = analysis_service.analyze_text(reg, TR_TEXT, uid)
    assert member_service.history(uid, None, a["tarih"], a["tarih"])  # sınırlar dahil
    future = iso(utcnow() + timedelta(days=1))
    assert member_service.history(uid, None, future, None) == []
    with pytest.raises(GirdiHatasi):
        member_service.history(uid, None, future, a["tarih"])


# ------------------------------------------------------------------ PDF birleştirme (FR-24, FR-33)
def test_pdf_partial_status(reg, monkeypatch):
    img = Image.new("RGB", (100, 80), (10, 20, 30))
    from app.ml.pdf_parser import PdfImageItem

    stub = ParsedPdfStub(
        page_count=2,
        page_texts=[(1, TR_TEXT), (2, EN_TEXT)],
        images=[PdfImageItem(1, 1, img), PdfImageItem(2, 1, None, "Görsel kodlaması desteklenmiyor (jb2).")],
    )
    monkeypatch.setattr(analysis_service, "parse_pdf", lambda data, tc: stub)
    res = analysis_service.analyze_pdf(reg, b"%PDF-", None)
    durumlar = [(c["sayfa_no"], c["tur"], c["durum"]) for c in res["bilesenler"]]
    assert durumlar == [(1, "metin", "basarili"), (2, "metin", "basarisiz"), (1, "gorsel", "basarili"), (2, "gorsel", "basarisiz")]
    assert res["durum"] == "kismi"
    assert "skorlar" not in res["ozet"]  # tek belge skoru yok


def test_pdf_nothing_found(reg, monkeypatch):
    monkeypatch.setattr(analysis_service, "parse_pdf", lambda d, tc: ParsedPdfStub(1, [], []))
    res = analysis_service.analyze_pdf(reg, b"%PDF-", None)
    assert res["durum"] == "basarisiz" and res["bilesenler"] == []


# ------------------------------------------------------------------ saklama (NFR-12)
def test_retention(reg):
    _, user = _member()
    uid = user["kullanici_id"]
    a = analysis_service.analyze_image(reg, _png_bytes(), uid)
    member_service.add_favorite(uid, a["analiz_id"])

    out = run_retention(iso(utcnow() + timedelta(hours=settings.content_retention_hours, minutes=1)))
    assert out["icerigi_silinen_analiz"] == 1
    d = member_service.detail(uid, a["analiz_id"])
    assert d["icerik_silindi"] and d["bilesenler"][0]["icerik"] is None
    assert d["bilesenler"][0]["sonuc"]["aciklama"] is None
    assert d["bilesenler"][0]["sonuc"]["sinif"] == "AI-Generated"  # özet kalır
    assert d["uyarilar"]

    out = run_retention(iso(utcnow() + timedelta(days=settings.summary_retention_days, minutes=1)))
    assert out["silinen_analiz"] == 1
    with get_conn() as conn:
        assert conn.execute("SELECT COUNT(*) FROM favori").fetchone()[0] == 0  # CASCADE
        assert conn.execute("SELECT COUNT(*) FROM bilesen").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM sonuc").fetchone()[0] == 0


# ------------------------------------------------------------------ rapor (FR-10)
def test_report_pdf(reg):
    _, user = _member()
    uid = user["kullanici_id"]
    t = analysis_service.analyze_text(reg, TR_TEXT, uid)
    g = analysis_service.analyze_image(reg, _png_bytes((300, 200)), uid)
    for aid in (t["analiz_id"], g["analiz_id"]):
        pdf = build_report(member_service.detail(uid, aid))
        assert pdf.startswith(b"%PDF") and len(pdf) > 1000
    run_retention(iso(utcnow() + timedelta(days=2)))
    assert build_report(member_service.detail(uid, g["analiz_id"])).startswith(b"%PDF")


# ------------------------------------------------------------------ parçalama (FR-31)
def test_approx_chunks_cover_text():
    tc = ApproxTokenCounter()
    text = " ".join(f"sözcük{i}" for i in range(1500))
    chunks = tc.split_chunks(text, 512)
    assert len(chunks) > 1
    for (s1, e1), (s2, _) in zip(chunks, chunks[1:]):
        assert e1 <= s2  # örtüşme yok
    for s, e in chunks:
        assert tc.count_tokens(text[s:e]) <= 512
    joined = " ".join(text[s:e] for s, e in chunks)
    assert joined == text


# ------------------------------------------------------------------ TF-IDF baseline
def test_tfidf_wrapper(tmp_path):
    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    from app.ml.text_preprocess import turkish_lower
    from app.ml.text_tfidf import TfidfTextModel

    X = ["insan yazdı bunu", "insan metni burada", "yapay zeka üretti", "yapay zeka metni", "karışık insan yapay", "karışık metin hibrit"]
    y = [0, 0, 1, 1, 2, 2]
    pipe = Pipeline([("tfidf", TfidfVectorizer(lowercase=False, ngram_range=(1, 2))), ("clf", LogisticRegression(max_iter=500))])
    pipe.fit([turkish_lower(x) for x in X], y)
    joblib.dump({"pipeline": pipe, "classes": ["Human", "AI-Generated", "Hybrid"], "version": "t"}, tmp_path / "model.joblib")
    m = TfidfTextModel(tmp_path / "model.joblib")
    text = "Yapay Zeka tarafından üretilmiş İnsan benzeri metin"
    probs, _ = m.predict(text)
    assert abs(probs.sum() - 1) < 1e-6
    ex = m.explain(text, int(np.argmax(probs)))
    for v in ex["vurgular"]:
        assert 0 <= v["baslangic"] < v["bitis"] <= len(text) and 0 < v["skor"] <= 1
    # İki sınıflı açıklama: "Yapay zekâ" ve "İnsan" yönleri birbirinin tersi; aynı sözcük ikisini birden desteklemez
    ex_ai, ex_h = m.explain(text, "AI-Generated"), m.explain(text, "Human")
    for ex in (ex_ai, ex_h):
        for v in ex["vurgular"]:
            assert 0 <= v["baslangic"] < v["bitis"] <= len(text) and 0 < v["skor"] <= 1
    spans_ai = {(v["baslangic"], v["bitis"]) for v in ex_ai["vurgular"]}
    spans_h = {(v["baslangic"], v["bitis"]) for v in ex_h["vurgular"]}
    assert not (spans_ai & spans_h)


def test_text_binary():
    from app.ml.labels import TEXT_CLASSES, text_binary

    cls, s = text_binary(np.array([0.2, 0.7, 0.1]), TEXT_CLASSES)
    assert cls == "AI-Generated" and set(s) == {"Human", "AI-Generated"}
    assert abs(s["AI-Generated"] - 0.8) < 1e-9 and abs(sum(s.values()) - 1) < 1e-9
    # Hibrit ağırlıklı metin de "Yapay zekâ" sayılır
    assert text_binary(np.array([0.4, 0.1, 0.5]), TEXT_CLASSES)[0] == "AI-Generated"
    # Eşitlikte İnsan (FR-26 sırası)
    assert text_binary(np.array([0.5, 0.3, 0.2]), TEXT_CLASSES)[0] == "Human"


def test_turkish_lower():
    from app.ml.text_preprocess import turkish_lower

    assert turkish_lower("IŞIK İzmir") == "ışık izmir"
    assert len(turkish_lower("İIİI")) == 4
