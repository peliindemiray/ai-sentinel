"""Hesap oluşturma, giriş, çıkış ve oturum doğrulama (FR-12, FR-13, FR-14, NFR-09)."""
from __future__ import annotations

import sqlite3
from datetime import timedelta

from ..config import settings
from ..database import get_conn, iso, utcnow
from ..errors import CakismaHatasi, CokFazlaDeneme, GirdiHatasi, YetkisizErisim
from ..security import (
    MIN_PASSWORD_LEN,
    hash_password,
    is_valid_email,
    login_limiter,
    new_session_token,
    normalize_email,
    token_hash,
    verify_password,
)


def register(email: str, password: str) -> dict:
    email = normalize_email(email)
    if not email:
        raise GirdiHatasi("E-posta boş olamaz.")
    if not is_valid_email(email):
        raise GirdiHatasi("Geçerli bir e-posta adresi girin.")
    if len(password or "") < MIN_PASSWORD_LEN:
        raise GirdiHatasi(f"Parola en az {MIN_PASSWORD_LEN} karakter olmalıdır.")
    pw_hash = hash_password(password)
    try:
        with get_conn() as conn:
            cur = conn.execute(
                "INSERT INTO kullanici (e_posta, parola_hash, olusturma_tarihi) VALUES (?, ?, ?)",
                (email, pw_hash, iso(utcnow())),
            )
            return {"kullanici_id": int(cur.lastrowid), "e_posta": email}
    except sqlite3.IntegrityError:
        raise CakismaHatasi("Bu e-posta adresiyle kayıtlı bir hesap zaten var.")


def login(email: str, password: str) -> tuple[str, dict]:
    email = normalize_email(email)
    if login_limiter.is_blocked(email):
        raise CokFazlaDeneme("Çok sayıda hatalı deneme. Lütfen birkaç dakika sonra tekrar deneyin.")
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM kullanici WHERE e_posta = ?", (email,)).fetchone()
        if row is None or not verify_password(password or "", row["parola_hash"]):
            login_limiter.register_failure(email)
            # Hangi bilginin yanlış olduğu söylenmez (hesap varlığı sızdırılmaz)
            raise YetkisizErisim("E-posta veya parola hatalı.")
        login_limiter.reset(email)
        token = new_session_token()
        now = utcnow()
        conn.execute(
            "INSERT INTO oturum (token_hash, kullanici_id, olusturma_tarihi, son_gecerlilik) VALUES (?, ?, ?, ?)",
            (token_hash(token), row["kullanici_id"], iso(now), iso(now + timedelta(hours=settings.session_hours))),
        )
        return token, {"kullanici_id": row["kullanici_id"], "e_posta": row["e_posta"]}


def logout(token: str | None) -> None:
    if not token:
        return
    with get_conn() as conn:
        conn.execute("DELETE FROM oturum WHERE token_hash = ?", (token_hash(token),))


def user_from_token(token: str | None) -> dict | None:
    if not token:
        return None
    with get_conn() as conn:
        row = conn.execute(
            """SELECT k.kullanici_id, k.e_posta, k.olusturma_tarihi FROM oturum o
               JOIN kullanici k ON k.kullanici_id = o.kullanici_id
               WHERE o.token_hash = ? AND o.son_gecerlilik > ?""",
            (token_hash(token), iso(utcnow())),
        ).fetchone()
        return dict(row) if row else None


def _check_current_password(conn, user_id: int, password: str, wrong_msg: str = "Parola hatalı.") -> dict:
    """Hassas hesap işlemlerinden önce mevcut parolayı doğrular; hatalı denemeler giriş gibi sınırlanır."""
    row = conn.execute("SELECT * FROM kullanici WHERE kullanici_id = ?", (user_id,)).fetchone()
    if row is None:
        raise YetkisizErisim("Bu işlev için giriş yapmalısınız.")
    key = f"hesap:{row['e_posta']}"
    if login_limiter.is_blocked(key):
        raise CokFazlaDeneme("Çok sayıda hatalı deneme. Lütfen birkaç dakika sonra tekrar deneyin.")
    if not verify_password(password or "", row["parola_hash"]):
        login_limiter.register_failure(key)
        # 401 değil 400: oturum geçerli, yalnız girilen parola yanlış
        raise GirdiHatasi(wrong_msg)
    login_limiter.reset(key)
    return dict(row)


def change_password(user_id: int, current: str, new: str, keep_token: str | None) -> None:
    """Parola değiştirme. Bu oturum açık kalır; diğer cihazlardaki oturumlar kapatılır."""
    if len(new or "") < MIN_PASSWORD_LEN:
        raise GirdiHatasi(f"Yeni parola en az {MIN_PASSWORD_LEN} karakter olmalıdır.")
    with get_conn() as conn:
        row = _check_current_password(conn, user_id, current, "Mevcut parola hatalı.")
        if verify_password(new, row["parola_hash"]):
            raise GirdiHatasi("Yeni parola mevcut parolayla aynı olamaz.")
        conn.execute("UPDATE kullanici SET parola_hash = ? WHERE kullanici_id = ?", (hash_password(new), user_id))
        conn.execute(
            "DELETE FROM oturum WHERE kullanici_id = ? AND token_hash <> ?",
            (user_id, token_hash(keep_token) if keep_token else ""),
        )


def delete_account(user_id: int, password: str) -> None:
    """Hesabı ve ona bağlı her şeyi (oturumlar, analizler, sonuçlar, favoriler) kalıcı olarak siler."""
    with get_conn() as conn:
        _check_current_password(conn, user_id, password)
        conn.execute("DELETE FROM kullanici WHERE kullanici_id = ?", (user_id,))  # ON DELETE CASCADE


def change_email(user_id: int, password: str, new_email: str) -> dict:
    """E-posta değiştirme; parolayla onaylanır. Oturumlar açık kalır.
    Not: Doğrulama e-postası gönderilmez (projede e-posta altyapısı yok); gerçek dağıtımda yeni adrese onay bağlantısı gerekir.
    """
    email = normalize_email(new_email)
    if not email:
        raise GirdiHatasi("E-posta boş olamaz.")
    if not is_valid_email(email):
        raise GirdiHatasi("Geçerli bir e-posta adresi girin.")
    with get_conn() as conn:
        row = _check_current_password(conn, user_id, password)
        if email == normalize_email(row["e_posta"]):
            raise GirdiHatasi("Yeni e-posta mevcut adresinle aynı.")
        try:
            conn.execute("UPDATE kullanici SET e_posta = ? WHERE kullanici_id = ?", (email, user_id))
        except sqlite3.IntegrityError:
            raise CakismaHatasi("Bu e-posta adresiyle kayıtlı bir hesap zaten var.")
    return {"kullanici_id": user_id, "e_posta": email}
