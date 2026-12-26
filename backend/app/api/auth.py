"""Kimlik uç noktaları: kayıt, giriş, çıkış, oturumdaki kullanıcı (FR-12, FR-13, FR-14)."""
from fastapi import APIRouter, Depends, Request, Response
from pydantic import BaseModel, Field

from ..config import settings
from ..services import auth_service
from .deps import current_user

router = APIRouter(prefix="/api/auth", tags=["Kimlik"])


class Kimlik(BaseModel):
    e_posta: str = Field(..., max_length=254, examples=["ogrenci@baskent.edu.tr"])
    parola: str = Field(..., max_length=256, examples=["en-az-8-karakter"])


@router.post("/kayit", status_code=201, summary="Yeni hesap oluştur (FR-12)")
def kayit(body: Kimlik):
    return auth_service.register(body.e_posta, body.parola)


@router.post("/giris", summary="Giriş yap; oturum httpOnly çerezle verilir (FR-13)")
def giris(body: Kimlik, response: Response):
    token, user = auth_service.login(body.e_posta, body.parola)
    response.set_cookie(
        settings.cookie_name,
        token,
        httponly=True,  # JavaScript erişemez (XSS'e karşı)
        samesite="lax",  # siteler arası istek sahteciliğine karşı
        secure=settings.cookie_secure,  # dağıtımda HTTPS ile True yapılır (NFR-10)
        max_age=int(settings.session_hours * 3600),
        path="/",
    )
    return user


@router.post("/cikis", summary="Oturumu sonlandır (FR-14)")
def cikis(request: Request, response: Response):
    auth_service.logout(request.cookies.get(settings.cookie_name))
    response.delete_cookie(settings.cookie_name, path="/")
    return {"ok": True}


@router.get("/ben", summary="Oturumdaki kullanıcı")
def ben(user: dict = Depends(current_user)):
    return {"kullanici_id": user["kullanici_id"], "e_posta": user["e_posta"]}
