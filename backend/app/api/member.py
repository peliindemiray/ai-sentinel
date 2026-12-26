"""Üye uç noktaları: geçmiş, detay, silme, karşılaştırma, PDF rapor, favoriler, hesap (FR-07–10, 15–18, 21, 23)."""
from fastapi import APIRouter, Depends, Request, Response
from pydantic import BaseModel, Field

from ..config import settings
from ..services import auth_service, member_service
from ..services.report import build_report
from .deps import current_user, normalize_datetime

router = APIRouter(tags=["Üye işlevleri"])


@router.get("/api/analizler", summary="Analiz geçmişi; tür ve tarih aralığı filtresi (FR-08, FR-23)")
def gecmis(tur: str | None = None, baslangic: str | None = None, bitis: str | None = None, user=Depends(current_user)):
    return member_service.history(user["kullanici_id"], tur, normalize_datetime(baslangic), normalize_datetime(bitis))


@router.get("/api/analizler/karsilastir", summary="Aynı türde iki analizi karşılaştır (FR-09)")
def karsilastir(a: int, b: int, user=Depends(current_user)):
    return member_service.compare(user["kullanici_id"], a, b)


@router.get("/api/analizler/{analiz_id}", summary="Analiz detayı")
def detay(analiz_id: int, user=Depends(current_user)):
    return member_service.detail(user["kullanici_id"], analiz_id)


@router.delete("/api/analizler/{analiz_id}", status_code=204, summary="Analizi sil")
def sil(analiz_id: int, user=Depends(current_user)):
    member_service.delete(user["kullanici_id"], analiz_id)
    return Response(status_code=204)


@router.get("/api/analizler/{analiz_id}/rapor.pdf", summary="PDF analiz raporu indir (FR-10)")
def rapor(analiz_id: int, user=Depends(current_user)):
    pdf = build_report(member_service.detail(user["kullanici_id"], analiz_id))
    return Response(
        pdf,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="ai-sentinel-analiz-{analiz_id}.pdf"'},
    )


@router.get("/api/favoriler", summary="Favoriler; tür filtresi (FR-16, FR-23)")
def favoriler(tur: str | None = None, user=Depends(current_user)):
    return member_service.favorites(user["kullanici_id"], tur)


@router.put("/api/favoriler/{analiz_id}", status_code=204, summary="Favorilere ekle (FR-15)")
def favori_ekle(analiz_id: int, user=Depends(current_user)):
    member_service.add_favorite(user["kullanici_id"], analiz_id)
    return Response(status_code=204)


@router.delete("/api/favoriler/{analiz_id}", status_code=204, summary="Favorilerden çıkar (FR-15)")
def favori_cikar(analiz_id: int, user=Depends(current_user)):
    member_service.remove_favorite(user["kullanici_id"], analiz_id)
    return Response(status_code=204)


@router.get("/api/hesap", summary="Hesap bilgileri (FR-18)")
def hesap(user=Depends(current_user)):
    return member_service.account(user)


class ParolaDegistir(BaseModel):
    mevcut_parola: str = Field(..., max_length=256)
    yeni_parola: str = Field(..., max_length=256)


class EpostaDegistir(BaseModel):
    yeni_e_posta: str = Field(..., max_length=254)
    parola: str = Field(..., max_length=256)


class HesapSil(BaseModel):
    parola: str = Field(..., max_length=256)


@router.put("/api/hesap/parola", status_code=204, summary="Parolayı değiştir (diğer oturumlar kapatılır)")
def parola_degistir(body: ParolaDegistir, request: Request, user=Depends(current_user)):
    auth_service.change_password(
        user["kullanici_id"], body.mevcut_parola, body.yeni_parola, request.cookies.get(settings.cookie_name)
    )
    return Response(status_code=204)


@router.put("/api/hesap/e-posta", summary="E-posta adresini değiştir (parolayla onaylanır)")
def eposta_degistir(body: EpostaDegistir, user=Depends(current_user)):
    return auth_service.change_email(user["kullanici_id"], body.parola, body.yeni_e_posta)


@router.post("/api/hesap/sil", status_code=204, summary="Hesabı ve tüm verilerini kalıcı olarak sil")
def hesap_sil(body: HesapSil, user=Depends(current_user)):
    auth_service.delete_account(user["kullanici_id"], body.parola)
    response = Response(status_code=204)
    response.delete_cookie(settings.cookie_name, path="/")
    return response
