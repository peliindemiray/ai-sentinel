"""Sistem durumu ve örnek analizler (FR-17)."""
from fastapi import APIRouter, Depends
from fastapi.responses import FileResponse

from ..config import settings
from ..services import samples
from .deps import get_registry

router = APIRouter(tags=["Sistem"])


@router.get("/api/durum", summary="Model durumu, sürümleri ve girdi sınırları")
def durum(reg=Depends(get_registry)):
    return {
        "durum": "ok",
        **reg.status(),
        "sinirlar": {
            "metin_token": settings.max_text_tokens,
            "gorsel_bayt": settings.max_image_bytes,
            "pdf_bayt": settings.max_pdf_bytes,
            "pdf_sayfa": settings.max_pdf_pages,
            "pdf_gorsel": settings.max_pdf_images,
            "pdf_metin_token": settings.max_pdf_text_tokens,
            "icerik_saklama_saat": settings.content_retention_hours,
            "ozet_saklama_gun": settings.summary_retention_days,
        },
    }


@router.get("/api/ornekler", summary="Örnek analiz girdileri (test kümesinden)")
def ornekler():
    return samples.list_samples()


@router.get("/api/ornekler/{ornek_id}/dosya", summary="Örnek dosyasını indir")
def ornek_dosya(ornek_id: str):
    path, media = samples.sample_file(ornek_id)
    return FileResponse(path, media_type=media)
