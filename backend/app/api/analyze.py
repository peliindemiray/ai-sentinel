"""Analiz uç noktaları — misafir ve üye kullanabilir (FR-01–06, FR-11, FR-22)."""
import time

from fastapi import APIRouter, Depends, File, UploadFile
from pydantic import BaseModel, Field

from ..config import settings
from ..errors import DosyaCokBuyuk
from ..services import analysis_service
from .deps import current_user_optional, get_registry

router = APIRouter(prefix="/api/analiz", tags=["Analiz"])


class MetinGirdisi(BaseModel):
    metin: str = Field(..., max_length=20_000, description="Analiz edilecek Türkçe metin (en çok 512 token)")


def _read_upload(dosya: UploadFile, limit: int, kind: str) -> bytes:
    data = dosya.file.read(limit + 1)
    if len(data) > limit:
        raise DosyaCokBuyuk(f"{kind} dosyası en fazla {limit / 1_000_000:.0f} MB olabilir.")
    return data


def _timed(fn, *args):
    t0 = time.perf_counter()
    result = fn(*args)
    result["sure_sn"] = round(time.perf_counter() - t0, 3)  # NFR-01/02/07 ölçümü için
    return result


def _uid(user):
    return user["kullanici_id"] if user else None


@router.post("/metin", summary="Türkçe metin analizi: Human / AI-Generated / Hybrid")
def metin(body: MetinGirdisi, reg=Depends(get_registry), user=Depends(current_user_optional)):
    return _timed(analysis_service.analyze_text, reg, body.metin, _uid(user))


@router.post("/gorsel", summary="Görsel analizi: Real / AI-Generated + Grad-CAM")
def gorsel(dosya: UploadFile = File(...), reg=Depends(get_registry), user=Depends(current_user_optional)):
    data = _read_upload(dosya, settings.max_image_bytes, "Görsel")
    return _timed(analysis_service.analyze_image, reg, data, _uid(user))


@router.post("/pdf", summary="PDF analizi: metin parçaları ve gömülü görseller ayrı ayrı")
def pdf(dosya: UploadFile = File(...), reg=Depends(get_registry), user=Depends(current_user_optional)):
    data = _read_upload(dosya, settings.max_pdf_bytes, "PDF")
    return _timed(analysis_service.analyze_pdf, reg, data, _uid(user))
