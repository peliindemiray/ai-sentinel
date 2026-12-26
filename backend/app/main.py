"""
AI Sentinel — FastAPI uygulaması.

Çalıştırma (backend klasöründe):   python run.py
API belgeleri (Swagger):            http://127.0.0.1:8000/docs
Arayüz (frontend build edildiyse):  http://127.0.0.1:8000
"""
from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from .api import analyze, auth, member, system
from .config import settings
from .database import init_db
from .errors import SentinelError
from .ml.registry import ModelRegistry
from .services.retention import run_retention

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("ai_sentinel")


async def _retention_loop():
    while True:
        await asyncio.sleep(settings.retention_interval_seconds)
        try:
            out = await run_in_threadpool(run_retention)
            if any(out.values()):
                log.info("Saklama görevi: %s", out)
        except Exception:
            log.exception("Saklama görevi hatası")


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    reg = ModelRegistry(settings)
    log.info("Modeller yükleniyor...")
    await run_in_threadpool(reg.load_all)
    st = reg.status()
    log.info("Cihaz: %s | Metin: %s | Görsel: %s | Dil denetimi: %s | Tokenizer: %s",
             st["cihaz"],
             st["metin_modeli"].get("ad") or "YOK (" + str(st["metin_modeli"].get("hata")) + ")",
             st["gorsel_modeli"].get("ad") or "YOK (" + str(st["gorsel_modeli"].get("hata")) + ")",
             st["dil_denetimi"], st["tokenizer"]["tur"])
    app.state.registry = reg
    log.info("Saklama görevi: %s", await run_in_threadpool(run_retention))
    task = asyncio.create_task(_retention_loop())
    yield
    task.cancel()


app = FastAPI(
    title="AI Sentinel API",
    version="0.1.0",
    description="Açıklanabilir Çok Modlu Yapay İçerik Tespit ve Doğrulama Platformu — BİL493 prototipi",
    lifespan=lifespan,
)


@app.exception_handler(SentinelError)
async def sentinel_error_handler(_request: Request, exc: SentinelError):
    return JSONResponse({"detail": exc.message}, status_code=exc.status_code)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(_request: Request, exc: RequestValidationError):
    errs = exc.errors()
    field = ".".join(str(p) for p in errs[0]["loc"][1:]) if errs else ""
    return JSONResponse({"detail": f"İstek biçimi geçersiz: {field or 'gövde'} alanı eksik veya hatalı."}, status_code=422)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "same-origin")
    if request.url.path.startswith("/api/"):
        response.headers.setdefault("Cache-Control", "no-store")  # kişisel sonuçlar önbelleğe alınmaz
    return response


app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["Content-Type"],
)

app.include_router(auth.router)
app.include_router(analyze.router)
app.include_router(member.router)
app.include_router(system.router)

# Derlenmiş React arayüzü varsa aynı adresten sunulur (tek komutla demo)
if settings.frontend_dist.exists():
    app.mount("/", StaticFiles(directory=settings.frontend_dist, html=True), name="frontend")
