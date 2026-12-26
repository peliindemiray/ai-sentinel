"""FastAPI bağımlılıkları: model kayıt defteri ve oturumdaki kullanıcı."""
from __future__ import annotations

from datetime import datetime, timezone

from fastapi import Depends, Request

from ..config import settings
from ..database import iso
from ..errors import GirdiHatasi, YetkisizErisim
from ..ml.registry import ModelRegistry
from ..services import auth_service


def get_registry(request: Request) -> ModelRegistry:
    return request.app.state.registry


def current_user_optional(request: Request) -> dict | None:
    """Misafir için None döner; analiz uç noktaları misafire de açıktır (FR-11)."""
    return auth_service.user_from_token(request.cookies.get(settings.cookie_name))


def current_user(user: dict | None = Depends(current_user_optional)) -> dict:
    """Üyeye özgü uç noktalar (FR-21): giriş yoksa 401."""
    if user is None:
        raise YetkisizErisim("Bu işlev için giriş yapmalısınız.")
    return user


def normalize_datetime(value: str | None) -> str | None:
    """Tarayıcının gönderdiği ISO-8601 zamanı veritabanındaki biçime çevirir."""
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        raise GirdiHatasi("Tarih biçimi geçersiz (ISO-8601 bekleniyor).")
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return iso(dt)
