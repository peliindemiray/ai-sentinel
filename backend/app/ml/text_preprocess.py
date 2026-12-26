"""Türkçe metin ön işleme yardımcıları (backend ve eğitim scriptleri ortak kullanır)."""
from __future__ import annotations


def turkish_lower(text: str) -> str:
    """Türkçeye uygun küçük harf dönüşümü.

    Python'un str.lower() fonksiyonu 'I' harfini 'i'ye, 'İ' harfini iki karakterlik
    'i̇'ye çevirir; bu Türkçede yanlıştır. Önce I->ı ve İ->i yapılır. Dönüşüm
    karakter sayısını korur, böylece açıklamadaki konumlar özgün metinle eşleşir.
    """
    return text.replace("I", "ı").replace("İ", "i").lower()
