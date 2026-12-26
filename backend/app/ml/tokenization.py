"""
Token sayma ve PDF metnini 512 token sınırına göre parçalama (FR-01, FR-31).

İki uygulama vardır:
- HFTokenCounter: BERTurk'ün kendi tokenizer'ı (doğru sayım). Metin modeli
  BERTurk ise onun tokenizer'ı kullanılır; TF-IDF baseline çalışıyorsa da
  BERTurk tokenizer'ı ayrıca yüklenmeye çalışılır.
- ApproxTokenCounter: transformers kurulu değilse / tokenizer indirilemezse
  kullanılan kaba yaklaşım. /api/health bu durumu gösterir.
"""
from __future__ import annotations

import math
import re

WORD_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


class HFTokenCounter:
    kind = "hf"

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.name = getattr(tokenizer, "name_or_path", "tokenizer")

    def count_tokens(self, text: str, special: bool = True) -> int:
        return len(self.tokenizer(text, add_special_tokens=special, truncation=False)["input_ids"])

    def split_chunks(self, text: str, max_tokens: int) -> list[tuple[int, int]]:
        """Metni örtüşmesiz, her biri özel tokenlar dahil <= max_tokens olan parçalara böler.

        Kesim yalnızca sözcük sınırında yapılır (bir sözcüğün alt parçaları ayrılmaz);
        böylece parçanın metni yeniden tokenize edildiğinde aynı tokenlar oluşur.
        Dönen değer (başlangıç, bitiş) karakter aralıklarıdır.
        """
        enc = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, truncation=False)
        offsets = enc["offset_mapping"]
        word_ids = enc.word_ids()
        n = len(offsets)
        budget = max_tokens - 2  # [CLS] ve [SEP] için yer
        chunks: list[tuple[int, int]] = []
        start = 0
        while start < n:
            end = min(start + budget, n)
            if end < n:
                # Sözcüğü ortadan bölmemek için geri çekil
                while end > start + 1 and word_ids[end] is not None and word_ids[end] == word_ids[end - 1]:
                    end -= 1
            cs, ce = offsets[start][0], offsets[end - 1][1]
            if ce > cs:
                chunks.append((int(cs), int(ce)))
            start = end
        return chunks


class ApproxTokenCounter:
    """Yaklaşık sayım: her sözcük ~ ceil(uzunluk/5) parça, her noktalama 1 token."""

    kind = "approx"
    name = "yaklasik-sayim"

    @staticmethod
    def _word_tokens(w: str) -> int:
        return 1 if not w[0].isalnum() else max(1, math.ceil(len(w) / 5))

    def count_tokens(self, text: str, special: bool = True) -> int:
        n = sum(self._word_tokens(m.group()) for m in WORD_RE.finditer(text))
        return n + (2 if special else 0)

    def split_chunks(self, text: str, max_tokens: int) -> list[tuple[int, int]]:
        budget = max_tokens - 2
        chunks, cur_start, cur_end, used = [], None, None, 0
        for m in WORD_RE.finditer(text):
            t = self._word_tokens(m.group())
            if cur_start is not None and used + t > budget:
                chunks.append((cur_start, cur_end))
                cur_start, used = None, 0
            if cur_start is None:
                cur_start = m.start()
            cur_end = m.end()
            used += t
        if cur_start is not None:
            chunks.append((cur_start, cur_end))
        return chunks


def load_token_counter(preferred_tokenizer=None, base_name: str | None = None):
    """Önce verilen tokenizer'ı, yoksa BERTurk tokenizer'ını, o da olmazsa yaklaşık sayımı döndürür."""
    if preferred_tokenizer is not None:
        return HFTokenCounter(preferred_tokenizer)
    if base_name:
        try:
            from transformers import AutoTokenizer

            return HFTokenCounter(AutoTokenizer.from_pretrained(base_name))
        except Exception:  # transformers yok veya internet yok
            pass
    return ApproxTokenCounter()
