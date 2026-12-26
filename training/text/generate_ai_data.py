"""
Gerçek yapay zekâ örnekleriyle Türkçe veri seti üretir (Ollama, yerel ve ücretsiz).

Girdi : Öykü'nün veri setindeki GERÇEK insan metinleri (label = human satırları; PDF'lerden
        satır satır çıkarılmış Türkçe akademik metin). Mevcut "ai"/"hybrid" satırları yer
        tutucu olduğu için KULLANILMAZ.
Adımlar
  1. Aynı PDF'in satırları sırasıyla birleştirilir (satır sonu tireleri düzeltilir) ve
     80–180 sözcüklük pasajlara bölünür. Kaynakça, tablo, başlık ve İngilizce pasajlar ayıklanır.
  2. Her pasaj için üç örnek oluşur:
       human  -> pasajın özgün hâli                                   (ai_ratio = 0)
       ai     -> pasajın TAMAMI modelle yeniden yazılır               (ai_ratio = 1)
       hybrid -> ardışık cümlelerin ~%35–60'ı yeniden yazılır, gerisi özgün kalır
                 (ai_ratio = yeniden yazılan sözcük / toplam sözcük)
  3. Her satır üretildiği anda CSV'ye eklenir. Script yarıda kesilirse aynı komutla
     tekrar çalıştırıldığında kaldığı yerden devam eder.

Kullanım (Ollama açıkken; proje kökünde, .venv etkin):
    ollama pull gemma3:4b
    python training\\text\\generate_ai_data.py --input "C:\\...\\dataset.csv" --model gemma3:4b --max-passages 300
    # Önce pasajları görmek için (Ollama gerekmez):
    python training\\text\\generate_ai_data.py --input "C:\\...\\dataset.csv" --dry-run
    # Üretici çeşitliliği için birden fazla model (pasajlar arasında sırayla kullanılır):
    --model gemma3:4b,qwen3:4b,gemini:gemini-flash-latest

Çıktı: training/data/generated/all_articles.csv (prepare_dataset.py'nin doğrudan okuduğu biçim)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402

import pandas as pd  # noqa: E402
from collections import Counter  # noqa: E402

from app.ml.lang import LanguageChecker  # noqa: E402
from app.ml.text_preprocess import turkish_lower  # noqa: E402

FIELDS = ["sample_id", "source_id", "text", "label", "ai_ratio", "generator", "model_version",
          "domain", "language", "prompt_version", "source", "split"]
PROMPT_VERSION = "v2.3"  # v2.3: PDF çıkarım hatası onarımı + temizlik filtresi
PROMPT_VERSION_CUMLE = "v2.4-cumle"  # her cümle ayrı istekle yeniden yazılır (Öykü'nün yöntemine benzer)
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-ZÇĞİÖŞÜ0-9\"“(])")
YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
FOREIGN_SCRIPT = re.compile(r"[\u0400-\u04FF\u0590-\u06FF\u3040-\u30FF\u3400-\u9FFF\uAC00-\uD7AF]")  # Kiril, Arap, Çince...
CITATION = re.compile(r"\([^()]{0,80}?\b(?:19|20)\d{2}[^()]{0,40}\)")  # (Yazar, 2020) biçimli atıf
REF_HEAD = re.compile(r"^\s*(KAYNAKÇA|KAYNAKLAR|Kaynakça|Kaynaklar|REFERENCES|References|EXTENDED ABSTRACT|Extended Abstract)\b")

SYSTEM = "Sen Türkçe akademik metinleri yeniden yazan bir yardımcısın. Yalnızca istenen metni üretirsin."
PROMPT_FULL = (
    "Aşağıdaki Türkçe akademik metni, anlamını ve içerdiği bilgileri koruyarak tamamen kendi cümlelerinle "
    "yeniden yaz. Uzunluğu yaklaşık aynı olsun. Metindeki kaynak göstermelerini olduğu gibi bırak; metinde "
    "OLMAYAN hiçbir kaynak, yazar adı, yıl veya yeni bilgi EKLEME. "
    "Yalnızca yeniden yazılmış metni ver; başlık, açıklama, tırnak veya giriş cümlesi ekleme.\n\nMetin:\n{text}"
)
PROMPT_PART = (
    "Aşağıdaki Türkçe cümleleri, anlamını koruyarak kendi ifadelerinle yeniden yaz. Cümle sayısı ve uzunluk "
    "yaklaşık aynı kalsın. Metinde OLMAYAN hiçbir kaynak, yazar adı, yıl veya yeni bilgi EKLEME. "
    "Yalnızca yeniden yazılmış cümleleri ver; açıklama veya giriş cümlesi ekleme.\n\nCümleler:\n{text}"
)
PROMPT_ONE = (
    "Aşağıdaki Türkçe cümleyi, anlamını koruyarak farklı kelimeler ve farklı bir cümle yapısıyla yeniden yaz. "
    "Metindeki sayıları ve kaynak göstermelerini aynen koru; metinde OLMAYAN kaynak, yazar adı, yıl veya yeni bilgi "
    "EKLEME. Yalnızca yeniden yazılmış cümleyi ver; açıklama veya giriş cümlesi ekleme.\n\nCümle:\n{text}"
)


# ------------------------------------------------------------------ kendi metinlerimiz (klasör)
def read_txt(path: Path) -> list[str]:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp1254", "latin-1"):  # cp1254: Windows Türkçe kodlaması
        try:
            return raw.decode(enc).splitlines()
        except UnicodeDecodeError:
            continue
    return []


def read_pdf(path: Path) -> list[str]:
    try:
        import pymupdf as fitz
    except ImportError:
        import fitz  # type: ignore
    lines = []
    with fitz.open(path) as doc:
        for page in doc:
            lines += page.get_text("text").splitlines()
    return lines


def load_folder(folder: Path) -> pd.DataFrame:
    """Klasördeki her .txt / .pdf dosyası ayrı bir kaynak belge sayılır (bölmede aynı kümeye düşer)."""
    rows = []
    for f in sorted(folder.rglob("*")):
        ext = f.suffix.lower()
        if ext not in (".txt", ".pdf") or f.stem.upper().startswith(("BENIOKU", "README")):
            continue
        try:
            lines = read_txt(f) if ext == ".txt" else read_pdf(f)
        except Exception as exc:
            print(f"  ! {f.name} okunamadı: {exc}")
            continue
        rows += [{"text": ln, "label": "human", "source": f.name} for ln in lines if ln.strip()]
        print(f"  + {f.name}: {sum(bool(l.strip()) for l in lines)} satır")
    return pd.DataFrame(rows, columns=["text", "label", "source"])


# ------------------------------------------------------------------ pasaj oluşturma
def join_lines(lines: list[str]) -> str:
    """PDF satırlarını birleştirir; satır sonundaki heceleme tirelerini kaldırır (ka- + dar -> kadar)."""
    out = ""
    for ln in lines:
        ln = ln.strip()
        if not ln:
            continue
        if out.endswith("-") and len(out) > 1 and out[-2].isalpha() and ln[:1].islower():
            out = out[:-1] + ln
        else:
            out = (out + " " + ln) if out else ln
    return re.sub(r"\s+", " ", out)


WORD = re.compile(r"[A-Za-zÇĞİÖŞÜçğıöşüÂâÎîÛû]+")
TRAIL = ".,;:!?)”\"'’"


def build_vocab(texts) -> Counter:
    return Counter(turkish_lower(w) for t in texts for w in WORD.findall(t))


def repair_split_words(text: str, vocab: Counter) -> str:
    """PDF'ten çıkarırken bölünmüş sözcükleri birleştirir ("çalışm alar" -> "çalışmalar", "Y azarların" -> "Yazarların").

    Neden önemli? Bu hatalar yalnız insan metninde olur; yapay zekâ yeniden yazımı temizdir. Onarılmazsa
    model "yazım bozukluğu = insan" gibi yanlış bir kestirme öğrenir ve temiz yazılmış insan metnini AI sanar.
    Kural: birleşik hâl derlemde, parçaların seyrek olanından en az 3 kat daha sık geçiyorsa birleştir
    ("Tür kçe" -> "Türkçe"; "bir çok" gibi iki yaygın sözcük birleştirilmez).
    """
    toks = text.split(" ")
    out, i = [], 0
    suffixes = {"ni", "nı", "nu", "nü", "nin", "nın", "nun", "nün", "yi", "yı", "yu", "yü",
                "e", "a", "ye", "ya", "i", "ı", "u", "ü"}  # tek başına sözcük olamayan ek parçaları
    stop = {"ile", "ve", "bir", "bu", "şu", "de", "da", "ki", "mi", "mı", "ne", "ya"}
    while i < len(toks):
        a = toks[i]
        if i + 1 < len(toks):
            b = toks[i + 1]
            core = b.rstrip(TRAIL)
            if a.isalpha() and core.isalpha() and core[:1].islower():
                merged = turkish_lower(a + core)
                rarer = min(vocab[turkish_lower(a)], vocab[turkish_lower(core)])
                suffix_split = core in suffixes and len(a) >= 3 and a[-1].islower() and turkish_lower(a) not in stop
                if vocab[merged] >= max(2, 3 * rarer) or suffix_split:
                    out.append(a + b)
                    i += 2
                    continue
        out.append(a)
        i += 1
    return " ".join(out)


def looks_like_prose(p: str) -> bool:
    words = p.split()
    n = len(words)
    if n == 0:
        return False
    letters = [c for c in p if c.isalpha()]
    upper = sum(c.isupper() for c in letters) / max(1, len(letters))
    digits = sum(c.isdigit() for c in p) / max(1, len(p))
    years = len(YEAR.findall(p)) / n
    fragments = sum(1 for t in words if len(t) == 1 and t.isalpha() and t.lower() not in ("o", "e", "a"))
    broken_flow = len(re.findall(r"[.!?]\s+[a-zçğıöşü]", p))  # iki sütunlu sayfada karışan satırlar
    return (upper < 0.25 and digits < 0.08 and years < 0.05 and fragments <= 1 and broken_flow <= 1
            and "http" not in p and "doi" not in p.lower() and "@" not in p)


def build_passages(df: pd.DataFrame, min_w: int, max_w: int, lang: LanguageChecker) -> list[dict]:
    human = df[df["label"].str.lower().isin(["human", "original_article"])]
    vocab = build_vocab(human["text"].astype(str))
    passages = []
    for doc_idx, (src, g) in enumerate(human.groupby("source", sort=False)):
        lines = g["text"].astype(str).tolist()
        # Kaynakça / İngilizce geniş özet başladıysa belgenin geri kalanı atlanır
        cut = next((i for i, ln in enumerate(lines) if REF_HEAD.match(ln)), len(lines))
        sents = SENT_SPLIT.split(repair_split_words(join_lines(lines[:cut]), vocab))
        buf: list[str] = []
        for s in sents:
            s = s.strip()
            if not s:
                continue
            if buf and len(" ".join(buf + [s]).split()) > max_w:
                passages.append({"source": src, "doc": doc_idx, "sents": buf})
                buf = []
            buf.append(s)
            if len(" ".join(buf).split()) >= min_w:
                passages.append({"source": src, "doc": doc_idx, "sents": buf})
                buf = []
    kept = []
    for p in passages:
        text = " ".join(p["sents"])
        n = len(text.split())
        if not (min_w * 0.8 <= n <= max_w) or not looks_like_prose(text):
            continue
        ok, _, _ = lang.is_turkish(text, 0.90)
        if ok:
            p["text"] = text
            kept.append(p)
    return kept


def pick_balanced(passages: list[dict], k: int, rng: random.Random) -> list[dict]:
    """Her belgeden eşit sayıda pasaj seç (bütün PDF'ler temsil edilsin)."""
    by_doc: dict[int, list[dict]] = {}
    for p in passages:
        by_doc.setdefault(p["doc"], []).append(p)
    for lst in by_doc.values():
        rng.shuffle(lst)
    out, i = [], 0
    while len(out) < k and any(by_doc.values()):
        for d in list(by_doc):
            if by_doc[d]:
                out.append(by_doc[d].pop())
                if len(out) >= k:
                    break
        i += 1
    return out


# ------------------------------------------------------------------ Ollama
class Ollama:
    """Yerel modeller (Ollama). Ücretsiz; ekran kartında çalışır."""

    def __init__(self, url: str, temperature: float):
        self.url = url.rstrip("/")
        self.temperature = temperature
        self.no_think_ok: dict[str, bool] = {}

    def models(self) -> list[str]:
        with urllib.request.urlopen(self.url + "/api/tags", timeout=10) as r:
            return [m["name"] for m in json.loads(r.read())["models"]]

    def _post(self, model: str, prompt: str, temperature: float, think_off: bool) -> str:
        payload = {
            "model": model, "system": SYSTEM, "prompt": prompt, "stream": False,
            "options": {"temperature": temperature, "num_predict": 700},
        }
        if think_off:
            payload["think"] = False  # Qwen3 gibi "düşünen" modellerde gereksiz akıl yürütmeyi kapat (hız)
        if "qwen3" in model.lower() and "instruct" not in model.lower():
            payload["prompt"] = prompt + "\n/no_think"  # eski Ollama sürümleri "think" alanını yok sayar
        req = urllib.request.Request(self.url + "/api/generate", data=json.dumps(payload).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.loads(r.read())["response"]

    def generate(self, model: str, prompt: str, temperature: float | None = None) -> str:
        temp = self.temperature if temperature is None else temperature
        if self.no_think_ok.get(model, True):
            try:
                return self._post(model, prompt, temp, think_off=True)
            except urllib.error.HTTPError as exc:
                if exc.code != 400:
                    raise
                self.no_think_ok[model] = False  # model "think" seçeneğini desteklemiyor
        return self._post(model, prompt, temp, think_off=False)


class ModelKullanilamaz(Exception):
    """Bulut modelinin günlük ücretsiz kotası bitti ya da model artık sunulmuyor."""


class Gemini:
    """Google Gemini API (bulut). Ücretsiz katman yeterli; ekran kartı kullanmaz.

    Anahtar: GEMINI_API_KEY ortam değişkeni veya training/gemini_api_key.txt dosyası
    (aistudio.google.com > Get API key). Anahtarı kimseyle paylaşmayın, sohbete yapıştırmayın.
    """

    BASE = "https://generativelanguage.googleapis.com/v1beta"

    def __init__(self, temperature: float):
        self.temperature = temperature
        folder = Path(__file__).resolve().parents[1]
        key = os.environ.get("GEMINI_API_KEY", "").strip()
        # Windows uzantilari gizlediginde dosya "gemini_api_key.txt.txt" olarak kaydedilebiliyor
        for name in ("gemini_api_key.txt", "gemini_api_key.txt.txt", "gemini_api_key"):
            key_file = folder / name
            if key or not key_file.is_file():
                continue
            raw = key_file.read_text(encoding="utf-8-sig", errors="ignore")
            lines = [ln.strip().strip('"\'') for ln in raw.splitlines() if ln.strip()]
            key = lines[0] if lines else ""
        if not key:
            sys.exit("HATA: Gemini anahtarı yok. aistudio.google.com'dan anahtar alıp training\\gemini_api_key.txt "
                     "dosyasına yapıştırın (dosyada yalnız anahtar olsun).")
        self.key = key

    def _req(self, path: str, body: dict | None = None):
        req = urllib.request.Request(self.BASE + path, method="POST" if body is not None else "GET",
                                     data=json.dumps(body).encode("utf-8") if body is not None else None,
                                     headers={"Content-Type": "application/json", "x-goog-api-key": self.key})
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(r.read())

    def resolve(self, wanted: str) -> str:
        """İstenen model yoksa erişilebilir bir 'flash' modeli seçer (model adları zamanla değişiyor)."""
        try:
            data = self._req("/models?pageSize=200")
        except urllib.error.HTTPError as exc:
            sys.exit(f"HATA: Gemini anahtarı reddedildi veya erişilemedi (HTTP {exc.code}). Anahtarı kontrol edin.")
        names = [m["name"].split("/", 1)[1] for m in data.get("models", [])
                 if "generateContent" in m.get("supportedGenerationMethods", [])]
        skip = ("image", "tts", "live", "embedding", "transcribe", "robotics", "research", "banana", "lyria", "audio")
        text_models = [n for n in names if not any(k in n for k in skip)]
        flash = [n for n in text_models if "flash" in n] or text_models
        if not flash and wanted not in names:
            sys.exit(f"HATA: '{wanted}' bulunamadı. Erişilebilir modeller: {names}")
        # Günlük kota model başına ayrı: biri dolunca sıradaki 'flash' modeline geçilir
        self.candidates = ([wanted] if wanted in names else []) + [n for n in flash if n != wanted]
        self.exhausted: set[str] = set()
        if wanted not in names:
            print(f"  Not: Gemini'de '{wanted}' yok; '{flash[0]}' kullanılacak. (Seçenekler: {flash[:6]})")
        return self.candidates[0]

    def next_model(self, current: str) -> str | None:
        self.exhausted.add(current)
        return next((n for n in self.candidates if n not in self.exhausted), None)

    def generate(self, model: str, prompt: str, temperature: float | None = None) -> str:
        body = {
            "systemInstruction": {"parts": [{"text": SYSTEM}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": self.temperature if temperature is None else temperature,
                                 "maxOutputTokens": 4096},
        }
        last = None
        for wait in (0, 15, 30, 60):  # ücretsiz katmanda dakika sınırı aşılırsa (HTTP 429) bekle
            if wait:
                print(f"    Gemini hız sınırı; {wait} sn bekleniyor...")
                time.sleep(wait)
            try:
                data = self._req(f"/models/{model}:generateContent", body)
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "ignore") if exc.code in (404, 429) else ""
                if exc.code == 404 or (exc.code == 429 and ("PerDay" in detail or "per day" in detail.lower())):
                    raise ModelKullanilamaz(model) from None
                if exc.code in (429, 500, 503):
                    last = exc.code
                    continue
                raise
            parts = (data.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
            return "".join(p.get("text", "") for p in parts if not p.get("thought"))
        if last == 429:  # bekleyince de açılmadıysa kota dolmuştur: bu modeli bırak, sıradakine geç
            raise ModelKullanilamaz(model)
        raise TimeoutError("Gemini sunucusu yanıt vermiyor.")


def make_generators(spec: str, ollama_url: str, temperature: float) -> list[tuple[str, object, str]]:
    """'gemma3:4b,qwen3:4b,gemini:gemini-flash-latest' -> [(etiket, istemci, model)]"""
    out, ollama, gemini = [], None, None
    for item in [m.strip() for m in spec.split(",") if m.strip()]:
        if item.startswith("gemini:"):
            gemini = gemini or Gemini(temperature)
            model = gemini.resolve(item.split(":", 1)[1])
            out.append((f"gemini:{model}", gemini, model))
        else:
            model = item.split(":", 1)[1] if item.startswith("ollama:") else item
            ollama = ollama or Ollama(ollama_url, temperature)
            out.append((f"ollama:{model}", ollama, model))
    if ollama is not None:
        try:
            available = ollama.models()
        except Exception:
            sys.exit("HATA: Ollama'ya bağlanılamadı. Ollama uygulamasını açın (veya 'ollama serve') ve tekrar deneyin.")
        missing = [m for (_, c, m) in out if c is ollama and m not in available and m + ":latest" not in available]
        if missing:
            sys.exit(f"HATA: Ollama'da şu modeller yok: {missing}\nKurulu modeller: {available}\n"
                     f"İndirmek için:  ollama pull {missing[0]}")
    return out


def strip_think(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    if "</think>" in text:  # açılış etiketi olmadan gelen akıl yürütme ("Okay, let me ... </think> metin")
        text = text.rsplit("</think>", 1)[1]
    return re.sub(r"<think>.*", "", text, flags=re.S)  # düşünme bitmeden kesilmişse çıktı yok sayılır


def clean_output(text: str) -> str:
    text = strip_think(text)
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    # "İşte yeniden yazılmış metin:" gibi giriş satırlarını at
    while lines and re.match(r"^(işte|tabii|elbette|yeniden yazılmış|here is|sure)\b", lines[0], re.I) and lines[0].endswith(":"):
        lines.pop(0)
    text = " ".join(lines)
    text = re.sub(r"^\*\*.*?\*\*\s*", "", text)  # kalın başlık
    return re.sub(r"\s+", " ", text).strip().strip('"“”').strip()


def rejection_reason(src: str, out: str, lang: LanguageChecker, check_lang: bool = True,
                     check_ratio: bool = True) -> str:
    """Çıktı kabul edilebilirse boş metin, değilse ret nedeni döndürür."""
    if not out:
        return "boş çıktı"
    if out == src:
        return "metin değişmemiş"
    ratio = len(out.split()) / max(1, len(src.split()))
    if check_ratio and not 0.5 <= ratio <= 1.8:
        return f"uzunluk oranı {ratio:.2f}"
    # PDF çıkarımı sayıları bölebiliyor ("20 23"); modelin bunu "2023" diye birleştirmesi uydurma sayılmaz
    src = src + " " + re.sub(r"(?<=\d) (?=\d)", "", src)
    # Model metinde olmayan kaynak/yıl uydurduysa reddet: aksi hâlde dedektör "uydurma atıf = AI"
    # gibi yapay bir ipucu öğrenir.
    new_years = set(YEAR.findall(out)) - set(YEAR.findall(src))
    if new_years:
        return f"metinde olmayan yıl {sorted(new_years)}"
    # Yeni (uydurma) atıf eklenmiş mi? Pasaj yarım bir atıfla bitiyorsa ("(Sertöz ve Mete 2005, ...")
    # modelin parantezi kapatması uydurma sayılmaz.
    open_parens = max(0, src.count("(") - src.count(")"))
    if len(CITATION.findall(out)) > len(CITATION.findall(src)) + open_parens:
        return "uydurma atıf"
    # Kaynakta olmayan çok basamaklı/ondalıklı sayı = uydurulmuş ya da bozulmuş veri ("%25,,8", "2 T21", "s. 27")
    def nums(s: str) -> set[str]:
        return {n.replace(",", ".") for n in NUMBER.findall(s)}
    new_nums = {n for n in nums(out) - nums(src) if len(n.replace(".", "")) >= 2}
    if new_nums:
        return f"metinde olmayan sayı {sorted(new_nums)[:3]}"
    if FOREIGN_SCRIPT.search(out) and not FOREIGN_SCRIPT.search(src):
        return "yabancı alfabe karakteri"
    ok, top, prob = lang.is_turkish(out, 0.80) if check_lang else (True, "tr", 1.0)
    if not ok:
        return f"dil kontrolü: {top} {prob:.2f}"
    return ""


def valid_rewrite(src: str, out: str, lang: LanguageChecker) -> bool:
    return not rejection_reason(src, out, lang)


def _norm(s: str) -> str:
    return re.sub(r"[\W_]+", "", turkish_lower(s))


def parse_one(raw: str, original: str) -> tuple[str, str]:
    """Tek cümlelik yeniden yazımı denetler: boş, aynen kopya ya da boyu çok farklı çıktıyı reddeder."""
    out = clean_output(raw)
    if not out:
        return "", "boş çıktı"
    if _norm(out) == _norm(original):
        return "", "cümle değiştirilmemiş"
    n = len(original.split())
    r = len(out.split()) / max(1, n)
    if not 0.4 <= r <= (3.0 if n < 8 else 2.5):  # kısa cümle yeniden yazılınca doğal olarak uzar
        return "", f"cümle uzunluk oranı {r:.1f}"
    return out, ""


def rewrite(client, model: str, prompt: str, src: str, lang: LanguageChecker, parse=None) -> str | None:
    for attempt, temp in enumerate((None, 0.5, 0.3)):
        t0 = time.time()
        try:
            raw = client.generate(model, prompt, temp)
        except (urllib.error.URLError, TimeoutError, KeyError, IndexError, json.JSONDecodeError) as exc:
            print(f"    ! {model} hatası ({exc}); tekrar deneniyor...")
            time.sleep(3)
            continue
        out, why = parse(raw) if parse else (clean_output(raw), "")
        # Tek cümlede dil tahmini güvenilmez; cümle modunda dil, birleştirilmiş paragrafta denetlenir
        # Tek cümlede dil tahmini ve paragraf uzunluk kuralı uygun değil; ikisi birleşik paragrafta denetlenir
        reason = why or rejection_reason(src, out, lang, check_lang=parse is None, check_ratio=parse is None)
        if not reason:
            return out
        shown = out or clean_output(raw)
        print(f"    - {model} çıktısı reddedildi ({reason}, {time.time() - t0:.0f} sn): {shown[:90]!r}")
    return None


def drop_invalid(path: Path, prev: pd.DataFrame, lang: LanguageChecker) -> pd.DataFrame:
    """Önceden üretilmiş AI/hibrit satırlarını güncel kurallarla yeniden denetler. Kuralı ihlal eden satırlar
    ayrı dosyaya taşınır; bu turda (başka denemeyle) yeniden üretilir."""
    src = dict(zip(prev.loc[prev["label"] == "human", "source_id"], prev.loc[prev["label"] == "human", "text"]))
    # Dil kontrolü üretim anında yapıldı; olasılıksal olduğu için burada tekrarlanmaz
    reasons = [rejection_reason(src[r["source_id"]], r["text"], lang, check_lang=False)
               if r["label"] != "human" and r["source_id"] in src else "" for r in prev.to_dict("records")]
    bad = pd.Series([bool(x) for x in reasons], index=prev.index)
    if not bad.any():
        return prev
    rejected = prev[bad].assign(ret_nedeni=[x for x in reasons if x])
    rej_path = path.with_name(path.stem + "_reddedilen.csv")
    rejected.to_csv(rej_path, mode="a", index=False, header=not rej_path.exists(), encoding="utf-8-sig")
    keep = prev[~bad]
    tmp = path.with_suffix(".tmp")
    keep[FIELDS].to_csv(tmp, index=False, encoding="utf-8-sig")
    os.replace(tmp, path)
    print(f"Denetim: {int(bad.sum())} eski satır güncel kurallara uymadı ({rej_path.name} dosyasına taşındı); "
          "yeniden üretilecek.")
    for x in sorted(set(reasons) - {""})[:5]:
        print("   -", x)
    return keep


def read_existing(path: Path) -> pd.DataFrame:
    """Önceki çıktıyı okur. Elektrik/şarj kesilip son satır yarım kaldıysa bozuk satırı atıp dosyayı onarır."""
    def complete(r) -> bool:  # tam yazılmış satırın son alanı her zaman "unspecified"
        return r.get("split") == "unspecified" and bool(r.get("text")) and bool(r.get("prompt_version"))

    try:
        df = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
        if all(complete(r) for r in df.to_dict("records")):
            return df
    except Exception:
        pass
    raw = path.read_bytes().decode("utf-8-sig", errors="ignore")
    rows = []
    try:
        for r in csv.DictReader(raw.splitlines(keepends=True)):
            if None in r or not complete(r):
                break  # yarım satır
            rows.append(r)
    except csv.Error:
        pass
    backup = path.with_name(path.stem + f"_bozuk_{int(time.time())}.csv")
    path.rename(backup)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"Uyarı: çıktı dosyasının sonu bozuktu (ani kapanma). {len(rows)} sağlam satır kurtarıldı; "
          f"özgün dosya {backup.name} olarak saklandı.")
    return pd.DataFrame(rows, columns=FIELDS)


# ------------------------------------------------------------------ ana akış
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=None, help="Öykü'nün dataset.csv dosyası (yalnız human satırları kullanılır)")
    ap.add_argument("--input-dir", default=None, help="Kendi bulduğunuz metinler: .txt veya .pdf dosyalarının olduğu klasör")
    ap.add_argument("--out", default=None, help="Varsayılan: generated/all_articles.csv (cümle yönteminde ek_cumle.csv)")
    ap.add_argument("--yontem", choices=["paragraf", "cumle"], default="paragraf",
                    help="paragraf: paragrafın tamamı tek seferde; cumle: her cümle ayrı ayrı (yapıyı koruyan yeniden yazım)")
    ap.add_argument("--limit", type=int, default=None, help="Seçilen pasajlardan yalnız ilk N tanesini işle")
    ap.add_argument("--model", default="gemma3:4b",
                    help="Virgülle birden fazla üretici: Ollama modeli (gemma3:4b, qwen3:4b) veya gemini:<model>")
    ap.add_argument("--ollama", default="http://localhost:11434")
    ap.add_argument("--max-passages", type=int, default=600)
    ap.add_argument("--min-words", type=int, default=80)
    ap.add_argument("--max-words", type=int, default=180)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true", help="Yalnız pasajları oluştur ve göster; Ollama çağırma")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    lang = LanguageChecker(None)
    if lang.backend == "heuristic":
        print("UYARI: langdetect kurulu değil; dil denetimi kaba yöntemle yapılacak (pip install langdetect).")
    frames = []
    if args.input:
        df = pd.read_csv(args.input, encoding="utf-8-sig", dtype=str, keep_default_na=False)
        if not {"text", "label", "source"} <= set(df.columns):
            sys.exit(f"HATA: CSV'de text, label ve source sütunları olmalı. Bulunan: {list(df.columns)}")
        frames.append(df[["text", "label", "source"]])
    if args.input_dir:
        print(f"Kendi metinleriniz okunuyor: {args.input_dir}")
        frames.append(load_folder(Path(args.input_dir)))
    if not frames:
        sys.exit("HATA: --input (CSV) veya --input-dir (klasör) verilmeli.")
    df = pd.concat(frames, ignore_index=True)

    passages = build_passages(df, args.min_words, args.max_words, lang)
    n_docs = len({p["doc"] for p in passages})
    print(f"{len(passages)} uygun Türkçe pasaj bulundu ({n_docs} belgeden).")
    chosen = pick_balanced(passages, args.max_passages, rng)
    if args.limit:
        chosen = chosen[: args.limit]
    cumle = args.yontem == "cumle"
    ver = PROMPT_VERSION_CUMLE if cumle else PROMPT_VERSION
    if args.out is None:
        args.out = str(common.DATA_DIR / "generated" / ("ek_cumle.csv" if cumle else "all_articles.csv"))
    if cumle:
        print("Yöntem: CÜMLE CÜMLE yeniden yazım (insan satırları all_articles.csv'de; burada yalnız ai/hibrit).")
    print(f"{len(chosen)} pasaj seçildi. Örnek pasaj:\n  {chosen[0]['text'][:400]}...\n")
    if args.dry_run:
        return

    generators = make_generators(args.model, args.ollama, args.temperature)
    print("Üreticiler (paragraflar arasında sırayla):", ", ".join(g[0] for g in generators))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done: set[tuple[str, str]] = set()
    known_ids: dict[str, str] = {}
    if out_path.exists():
        prev = read_existing(out_path)
        if len(prev) and (prev["prompt_version"] == ver).all() and not cumle:
            prev = drop_invalid(out_path, prev, lang)
        if len(prev) and (prev["prompt_version"] != ver).any():
            # Talimat (prompt) değiştiyse eski çıktı karıştırılmaz; yedeklenip baştan başlanır
            backup = out_path.with_name(out_path.stem + f"_eski_{int(time.time())}.csv")
            out_path.rename(backup)
            print(f"Eski talimatla üretilmiş dosya yedeklendi: {backup.name}. Baştan başlanıyor.")
        else:
            done = set(zip(prev["source_id"], prev["label"]))
            hum = prev[prev["label"] == "human"]
            known_ids = dict(zip(hum["text"], hum["source_id"]))
            print(f"Devam ediliyor: {len(done)} satır zaten var.")
    # Kimlik pasaj metninden türetilir: kaynak eklense ya da seçim değişse de devam etme doğru çalışır
    for p in chosen:
        p["id"] = known_ids.get(p["text"]) or "p" + hashlib.sha1(p["text"].encode("utf-8")).hexdigest()[:10]
    new_file = not out_path.exists()
    f = open(out_path, "a", newline="", encoding="utf-8-sig" if new_file else "utf-8")
    writer = csv.DictWriter(f, fieldnames=FIELDS)
    if new_file:
        writer.writeheader()

    def write(p, text, label, ratio, gen):
        writer.writerow({
            "sample_id": str(uuid.uuid4()), "source_id": p["id"], "text": text, "label": label,
            "ai_ratio": round(ratio, 3), "generator": gen[0] if gen else "human",
            "model_version": gen[2] if gen else "original", "domain": "academic", "language": "tr",
            "prompt_version": ver, "source": p["source"], "split": "unspecified",
        })
        f.flush()

    slots: list = list(generators)  # kotası tamamen biten üretici None olur

    def pick(i):
        alive = [g for g in slots if g is not None]
        if not alive:
            return None
        g = slots[(i - 1) % len(slots)]
        return g if g is not None else alive[(i - 1) % len(alive)]

    def produce(i, prompt, src, parse=None):
        """Paragrafın üreticisiyle yazdırır; Gemini kotası biterse başka modele / üreticiye geçer."""
        while True:
            gen = pick(i)
            if gen is None:
                return None, None
            try:
                return rewrite(gen[1], gen[2], prompt, src, lang, parse), gen
            except ModelKullanilamaz:
                k = slots.index(gen)
                nxt = gen[1].next_model(gen[2])
                if nxt:
                    print(f"    Gemini '{gen[2]}' günlük kotası doldu; '{nxt}' modeline geçiliyor.")
                    slots[k] = (f"gemini:{nxt}", gen[1], nxt)
                else:
                    print("    Gemini'nin bugünkü ücretsiz kotası tamamen doldu; "
                          "kalan paragraflar diğer modellerle sürdürülüyor.")
                    slots[k] = None

    def rewrite_each(i, sents: list[str]):
        """Cümleleri tek tek, ayrı isteklerle yeniden yazar. Biri bile başarısızsa (None, None)."""
        new, gen = [], None
        for s in sents:
            out, gen = produce(i, PROMPT_ONE.format(text=s), s, parse=lambda raw, s=s: parse_one(raw, s))
            if not out:
                return None, gen
            new.append(out)
        return new, gen

    def sentence_mode(i, p, made, skipped):
        """Her cümle ayrı ayrı yeniden yazılır (ai); hibritte rastgele, bitişik olmayan cümleler değişir."""
        sents, src = p["sents"], p["text"]
        if len(sents) < 2:
            return made, skipped
        if (p["id"], "ai") not in done:
            new, gen = rewrite_each(i, sents)
            out = " ".join(new) if new else ""
            reason = rejection_reason(src, out, lang) if new else "cümle yazılamadı"
            if not reason:
                write(p, out, "ai", 1.0, gen)
                made += 1
            else:
                print(f"    - paragraf reddedildi ({reason})")
                skipped += 1
        if (p["id"], "hybrid") not in done:
            n = len(sents)
            k = min(n - 1, max(1, round(n * rng.uniform(0.35, 0.6))))
            idx = sorted(rng.sample(range(n), k))
            orig = [sents[j] for j in idx]
            new, gen = rewrite_each(i, orig)
            if new:
                mixed = list(sents)
                for j, s in zip(idx, new):
                    mixed[j] = s
                out = " ".join(mixed)
                if not rejection_reason(src, out, lang):
                    write(p, out, "hybrid", len(" ".join(orig).split()) / len(src.split()), gen)
                    made += 1
                    return made, skipped
            skipped += 1
        return made, skipped

    t0, made, skipped = time.time(), 0, 0
    for i, p in enumerate(chosen, 1):
        if pick(i) is None:
            print("Kullanılabilir üretici kalmadı (Gemini kotası doldu). Yarın tekrar çalıştırın; "
                  "kaldığı yerden devam eder.")
            break
        src = p["text"]
        if cumle:
            made, skipped = sentence_mode(i, p, made, skipped)
            el = time.time() - t0
            print(f"[{i}/{len(chosen)}] {p['id']}  üretilen={made} atlanan={skipped}  "
                  f"geçen={el / 60:.1f} dk  kalan≈{el / i * (len(chosen) - i) / 60:.0f} dk")
            continue
        if (p["id"], "human") not in done:
            write(p, src, "human", 0.0, None)
        if (p["id"], "ai") not in done:
            out, gen = produce(i, PROMPT_FULL.format(text=src), src)
            if out:
                write(p, out, "ai", 1.0, gen)
                made += 1
            else:
                skipped += 1
        sents = p["sents"]
        if (p["id"], "hybrid") not in done and len(sents) >= 2:
            k = min(len(sents) - 1, max(1, round(len(sents) * rng.uniform(0.35, 0.6))))
            start = rng.randint(0, len(sents) - k)
            block = " ".join(sents[start : start + k])
            out, gen = produce(i, PROMPT_PART.format(text=block), block)
            if out:
                mixed = " ".join(sents[:start] + [out] + sents[start + k :])
                write(p, mixed, "hybrid", len(block.split()) / len(src.split()), gen)
                made += 1
            else:
                skipped += 1
        el = time.time() - t0
        eta = el / i * (len(chosen) - i)
        print(f"[{i}/{len(chosen)}] {p['id']}  üretilen={made} atlanan={skipped}  "
              f"geçen={el / 60:.1f} dk  kalan≈{eta / 60:.0f} dk")
    f.close()
    print(f"\nBitti. Çıktı: {out_path.resolve()}")
    print("Sonraki adım:  python training\\text\\prepare_dataset.py --input \"" + str(out_path) + "\"")


if __name__ == "__main__":
    main()
