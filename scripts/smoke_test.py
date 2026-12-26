"""
Uçtan uca kabul (smoke) testi — çalışan sunucuya karşı gerçek HTTP istekleri gönderir.
Yalnız Python standart kütüphanesi kullanır. Sonuçlar gereksinim kimlikleriyle
(FR/NFR) eşleştirilmiş bir tablo olarak yazdırılır ve test kanıtı olarak
scripts/smoke_test_sonuc.md dosyasına kaydedilir (rapordaki test bölümü için).

Kullanım (sunucu açıkken, ayrı terminalde):
    python scripts/smoke_test.py
    python scripts/smoke_test.py --perf 100        # NFR-01: 100 metin isteğinin süresi
"""
from __future__ import annotations

import argparse
import http.cookiejar
import io
import json
import os
import random
import statistics
import string
import sys
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "backend" / "samples"

TR_TEXT = (
    "Belediye, şehir merkezindeki tarihi çarşının restorasyonu için hazırlanan projeyi kamuoyuyla paylaştı. "
    "Proje kapsamında dükkânların cepheleri özgün malzemelerle yenilenecek, dar sokaklardaki altyapı "
    "çalışmaları ise esnafın mağdur olmaması için gece saatlerinde yapılacak. Çarşı esnafı, çalışmaların "
    "bayramdan önce tamamlanmasını istediklerini ve ziyaretçi sayısının artmasını beklediklerini söyledi."
)
EN_TEXT = (
    "The municipality shared the restoration project for the historic bazaar with the public. Shop facades "
    "will be renovated with original materials and infrastructure work will be carried out at night."
)


class Client:
    def __init__(self, base: str):
        self.base = base.rstrip("/")
        self.jar = http.cookiejar.CookieJar()
        self.opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(self.jar))

    def req(self, method: str, path: str, json_body=None, files=None, raw=False):
        headers, data = {}, None
        if json_body is not None:
            data = json.dumps(json_body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if files:
            boundary = uuid.uuid4().hex
            buf = io.BytesIO()
            for field, (fname, content, ctype) in files.items():
                buf.write(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{field}\"; filename=\"{fname}\"\r\n"
                          f"Content-Type: {ctype}\r\n\r\n".encode())
                buf.write(content)
                buf.write(b"\r\n")
            buf.write(f"--{boundary}--\r\n".encode())
            data = buf.getvalue()
            headers["Content-Type"] = f"multipart/form-data; boundary={boundary}"
        r = urllib.request.Request(self.base + path, data=data, method=method, headers=headers)
        t0 = time.perf_counter()
        try:
            with self.opener.open(r, timeout=120) as resp:
                body = resp.read()
                status = resp.status
        except urllib.error.HTTPError as e:
            body, status = e.read(), e.code
        dt = time.perf_counter() - t0
        if raw:
            return status, body, dt
        try:
            return status, (json.loads(body) if body else None), dt
        except json.JSONDecodeError:
            return status, body, dt


RESULTS: list[tuple[str, str, bool, str]] = []


def check(req_id: str, name: str, cond: bool, info: str = ""):
    RESULTS.append((req_id, name, bool(cond), info))
    print(f"[{'PASS' if cond else 'FAIL'}] {req_id:<12} {name}  {info}")


def first_sample(tur: str, ext: tuple[str, ...]) -> Path | None:
    man = SAMPLES / "manifest.json"
    if man.exists():
        for item in json.loads(man.read_text(encoding="utf-8")):
            if item["tur"] == tur and item["dosya"].lower().endswith(ext):
                return SAMPLES / item["dosya"]
    return None


def make_png(w=256, h=256) -> bytes:
    """Bağımlılıksız basit PNG (Pillow gerekmez)."""
    import struct
    import zlib

    raw = b"".join(b"\x00" + b"".join(bytes((x * 255 // w, y * 255 // h, 128)) for x in range(w)) for y in range(h))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)

    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--image", default=None)
    ap.add_argument("--pdf", default=None)
    ap.add_argument("--perf", type=int, default=0, help="NFR-01/02 için N tekrar")
    args = ap.parse_args()

    c = Client(args.base)
    st, durum, _ = c.req("GET", "/api/durum")
    if st != 200:
        sys.exit(f"Sunucuya ulaşılamadı ({args.base}). Önce 'python run.py' ile başlatın.")
    text_ok = durum["metin_modeli"]["yuklu"]
    img_ok = durum["gorsel_modeli"]["yuklu"]
    print(f"Metin modeli: {durum['metin_modeli'].get('ad')}  Görsel modeli: {durum['gorsel_modeli'].get('ad')}  Cihaz: {durum['cihaz']}\n")

    text = TR_TEXT
    p = first_sample("metin", (".txt",))
    if p:
        text = p.read_text(encoding="utf-8")
    image_path = Path(args.image) if args.image else first_sample("gorsel", (".png", ".jpg", ".jpeg"))
    image_bytes = image_path.read_bytes() if image_path else make_png()
    image_name = image_path.name if image_path else "test.png"
    pdf_path = Path(args.pdf) if args.pdf else first_sample("pdf", (".pdf",))

    # --- Misafir (FR-11, FR-21)
    if text_ok:
        st, r, dt = c.req("POST", "/api/analiz/metin", {"metin": text})
        ok = st == 200 and r["durum"] == "basarili"
        check("FR-01/11", "Misafir metin analizi", ok, f"{st} {dt:.2f}s")
        if ok:
            s = r["bilesenler"][0]["sonuc"]
            check("FR-27", "2 skor (İnsan / Yapay zekâ) [0,1], toplam 1", len(s["skorlar"]) == 2 and abs(sum(s["skorlar"].values()) - 1) < 1e-5
                  and all(0 <= v <= 1 for v in s["skorlar"].values()))
            check("FR-26", "Sınıf = en yüksek skor", s["sinif"] == max(s["skorlar"], key=s["skorlar"].get))
            v = s["aciklama"]["vurgular"]
            check("FR-28", "Açıklama konumları metinle eşleşir", all(0 <= x["baslangic"] < x["bitis"] <= len(text) for x in v), f"{len(v)} vurgu")
            check("NFR-12", "Misafir sonucu kaydedilmez", r["analiz_id"] is None)
    st, r, _ = c.req("POST", "/api/analiz/metin", {"metin": "   "})
    check("FR-20", "Boş metin reddedilir", st in (422, 503))
    if text_ok:
        st, r, _ = c.req("POST", "/api/analiz/metin", {"metin": EN_TEXT})
        check("FR-01", "Türkçe olmayan metin reddedilir", st == 422, str(r and r.get("detail"))[:60])
        st, r, _ = c.req("POST", "/api/analiz/metin", {"metin": "kelime " * 700})
        check("FR-01", "512 token üstü reddedilir", st == 422)
    st, r, _ = c.req("POST", "/api/analiz/gorsel", files={"dosya": ("x.png", b"bozuk dosya", "image/png")})
    check("FR-02/19", "Bozuk/sahte görsel reddedilir", st in (422, 503), str(st))
    st, r, _ = c.req("POST", "/api/analiz/gorsel", files={"dosya": ("x.gif", b"GIF89a" + b"\0" * 50, "image/gif")})
    check("FR-02", "Desteklenmeyen biçim reddedilir", st in (422, 503), str(st))
    st, r, _ = c.req("POST", "/api/analiz/pdf", files={"dosya": ("x.pdf", b"%PDF-1.4 bozuk", "application/pdf")})
    check("FR-03/20", "Bozuk PDF kontrollü reddedilir", st in (422, 503), str(st))
    st, _, _ = c.req("GET", "/api/analizler")
    check("FR-21", "Misafir geçmişe erişemez", st == 401)
    st, _, _ = c.req("GET", "/api/favoriler")
    check("FR-21", "Misafir favorilere erişemez", st == 401)

    # --- Hesap (FR-12, FR-13)
    email = "test_" + "".join(random.choices(string.ascii_lowercase, k=8)) + "@ornek.com"
    st, _, _ = c.req("POST", "/api/auth/kayit", {"e_posta": email, "parola": "parola123"})
    check("FR-12", "Kayıt", st == 201)
    st, _, _ = c.req("POST", "/api/auth/kayit", {"e_posta": email, "parola": "parola123"})
    check("FR-12", "Tekrar eden e-posta reddedilir", st == 409)
    st, _, _ = c.req("POST", "/api/auth/kayit", {"e_posta": "gecersiz", "parola": "parola123"})
    check("FR-12", "Geçersiz e-posta reddedilir", st == 422)
    st, _, _ = c.req("POST", "/api/auth/kayit", {"e_posta": "k" + email, "parola": "kisa"})
    check("FR-12", "Kısa parola reddedilir", st == 422)
    st, _, _ = c.req("POST", "/api/auth/giris", {"e_posta": email, "parola": "yanlis-parola"})
    check("FR-13", "Yanlış parola reddedilir", st == 401)
    st, _, _ = c.req("POST", "/api/auth/giris", {"e_posta": email, "parola": "parola123"})
    check("FR-13", "Giriş", st == 200)
    st, me, _ = c.req("GET", "/api/auth/ben")
    check("FR-13", "Oturum doğrulanır", st == 200 and me["e_posta"] == email)

    # --- Üye analizleri (FR-07, FR-08, FR-15, FR-16, FR-23, FR-09, FR-10)
    ids = {}
    if text_ok:
        for k in ("m1", "m2"):
            st, r, dt = c.req("POST", "/api/analiz/metin", {"metin": text})
            ids[k] = r.get("analiz_id") if st == 200 else None
        check("FR-07", "Üye metin sonucu kaydedilir", ids["m1"] is not None, f"analiz_id={ids['m1']}")
    if img_ok:
        st, r, dt = c.req("POST", "/api/analiz/gorsel", files={"dosya": (image_name, image_bytes, "image/png")})
        ok = st == 200
        check("FR-02/29", "Üye görsel analizi", ok, f"{st} {dt:.2f}s")
        if ok:
            s = r["bilesenler"][0]["sonuc"]
            ids["g1"] = r["analiz_id"]
            check("FR-30", "2 skor, toplam 1", len(s["skorlar"]) == 2 and abs(sum(s["skorlar"].values()) - 1) < 1e-5)
            check("FR-34", "Grad-CAM haritası üretildi", s["aciklama"]["isi_haritasi"].startswith("data:image/"))
    if pdf_path and (text_ok or img_ok):
        st, r, dt = c.req("POST", "/api/analiz/pdf", files={"dosya": (pdf_path.name, pdf_path.read_bytes(), "application/pdf")})
        ok = st == 200
        check("FR-03/31/32", "PDF analizi", ok, f"{st} {dt:.2f}s, {len(r.get('bilesenler', [])) if ok else 0} bileşen")
        if ok:
            check("FR-33", "Bileşenler sayfa ile eşleşir; tek belge skoru yok",
                  all(b["sayfa_no"] for b in r["bilesenler"]) and "skorlar" not in r["ozet"])
            check("FR-24", "Belge durumu geçerli", r["durum"] in ("basarili", "kismi", "basarisiz"), r["durum"])

    st, hist, _ = c.req("GET", "/api/analizler")
    check("FR-08", "Geçmiş listelenir", st == 200 and len(hist) >= len(ids), f"{len(hist) if st == 200 else '-'} kayıt")
    if text_ok:
        st, h2, _ = c.req("GET", "/api/analizler?tur=metin")
        check("FR-23", "Tür filtresi", st == 200 and all(h["tur"] == "metin" for h in h2))
        st, d, _ = c.req("GET", f"/api/analizler/{ids['m1']}")
        check("FR-08", "Detay görüntülenir", st == 200 and d["bilesenler"][0]["icerik"]["metin"] == text.strip())
        c.req("PUT", f"/api/favoriler/{ids['m1']}")
        c.req("PUT", f"/api/favoriler/{ids['m1']}")
        st, favs, _ = c.req("GET", "/api/favoriler")
        check("FR-15/16", "Favori ekleme, mükerrer yok", st == 200 and [f["analiz_id"] for f in favs] == [ids["m1"]])
        c.req("DELETE", f"/api/favoriler/{ids['m1']}")
        st, favs, _ = c.req("GET", "/api/favoriler")
        check("FR-15", "Favoriden çıkarma", st == 200 and favs == [])
        st, cmp, _ = c.req("GET", f"/api/analizler/karsilastir?a={ids['m1']}&b={ids['m2']}")
        check("FR-09", "Aynı tür karşılaştırma", st == 200 and cmp["tur"] == "metin")
        if "g1" in ids:
            st, _, _ = c.req("GET", f"/api/analizler/karsilastir?a={ids['m1']}&b={ids['g1']}")
            check("FR-09", "Farklı tür karşılaştırma reddedilir", st == 422)
        st, pdf, _ = c.req("GET", f"/api/analizler/{ids['m1']}/rapor.pdf", raw=True)
        check("FR-10", "PDF rapor indirilir", st == 200 and pdf[:4] == b"%PDF", f"{len(pdf)} bayt")
    st, acc, _ = c.req("GET", "/api/hesap")
    check("FR-18", "Hesap ayarlarında e-posta", st == 200 and acc["e_posta"] == email)

    # --- Başka kullanıcının kaydına erişim (NFR-03)
    if ids.get("m1"):
        other = Client(args.base)
        e2 = "x" + email
        other.req("POST", "/api/auth/kayit", {"e_posta": e2, "parola": "parola123"})
        other.req("POST", "/api/auth/giris", {"e_posta": e2, "parola": "parola123"})
        codes = [other.req(m, p)[0] for m, p in [("GET", f"/api/analizler/{ids['m1']}"), ("PUT", f"/api/favoriler/{ids['m1']}"),
                                                 ("DELETE", f"/api/analizler/{ids['m1']}"), ("GET", f"/api/analizler/{ids['m1']}/rapor.pdf")]]
        check("NFR-03", "Başka kullanıcının kaydına erişilemez", all(code == 404 for code in codes), str(codes))

    # --- Çıkış (FR-14)
    c.req("POST", "/api/auth/cikis")
    st, _, _ = c.req("GET", "/api/analizler")
    check("FR-14", "Çıkış sonrası korumalı uç nokta kapalı", st == 401)

    # --- Performans (NFR-01 / NFR-02)
    perf_lines = []
    if args.perf and text_ok:
        times = [c.req("POST", "/api/analiz/metin", {"metin": text})[2] for _ in range(args.perf)]
        within = sum(t <= 5 for t in times) / len(times)
        check("NFR-01", f"Metin ≤5 sn oranı ({args.perf} istek)", within >= 0.95, f"%{within * 100:.0f}, medyan {statistics.median(times):.2f}s")
        perf_lines.append(f"Metin: n={len(times)}, medyan={statistics.median(times):.2f}s, max={max(times):.2f}s, ≤5s oranı=%{within * 100:.0f}")
    if args.perf and img_ok:
        times = [c.req("POST", "/api/analiz/gorsel", files={"dosya": (image_name, image_bytes, "image/png")})[2] for _ in range(args.perf)]
        within = sum(t <= 10 for t in times) / len(times)
        check("NFR-02", f"Görsel ≤10 sn oranı ({args.perf} istek)", within >= 0.95, f"%{within * 100:.0f}, medyan {statistics.median(times):.2f}s")
        perf_lines.append(f"Görsel: n={len(times)}, medyan={statistics.median(times):.2f}s, max={max(times):.2f}s, ≤10s oranı=%{within * 100:.0f}")

    passed = sum(r[2] for r in RESULTS)
    print(f"\nToplam: {passed}/{len(RESULTS)} test geçti.")
    md = [f"# Smoke test sonucu — {datetime.now():%d.%m.%Y %H:%M}", "",
          f"Sunucu: {args.base} · Cihaz: {durum['cihaz']} · Metin modeli: {durum['metin_modeli'].get('ad')} "
          f"{durum['metin_modeli'].get('surum', '')} · Görsel modeli: {durum['gorsel_modeli'].get('ad')} {durum['gorsel_modeli'].get('surum', '')}",
          "", "| Gereksinim | Test | Sonuç | Not |", "|---|---|---|---|"]
    md += [f"| {a} | {b} | {'Geçti' if c_ else 'Kaldı'} | {d} |" for a, b, c_, d in RESULTS]
    md += ["", f"**{passed}/{len(RESULTS)} test geçti.**"] + ([""] + perf_lines if perf_lines else [])
    out = ROOT / "scripts" / "smoke_test_sonuc.md"
    out.write_text("\n".join(md), encoding="utf-8")
    print(f"Kaydedildi: {out}")
    sys.exit(0 if passed == len(RESULTS) else 1)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    main()
