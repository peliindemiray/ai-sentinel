// Görüntüleme yardımcıları: sınıf adlarının Türkçesi, renkler, tarih biçimi.

export const CLASS_INFO = {
  Human: { label: "İnsan", long: "İnsan yazımı", color: "var(--c-human)", soft: "var(--c-human-soft)" },
  Real: { label: "Gerçek", long: "Gerçek görsel", color: "var(--c-human)", soft: "var(--c-human-soft)" },
  "AI-Generated": { label: "Yapay zekâ", long: "Yapay zekâ üretimi", color: "var(--c-ai)", soft: "var(--c-ai-soft)" },
  Hybrid: { label: "Hibrit", long: "Kısmen yapay zekâ (hibrit)", color: "var(--c-hybrid)", soft: "var(--c-hybrid-soft)" },
};

// Metin sonuçları iki sınıflı gösterilir: İnsan / Yapay zekâ (= AI-Generated + Hybrid).
// Sunucu yeni analizleri zaten iki sınıflı döndürür; eski (3 sınıflı) kayıtlar burada iki sınıfa indirilir.
export function binaryText(sonuc) {
  if (!sonuc || !sonuc.skorlar || !("Hybrid" in sonuc.skorlar)) return sonuc;
  const pH = sonuc.skorlar.Human ?? 0;
  const pAI = Object.entries(sonuc.skorlar).reduce((s, [k, v]) => (k === "Human" ? s : s + v), 0);
  return { ...sonuc, sinif: pAI > pH ? "AI-Generated" : "Human", skorlar: { Human: pH, "AI-Generated": pAI } };
}

// Metin skor çubuklarının alt yazıları
export const TEXT_SCORE_NOTES = { Human: "insan yazımı", "AI-Generated": "tamamen veya kısmen" };

// Vurgu renk skalası: 4 düzey. Skor = sözcüğün karara katkısı; metindeki en etkili sözcük = 1 (%100).
// PDF raporu (backend/app/services/report.py, HL_LEVELS) aynı düzeyleri kullanır.
export const HL_LEVELS = [
  { min: 0.12, max: 0.25, alpha: 0.18, label: "%12–25" },
  { min: 0.25, max: 0.5, alpha: 0.35, label: "%25–50" },
  { min: 0.5, max: 0.75, alpha: 0.55, label: "%50–75" },
  { min: 0.75, max: 1.01, alpha: 0.78, label: "%75–100" },
];
export const hlLevel = (w) => HL_LEVELS.find((l) => w >= l.min && w < l.max);

// Metin vurgularının arka plan rengi (tahmin edilen sınıfa göre), RGB
export const HIGHLIGHT_RGB = {
  Human: "63, 122, 74",
  Real: "63, 122, 74",
  "AI-Generated": "196, 86, 58",
  Hybrid: "201, 141, 32",
};

export const TYPE_LABEL = { metin: "Metin", gorsel: "Görsel", pdf: "PDF" };
export const STATUS_LABEL = { basarili: "Başarılı", kismi: "Kısmi", basarisiz: "Başarısız" };

export const pct = (v) => `%${(v * 100).toFixed(1)}`;

export function formatDate(iso) {
  if (!iso) return "-";
  const d = new Date(iso);
  return d.toLocaleString("tr-TR", { day: "2-digit", month: "2-digit", year: "numeric", hour: "2-digit", minute: "2-digit" });
}

// Yerel takvim gününün başlangıcı/bitişi -> ISO (UTC). Böylece saat dilimi farkı filtreyi bozmaz.
export function dayStartIso(dateStr) {
  return dateStr ? new Date(dateStr + "T00:00:00").toISOString() : undefined;
}
export function dayEndIso(dateStr) {
  return dateStr ? new Date(dateStr + "T23:59:59.999").toISOString() : undefined;
}

export function countTokensApprox(text) {
  // Arayüzdeki sayaç yalnız yönlendirme içindir; kesin sınır sunucuda BERTurk tokenizer'ı ile denetlenir.
  const words = text.match(/[\p{L}\p{N}_]+|[^\s\p{L}\p{N}_]/gu) || [];
  return words.reduce((n, w) => n + (/^[\p{L}\p{N}_]/u.test(w) ? Math.max(1, Math.ceil(w.length / 5)) : 1), 0) + 2;
}
