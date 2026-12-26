// İçerik analizi ekranı (mockup slayt 20-22): Metin / Görsel / PDF sekmeleri.
import { useEffect, useMemo, useState } from "react";
import { LuArrowRight, LuFileText, LuFileType, LuImage, LuLock, LuSparkles } from "react-icons/lu";
import { api } from "../api";
import FileDrop from "../components/FileDrop";
import ResultView from "../components/ResultView";
import { Notice, PageHeader, Spinner } from "../components/ui";
import { CLASS_INFO, countTokensApprox } from "../format";
import { navigate } from "../router";

const TABS = [
  { id: "metin", label: "Metin", icon: LuFileText },
  { id: "gorsel", label: "Görsel", icon: LuImage },
  { id: "pdf", label: "PDF", icon: LuFileType },
];

// Hakkında sayfasındaki "Bu örneği analiz et" düğmesi örneği buraya bırakır
export const pendingSample = { current: null };

export default function Analyze({ query, status }) {
  const [tab, setTab] = useState(TABS.some((t) => t.id === query.tur) ? query.tur : "metin");
  const [text, setText] = useState("");
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null);
  const [sampleNote, setSampleNote] = useState(null);

  useEffect(() => {
    if (query.tur && query.tur !== tab && TABS.some((t) => t.id === query.tur)) setTab(query.tur);
  }, [query.tur]); // eslint-disable-line react-hooks/exhaustive-deps

  // Örnek seçildiyse yükle
  useEffect(() => {
    const s = pendingSample.current;
    if (!s) return;
    pendingSample.current = null;
    setTab(s.tur);
    setSampleNote(`Örnek: ${s.baslik} — gerçek etiket: ${CLASS_INFO[s.gercek_etiket]?.long || s.gercek_etiket}`);
    if (s.tur === "metin") setText(s.metin || "");
    else if (s.file) pick(s.file);
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => () => preview && URL.revokeObjectURL(preview), [preview]);

  const pick = (f) => {
    setFile(f);
    setResult(null);
    setError(null);
    setPreview(f && f.type.startsWith("image/") ? URL.createObjectURL(f) : null);
  };

  const switchTab = (id) => {
    setTab(id);
    setFile(null);
    setPreview(null);
    setResult(null);
    setError(null);
    setSampleNote(null);
    navigate(`/analiz?tur=${id}`);
  };

  const tokens = useMemo(() => countTokensApprox(text), [text]);
  const limits = status?.sinirlar || { metin_token: 512, gorsel_bayt: 5e6, pdf_bayt: 5e6, pdf_sayfa: 5, pdf_gorsel: 5 };
  const modelInfo = tab === "gorsel" ? status?.gorsel_modeli : status?.metin_modeli;
  const modelMissing =
    status &&
    ((tab === "metin" && !status.metin_modeli.yuklu) ||
      (tab === "gorsel" && !status.gorsel_modeli.yuklu) ||
      (tab === "pdf" && !status.metin_modeli.yuklu && !status.gorsel_modeli.yuklu));

  const canSubmit = !busy && (tab === "metin" ? text.trim().length > 0 : !!file);

  const submit = async () => {
    setBusy(true);
    setError(null);
    setResult(null);
    try {
      const r =
        tab === "metin" ? await api.analyzeText(text) : tab === "gorsel" ? await api.analyzeImage(file) : await api.analyzePdf(file);
      setResult(r);
      setTimeout(() => document.getElementById("sonuc")?.scrollIntoView({ behavior: "smooth" }), 50);
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div>
      <PageHeader
        eyebrow="İçerik analizi"
        icon={<LuSparkles />}
        title="İçeriğini analiz et"
        subtitle="Metin, görsel veya PDF seçerek yapay zekâ ile üretilmiş olma olasılığını ve modelin gerekçesini görün."
      />
      <div className="card analyze-card">
        <div className="tabs" role="tablist">
          {TABS.map(({ id, label, icon: Icon }) => (
            <button key={id} role="tab" aria-selected={tab === id} className={tab === id ? "tab on" : "tab"} onClick={() => switchTab(id)}>
              <Icon aria-hidden /> {label}
            </button>
          ))}
        </div>

        {tab === "metin" && (
          <div>
            <div className="section-title">
              <LuFileText aria-hidden />
              <div>
                <h3>Türkçe Metin Analizi</h3>
                <p className="small muted">Sonuç iki olasılık olarak gösterilir: İnsan ya da Yapay zekâ (tamamen veya kısmen yeniden yazılmış).</p>
              </div>
            </div>
            <label htmlFor="metin" className="field-label">
              Analiz edilecek metin
            </label>
            <textarea
              id="metin"
              value={text}
              onChange={(e) => {
                setText(e.target.value);
                setResult(null);
              }}
              placeholder="Kontrol etmek istediğiniz Türkçe metni buraya yazın veya yapıştırın..."
              rows={9}
            />
            <div className="field-meta small">
              <span className={tokens > limits.metin_token ? "warn-text" : "muted"}>
                ≈ {tokens} / {limits.metin_token} token
              </span>
              <span className="muted">{text.length} karakter</span>
            </div>
          </div>
        )}

        {tab === "gorsel" && (
          <div>
            <div className="section-title">
              <LuImage aria-hidden />
              <div>
                <h3>Görsel Analizi</h3>
                <p className="small muted">Sonuç: Gerçek veya Yapay zekâ üretimi; Grad-CAM ısı haritası ile birlikte.</p>
              </div>
            </div>
            <FileDrop
              accept="image/png,image/jpeg"
              hint={`PNG veya JPEG · en fazla ${limits.gorsel_bayt / 1e6} MB`}
              maxBytes={limits.gorsel_bayt}
              file={file}
              onFile={pick}
              preview={preview}
            />
          </div>
        )}

        {tab === "pdf" && (
          <div>
            <div className="section-title">
              <LuFileType aria-hidden />
              <div>
                <h3>PDF Analizi</h3>
                <p className="small muted">
                  Metin parçaları ve gömülü görseller ayrı ayrı analiz edilir; tek bir belge skoru üretilmez.
                </p>
              </div>
            </div>
            <FileDrop
              accept="application/pdf"
              hint={`Şifresiz PDF · en fazla ${limits.pdf_bayt / 1e6} MB, ${limits.pdf_sayfa} sayfa, ${limits.pdf_gorsel} görsel`}
              maxBytes={limits.pdf_bayt}
              file={file}
              onFile={pick}
            />
          </div>
        )}

        {sampleNote && <Notice kind="info">{sampleNote}</Notice>}
        {modelMissing && (
          <Notice kind="warn">
            Bu analiz türü için model henüz yüklü değil. {modelInfo?.hata}
          </Notice>
        )}
        {error && <Notice kind="error">{error}</Notice>}

        <div className="analyze-footer">
          <span className="small muted">
            <LuLock aria-hidden /> İçerik yalnızca analiz için kullanılır; üyelerde 24 saat sonra silinir.
          </span>
          <button className="btn btn-primary" disabled={!canSubmit} onClick={submit}>
            {busy ? "Analiz ediliyor..." : "Analiz Et"} <LuArrowRight aria-hidden />
          </button>
        </div>
        {busy && <Spinner label={tab === "pdf" ? "Belge ayrıştırılıyor ve bileşenler analiz ediliyor..." : "Model çalışıyor, açıklama üretiliyor..."} />}
      </div>

      {result && (
        <div id="sonuc">
          <ResultView key={result.tarih} analysis={result} />
        </div>
      )}
    </div>
  );
}
