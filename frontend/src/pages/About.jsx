// Hakkında ve örnek analizler (FR-17, slayt 23 ve 30).
import { useEffect, useState } from "react";
import { LuCpu, LuFileText, LuFileType, LuFlaskConical, LuImage, LuInfo, LuPlay } from "react-icons/lu";
import { api } from "../api";
import { Notice, PageHeader } from "../components/ui";
import { CLASS_INFO } from "../format";
import { navigate } from "../router";
import { pendingSample } from "./Analyze";

const fmt = (v) => (typeof v === "number" ? `%${(v * 100).toFixed(1)}` : "-");

function ModelCard({ title, icon, info }) {
  if (!info) return null;
  return (
    <div className="card model-card">
      <div className="section-title">
        {icon}
        <div>
          <h3>{title}</h3>
          <p className="small muted">{info.yuklu ? `${info.ad} · sürüm ${info.surum}` : "Yüklü değil"}</p>
        </div>
      </div>
      {info.yuklu ? (
        <>
          <p className="small">Model sınıfları: {info.siniflar.map((c) => CLASS_INFO[c]?.label || c).join(" / ")}</p>
          {info.siniflar.includes("Hybrid") && (
            <p className="small muted">
              Sonuç ekranında iki sınıf gösterilir: İnsan / Yapay zekâ. Yapay zekâ olasılığı, “Yapay zekâ” ve “Hibrit”
              olasılıklarının toplamıdır (metnin tamamında veya bir kısmında yapay zekâ katkısı).
            </p>
          )}
          {info.test_metrikleri ? (
            <table className="metrics">
              <tbody>
                <tr><th>Test örneği</th><td>{info.test_metrikleri.n}</td></tr>
                <tr><th>Accuracy</th><td>{fmt(info.test_metrikleri.accuracy)}</td></tr>
                <tr><th>Macro-F1</th><td>{fmt(info.test_metrikleri.macro_f1)}</td></tr>
                <tr><th>Yanlış alarm</th><td>{fmt(info.test_metrikleri.yanlis_alarm)}</td></tr>
                <tr><th>ECE (kalibrasyon)</th><td>{info.test_metrikleri.ece?.toFixed(3)}</td></tr>
              </tbody>
            </table>
          ) : (
            <p className="small muted">Test metriği kaydı yok.</p>
          )}
          <p className="small muted">
            Pilot sonuçtur: sınırlı veriyle, kaynak bazlı ayrılmış bağımsız test kümesinde ölçülmüştür
            {info.egitim_tarihi ? ` (eğitim: ${new Date(info.egitim_tarihi).toLocaleDateString("tr-TR")})` : ""}.
          </p>
        </>
      ) : (
        <p className="small warn-text">{info.hata}</p>
      )}
    </div>
  );
}

export default function About({ status }) {
  const [samples, setSamples] = useState([]);
  const [error, setError] = useState(null);
  useEffect(() => {
    api.samples().then(setSamples).catch(() => setSamples([]));
  }, []);

  const trySample = async (s) => {
    setError(null);
    try {
      if (s.tur === "metin") {
        pendingSample.current = s;
      } else {
        const blob = await api.sampleFile(s.id);
        const ext = s.tur === "pdf" ? "pdf" : blob.type === "image/png" ? "png" : "jpg";
        pendingSample.current = { ...s, file: new File([blob], `${s.id}.${ext}`, { type: blob.type }) };
      }
      navigate(`/analiz?tur=${s.tur}`);
    } catch (e) {
      setError(e.message);
    }
  };

  const icon = { metin: <LuFileText />, gorsel: <LuImage />, pdf: <LuFileType /> };

  return (
    <div>
      <PageHeader eyebrow="Platform" icon={<LuInfo />} title="AI Sentinel Hakkında" subtitle="Açıklanabilir Çok Modlu Yapay İçerik Tespit ve Doğrulama Platformu" />
      <div className="card prose">
        <p>
          AI Sentinel, Türkçe metinlerin, görsellerin ve PDF belgelerinin yapay zekâ tarafından üretilmiş olma olasılığını
          analiz eden ve tahminlerini açıklamalarla sunan web tabanlı bir platformdur. Amaç kesin veya hukuki köken tespiti
          değil, kullanıcının değerlendirmesine yardımcı olacak olasılıksal ve açıklanabilir çıktılar üretmektir.
        </p>
        <div className="how-grid">
          <div>
            <h4><LuFileText aria-hidden /> Metin</h4>
            <p className="small">BERTurk tabanlı sınıflandırıcı metnin insan mı yapay zekâ mı tarafından yazıldığını tahmin eder (kısmen yapay zekâ ile yazılmış metinler de yapay zekâ sayılır). Integrated Gradients ile karara katkı veren sözcükler vurgulanır.</p>
          </div>
          <div>
            <h4><LuImage aria-hidden /> Görsel</h4>
            <p className="small">ConvNeXt-Tiny tabanlı sınıflandırıcı Gerçek / Yapay zekâ ayrımı yapar. Grad-CAM, modelin dayandığı bölgeleri ısı haritasıyla gösterir.</p>
          </div>
          <div>
            <h4><LuFileType aria-hidden /> PDF</h4>
            <p className="small">PyMuPDF ile metin ve gömülü görseller ayrıştırılır; her parça kendi modeline gider. Sonuçlar sayfa bazında ayrı sunulur, tek belge skoru üretilmez.</p>
          </div>
        </div>
      </div>

      <h2 className="section-h"><LuCpu aria-hidden /> Modeller</h2>
      <div className="model-grid">
        <ModelCard title="Metin modeli" icon={<LuFileText />} info={status?.metin_modeli} />
        <ModelCard title="Görsel modeli" icon={<LuImage />} info={status?.gorsel_modeli} />
      </div>
      {status && (
        <p className="small muted">
          Çalışma cihazı: {status.cihaz.toUpperCase()} · Dil denetimi: {status.dil_denetimi} · Token sayımı: {status.tokenizer.tur === "hf" ? "BERTurk tokenizer" : "yaklaşık"}
        </p>
      )}

      <h2 className="section-h"><LuFlaskConical aria-hidden /> Örnek analizler</h2>
      <p className="small muted">
        Örnekler, modelin eğitimde hiç görmediği verilerden seçilmiştir. Gerçek etiketi model tahminiyle karşılaştırabilirsiniz.
      </p>
      {error && <Notice kind="error">{error}</Notice>}
      {samples.length === 0 ? (
        <Notice kind="info">Henüz örnek eklenmedi (scripts/export_demo_samples.py ile oluşturulur).</Notice>
      ) : (
        <div className="sample-grid">
          {samples.map((s) => (
            <div key={s.id} className="card sample">
              <div className="sample-head">
                <span className="type-icon">{icon[s.tur]}</span>
                <div>
                  <strong>{s.baslik}</strong>
                  <div className="small muted">{s.kaynak}</div>
                </div>
              </div>
              {s.metin && <p className="snippet small">{s.metin.slice(0, 160)}…</p>}
              {s.tur === "gorsel" && (
                <img
                  className="sample-thumb"
                  src={`/api/ornekler/${encodeURIComponent(s.id)}/dosya`}
                  alt={s.baslik}
                  loading="lazy"
                />
              )}
              <div className="small">
                Gerçek etiket: <strong>{CLASS_INFO[s.gercek_etiket]?.long || s.gercek_etiket}</strong>
              </div>
              <button className="btn btn-ghost btn-sm" onClick={() => trySample(s)}>
                <LuPlay aria-hidden /> Bu örneği analiz et
              </button>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
