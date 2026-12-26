// Açıklama görünümleri: metin için sözcük vurgusu (Integrated Gradients), görsel için Grad-CAM.
import { useMemo, useState } from "react";
import { HIGHLIGHT_RGB, HL_LEVELS, hlLevel } from "../format";

const VERDICT_WORD = { Human: "İnsan yazımı", "AI-Generated": "Yapay zekâ", Hybrid: "Yapay zekâ" };

export function TextHighlight({ text, highlights = [], predicted }) {
  const rgb = HIGHLIGHT_RGB[predicted] || "63, 90, 46";
  const minW = HL_LEVELS[0].min;
  const segments = useMemo(() => {
    const out = [];
    let pos = 0;
    const sorted = [...highlights].filter((h) => h.skor >= minW).sort((a, b) => a.baslangic - b.baslangic);
    for (const h of sorted) {
      if (h.baslangic < pos) continue;
      if (h.baslangic > pos) out.push({ t: text.slice(pos, h.baslangic) });
      out.push({ t: text.slice(h.baslangic, h.bitis), w: h.skor, lvl: hlLevel(h.skor) });
      pos = h.bitis;
    }
    if (pos < text.length) out.push({ t: text.slice(pos) });
    return out;
  }, [text, highlights, minW]);

  // En yüksek katkılı farklı ifadeler (aynı sözcük bir kez gösterilir)
  const top = useMemo(() => {
    const seen = new Set();
    const out = [];
    for (const h of [...highlights].filter((h) => h.skor >= minW).sort((a, b) => b.skor - a.skor)) {
      const w = text.slice(h.baslangic, h.bitis);
      const key = w.toLocaleLowerCase("tr");
      if (seen.has(key)) continue;
      seen.add(key);
      out.push({ w, lvl: hlLevel(h.skor) });
      if (out.length === 8) break;
    }
    return out;
  }, [text, highlights, minW]);

  const karar = VERDICT_WORD[predicted] || predicted;

  return (
    <div>
      <div className="highlight-text">
        {segments.map((s, i) =>
          s.lvl ? (
            <mark
              key={i}
              style={{ background: `rgba(${rgb}, ${s.lvl.alpha})` }}
              title={`Katkı: %${Math.round(s.w * 100)} (en etkili sözcüğe göre)`}
            >
              {s.t}
            </mark>
          ) : (
            <span key={i}>{s.t}</span>
          ),
        )}
      </div>
      <p className="small muted hl-help">
        Katkı, Integrated Gradients ile ölçülür: her sözcük boş bir referanstan ([MASK]) gerçek hâline adım adım
        getirilirken modelin “{karar}” kararına yaptığı toplam etki hesaplanır.
      </p>
      {top.length > 0 && (
        <div className="top-words">
          <span className="muted small">En etkili ifadeler:</span>
          {top.map((t, i) => (
            <span key={i} className="chip" style={{ background: `rgba(${rgb}, ${t.lvl ? t.lvl.alpha : 0.18})` }}>
              {t.w}
            </span>
          ))}
        </div>
      )}
    </div>
  );
}

// Vurgu renk skalası (sonuç ekranının sol sütunu). Renkler TextHighlight ve PDF raporuyla aynı düzeylerdir.
const LEVEL_NAMES = ["Düşük katkı", "Orta katkı", "Yüksek katkı", "Çok yüksek katkı"];

export function HighlightLegend({ predicted }) {
  const rgb = HIGHLIGHT_RGB[predicted] || "63, 90, 46";
  const karar = VERDICT_WORD[predicted] || predicted;
  const rows = HL_LEVELS.map((l, i) => ({ ...l, name: LEVEL_NAMES[i] })).reverse(); // koyudan açığa
  return (
    <div className="hl-legend-card" role="group" aria-label="Vurgu renk skalası">
      <div className="hl-legend-title">Renk skalası</div>
      <p className="small muted hl-legend-lead">
        İşaretli sözcükler modelin <strong>“{karar}”</strong> kararını destekler. Renk koyulaştıkça sözcüğün karara
        katkısı büyür.
      </p>
      <ul className="hl-rows">
        {rows.map((l) => (
          <li key={l.label}>
            <mark className="hl-sample" style={{ background: `rgba(${rgb}, ${l.alpha})` }}>
              sözcük
            </mark>
            <span className="hl-range">{l.label}</span>
            <span className="small muted">{l.name}</span>
          </li>
        ))}
        <li>
          <span className="hl-sample hl-sample-none">sözcük</span>
          <span className="hl-range">%12 altı</span>
          <span className="small muted">ya da karara ters yönde: işaretlenmez</span>
        </li>
      </ul>
      <p className="small muted hl-legend-foot">
        Yüzdeler metindeki en etkili sözcüğe göredir (en etkili sözcük = %100). Bir sözcüğün üzerine gelince katkısı
        görünür.
      </p>
    </div>
  );
}

export function GradCamView({ original, heatmap, warning }) {
  const [mode, setMode] = useState("yan");
  const [opacity, setOpacity] = useState(1);
  return (
    <div className="gradcam">
      <div className="seg-control" role="tablist" aria-label="Görünüm">
        <button className={mode === "yan" ? "on" : ""} onClick={() => setMode("yan")}>
          Yan yana
        </button>
        <button className={mode === "ust" ? "on" : ""} onClick={() => setMode("ust")}>
          Üst üste
        </button>
      </div>
      {mode === "yan" ? (
        <div className="img-pair">
          {original && (
            <figure>
              <img src={original} alt="Özgün görsel" />
              <figcaption>Özgün görsel</figcaption>
            </figure>
          )}
          <figure>
            <img src={heatmap} alt="Grad-CAM ısı haritası" />
            <figcaption>Grad-CAM ısı haritası</figcaption>
          </figure>
        </div>
      ) : (
        <div>
          <div className="img-stack">
            {original && <img src={original} alt="Özgün görsel" />}
            <img src={heatmap} alt="Grad-CAM ısı haritası" style={{ opacity }} className="overlay" />
          </div>
          <label className="small muted slider-label">
            Harita saydamlığı
            <input type="range" min="0" max="1" step="0.05" value={opacity} onChange={(e) => setOpacity(+e.target.value)} />
          </label>
        </div>
      )}
      <p className="small muted">
        Kırmızı/sarı bölgeler modelin bu tahmine en çok dayandığı alanlardır. Isı haritası bir bölgenin yapay üretildiğinin
        kanıtı değil, modele göre önem tahminidir.
      </p>
      {warning && <p className="small warn-text">{warning}</p>}
    </div>
  );
}
