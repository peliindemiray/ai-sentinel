// Analiz sonucu görünümü (FR-06, FR-22, FR-24, FR-33). Metin, görsel ve PDF için ortak.
import { useState } from "react";
import { LuDownload, LuFileText, LuHeart, LuImage, LuTimer } from "react-icons/lu";
import { api } from "../api";
import { useAuth } from "../auth";
import { binaryText, CLASS_INFO, formatDate, pct, TEXT_SCORE_NOTES, TYPE_LABEL } from "../format";
import { GradCamView, HighlightLegend, TextHighlight } from "./Explanations";
import ScoreBars from "./ScoreBars";
import { Notice, StatusBadge } from "./ui";

function Verdict({ sonuc }) {
  const info = CLASS_INFO[sonuc.sinif] || { long: sonuc.sinif, color: "var(--olive)", soft: "var(--sand)" };
  return (
    <div className="verdict" style={{ borderColor: info.color, background: info.soft }}>
      <div className="small muted">Model tahmini</div>
      <div className="verdict-class" style={{ color: info.color }}>
        {info.long}
      </div>
      <div className="small">
        {info.label || info.long} olasılığı <strong>{pct(sonuc.skorlar[sonuc.sinif])}</strong>
      </div>
    </div>
  );
}

export function ComponentResult({ comp, showTitle }) {
  const icerik = comp.icerik || {};
  const title = showTitle && (
    <div className="comp-title">
      {comp.tur === "metin" ? <LuFileText aria-hidden /> : <LuImage aria-hidden />}
      {comp.tur === "metin" ? "Metin parçası" : "Gömülü görsel"} · bileşen {comp.sira}
      <StatusBadge status={comp.durum} />
    </div>
  );

  if (comp.durum !== "basarili" || !comp.sonuc) {
    return (
      <div className="comp comp-failed">
        {title}
        <Notice kind="warn">{comp.hata || "Bu bileşen işlenemedi."}</Notice>
        {icerik.metin && <p className="snippet">{icerik.metin.slice(0, 280)}{icerik.metin.length > 280 ? "…" : ""}</p>}
        {icerik.onizleme && <img className="thumb" src={icerik.onizleme} alt="Önizleme" />}
      </div>
    );
  }

  // Metin: İnsan / Yapay zekâ (yapay zekâ = tamamen veya kısmen); eski 3 sınıflı kayıtlar da iki sınıfa indirilir
  const sonuc = comp.tur === "metin" ? binaryText(comp.sonuc) : comp.sonuc;
  const ac = sonuc.aciklama;
  return (
    <div className="comp">
      {title}
      <div className="result-grid">
        <div>
          <Verdict sonuc={sonuc} />
          <ScoreBars scores={sonuc.skorlar} predicted={sonuc.sinif} notes={comp.tur === "metin" ? TEXT_SCORE_NOTES : undefined} />
          <p className="small muted model-line">
            Model: {sonuc.model.ad} ({sonuc.model.surum})
          </p>
          {comp.tur === "metin" && ac && icerik.metin && <HighlightLegend predicted={sonuc.sinif} />}
        </div>
        <div className="explain">
          <h4>Neden bu tahmin?</h4>
          {!ac && <Notice kind="info">Ayrıntılı açıklama ve ham içerik saklama süresi dolduğu için silindi.</Notice>}
          {ac && comp.tur === "metin" && icerik.metin && (
            <TextHighlight text={icerik.metin} highlights={ac.vurgular} predicted={sonuc.sinif} />
          )}
          {ac && comp.tur === "gorsel" && <GradCamView original={icerik.onizleme} heatmap={ac.isi_haritasi} warning={ac.uyari} />}
          <p className="small muted">Yöntem: {sonuc.aciklama_ozeti}</p>
        </div>
      </div>
    </div>
  );
}

function PdfResult({ analysis }) {
  const comps = analysis.bilesenler;
  const pages = [...new Set(comps.map((c) => c.sayfa_no))].sort((a, b) => a - b);
  const o = analysis.ozet || {};
  return (
    <div>
      <div className="pdf-summary">
        <span className="chip">{o.metin_parca ?? comps.filter((c) => c.tur === "metin").length} metin parçası</span>
        <span className="chip">{o.gorsel ?? comps.filter((c) => c.tur === "gorsel").length} görsel</span>
        <span className="chip chip-ok">{o.basarili ?? 0} başarılı</span>
        {o.basarisiz > 0 && <span className="chip chip-bad">{o.basarisiz} başarısız</span>}
      </div>
      {pages.map((p) => (
        <section key={p} className="pdf-page">
          <h3>Sayfa {p}</h3>
          {comps
            .filter((c) => c.sayfa_no === p)
            .map((c) => (
              <ComponentResult key={c.sira} comp={c} showTitle />
            ))}
        </section>
      ))}
    </div>
  );
}

export default function ResultView({ analysis, onChange }) {
  const { user } = useAuth();
  const [fav, setFav] = useState(analysis.favori);
  const [favError, setFavError] = useState(null);

  const toggleFav = async () => {
    setFavError(null);
    try {
      if (fav) await api.removeFavorite(analysis.analiz_id);
      else await api.addFavorite(analysis.analiz_id);
      setFav(!fav);
      onChange && onChange();
    } catch (e) {
      setFavError(e.message);
    }
  };

  return (
    <div className="card result">
      <div className="result-head">
        <div>
          <h2>
            {TYPE_LABEL[analysis.tur]} analizi sonucu <StatusBadge status={analysis.durum} />
          </h2>
          <p className="small muted">
            {formatDate(analysis.tarih)}
            {analysis.sure_sn !== undefined && (
              <>
                {" "}· <LuTimer aria-hidden /> {analysis.sure_sn.toFixed(2)} sn
              </>
            )}
            {analysis.analiz_id && <> · Analiz #{analysis.analiz_id}</>}
          </p>
        </div>
        {user && analysis.analiz_id && (
          <div className="result-actions">
            <button className={`btn btn-ghost ${fav ? "fav-on" : ""}`} onClick={toggleFav} aria-pressed={fav}>
              <LuHeart aria-hidden /> {fav ? "Favorilerde" : "Favorilere ekle"}
            </button>
            <a className="btn btn-ghost" href={api.reportUrl(analysis.analiz_id)}>
              <LuDownload aria-hidden /> PDF rapor
            </a>
          </div>
        )}
      </div>
      {favError && <Notice kind="error">{favError}</Notice>}
      {analysis.uyarilar?.map((w, i) => (
        <Notice key={i} kind="info">
          {w}
        </Notice>
      ))}
      {analysis.durum === "basarisiz" && analysis.bilesenler.length === 0 && (
        <Notice kind="warn">Analiz edilebilir içerik bulunamadı.</Notice>
      )}
      {analysis.tur === "pdf" ? <PdfResult analysis={analysis} /> : analysis.bilesenler[0] && <ComponentResult comp={analysis.bilesenler[0]} />}
      <p className="disclaimer small">
        Skorlar modelin olasılıksal tahminidir; içeriğin kesin kökenini kanıtlamaz ve tek başına akademik veya hukuki karar
        için kullanılmamalıdır. Metindeki yapay zekâ olasılığı, metnin tamamında veya bir kısmında yapay zekâ katkısı
        olduğuna dair modelin güvenidir; metnin yüzde kaçının yapay zekâ ile yazıldığını göstermez.
      </p>
      {!user && (
        <p className="small muted">Misafir modunda sonuçlar kaydedilmez. Geçmiş ve favoriler için giriş yapın.</p>
      )}
    </div>
  );
}
