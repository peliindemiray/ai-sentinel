// Sınıf skorları (FR-22): her sınıf için çubuk ve yüzde; tahmin edilen sınıf vurgulanır.
// notes: sınıf adının altındaki küçük yazı (verilmezse İngilizce sınıf adı).
import { CLASS_INFO, pct } from "../format";

export default function ScoreBars({ scores, predicted, notes }) {
  return (
    <div className="scores">
      {Object.entries(scores).map(([cls, v]) => {
        const info = CLASS_INFO[cls] || { label: cls, color: "var(--olive)" };
        return (
          <div key={cls} className={`score-row ${cls === predicted ? "predicted" : ""}`}>
            <div className="score-label">
              <span>{info.label}</span>
              <span className="score-en">{notes?.[cls] ?? cls}</span>
            </div>
            <div className="score-track" aria-hidden>
              <div className="score-fill" style={{ width: `${Math.max(1, v * 100)}%`, background: info.color }} />
            </div>
            <div className="score-value">{pct(v)}</div>
          </div>
        );
      })}
    </div>
  );
}
