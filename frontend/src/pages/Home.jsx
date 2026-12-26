// Ana sayfa: misafir için "Dijital Dedektif" karşılama (slayt 19), üye için panel (slayt 27).
import { useEffect, useState } from "react";
import { LuArrowRight, LuClock, LuFileText, LuFileType, LuImage, LuShieldCheck, LuSparkles } from "react-icons/lu";
import { api } from "../api";
import { useAuth } from "../auth";
import { EmptyState, Notice } from "../components/ui";
import { Link } from "../router";
import { HistoryRow } from "./MemberPages";

function TypeCards() {
  const cards = [
    ["metin", "Metin Analizi", "Türkçe metinleri analiz et.", LuFileText],
    ["gorsel", "Görsel Analizi", "Görsellerin kaynağını test et.", LuImage],
    ["pdf", "PDF Analizi", "PDF içeriğini analiz et.", LuFileType],
  ];
  return (
    <div className="type-cards">
      {cards.map(([tur, title, text, Icon]) => (
        <Link key={tur} to={`/analiz?tur=${tur}`} className="card type-card">
          <span className="type-icon">
            <Icon aria-hidden />
          </span>
          <span>
            <strong>{title}</strong>
            <span className="small muted block">{text}</span>
          </span>
          <LuArrowRight aria-hidden className="type-arrow" />
        </Link>
      ))}
    </div>
  );
}

export default function Home({ status }) {
  const { user } = useAuth();
  const [recent, setRecent] = useState(null);

  useEffect(() => {
    if (user) api.history().then((r) => setRecent(r.slice(0, 5))).catch(() => setRecent([]));
  }, [user]);

  const modelsMissing = status && (!status.metin_modeli.yuklu || !status.gorsel_modeli.yuklu);

  if (!user) {
    return (
      <div>
        <section className="hero">
          <div>
            <div className="eyebrow">
              <LuSparkles aria-hidden /> Yapay zekâyı birlikte keşfet
            </div>
            <h1 className="hero-title">Dijital Dedektif</h1>
            <p>
              Metin, görsel ve PDF içeriklerinin yapay zekâ ile üretilmiş olma olasılığını sınıf skorları ve modelin
              gerekçesini gösteren açıklamalarla keşfet.
            </p>
            <Link to="/analiz" className="btn btn-primary">
              İçerik Analiz Et <LuArrowRight aria-hidden />
            </Link>
          </div>
          <div className="hero-badge" aria-hidden>
            <LuShieldCheck />
          </div>
        </section>
        <TypeCards />
        {modelsMissing && <Notice kind="warn">Bazı modeller henüz yüklü değil; ilgili analiz türleri devre dışı olabilir.</Notice>}
        <Notice kind="info">
          Misafir modunda sonuçlar yalnızca anlık olarak görüntülenir. Analiz geçmişi ve favoriler için <Link to="/giris">giriş yapın</Link>.
        </Notice>
      </div>
    );
  }

  return (
    <div>
      <section className="hero hero-member">
        <div>
          <div className="eyebrow">
            <LuSparkles aria-hidden /> AI Sentinel paneli
          </div>
          <h1 className="hero-title small-title">Hoş geldin! 👋</h1>
          <p>İçeriklerini analiz et, geçmişine göz at ve favorilerini yönet.</p>
        </div>
        <div className="hero-badge" aria-hidden>
          <LuShieldCheck />
        </div>
      </section>
      <TypeCards />
      {modelsMissing && <Notice kind="warn">Bazı modeller henüz yüklü değil; ilgili analiz türleri devre dışı olabilir.</Notice>}
      <div className="section-head">
        <div>
          <h2>Son Analizlerin</h2>
          <p className="small muted">Kaydedilen en son analizler.</p>
        </div>
        <Link to="/gecmis" className="link-strong">
          Tümünü Gör <LuArrowRight aria-hidden />
        </Link>
      </div>
      {recent === null ? null : recent.length === 0 ? (
        <EmptyState
          icon={<LuClock />}
          title="Henüz analiz yok"
          text="İlk analizini başlattığında sonuçlar burada listelenir."
          action={
            <Link to="/analiz" className="btn btn-ghost">
              İçerik Analiz Et <LuArrowRight aria-hidden />
            </Link>
          }
        />
      ) : (
        <div className="card list">
          {recent.map((a) => (
            <HistoryRow key={a.analiz_id} a={a} />
          ))}
        </div>
      )}
    </div>
  );
}
