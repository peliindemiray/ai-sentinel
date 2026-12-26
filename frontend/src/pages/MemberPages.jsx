// Üyeye özgü ekranlar: geçmiş (slayt 28), detay, favoriler (slayt 29), karşılaştırma (FR-09), ayarlar (slayt 31).
import { FEATURES } from "../features";
import { useCallback, useEffect, useMemo, useState } from "react";
import {
  LuArrowLeft, LuArrowRight, LuFileText, LuFileType, LuGitCompare, LuHeart, LuHistory, LuImage, LuKeyRound, LuLogOut,
  LuSettings, LuShieldCheck, LuTrash2, LuUser,
} from "react-icons/lu";
import { api } from "../api";
import { useAuth } from "../auth";
import { ComponentResult } from "../components/ResultView";
import ResultView from "../components/ResultView";
import ScoreBars from "../components/ScoreBars";
import { EmptyState, Notice, PageHeader, Spinner, StatusBadge } from "../components/ui";
import { binaryText, CLASS_INFO, dayEndIso, dayStartIso, formatDate, TEXT_SCORE_NOTES, TYPE_LABEL } from "../format";
import { Link, navigate } from "../router";

const TYPE_ICON = { metin: LuFileText, gorsel: LuImage, pdf: LuFileType };

function SummaryChip({ a }) {
  const o = a.ozet || {};
  if (a.tur === "pdf") {
    return (
      <span className="chip">
        {o.metin_parca ?? 0} metin · {o.gorsel ?? 0} görsel
      </span>
    );
  }
  if (!o.sinif) return null;
  const b = a.tur === "metin" ? binaryText(o) : o; // metin: İnsan / Yapay zekâ
  const info = CLASS_INFO[b.sinif] || {};
  return (
    <span className="chip" style={{ background: info.soft, color: info.color }}>
      {info.long} · %{(b.skorlar[b.sinif] * 100).toFixed(0)}
    </span>
  );
}

export function HistoryRow({ a, selectable, selected, onSelect }) {
  const Icon = TYPE_ICON[a.tur];
  return (
    <div className={`row ${selected ? "row-selected" : ""}`}>
      {selectable && (
        <input type="checkbox" checked={selected} onChange={() => onSelect(a)} aria-label={`Analiz ${a.analiz_id} seç`} />
      )}
      <span className="row-icon">
        <Icon aria-hidden />
      </span>
      <Link to={`/gecmis/${a.analiz_id}`} className="row-main">
        <strong>
          {TYPE_LABEL[a.tur]} analizi #{a.analiz_id}
        </strong>
        <span className="small muted block">
          {formatDate(a.tarih)}
          {a.icerik_silindi && " · içerik silindi (özet)"}
        </span>
      </Link>
      <SummaryChip a={a} />
      <StatusBadge status={a.durum} />
      {a.favori && <LuHeart className="fav-icon" aria-label="Favori" />}
      <Link to={`/gecmis/${a.analiz_id}`} className="icon-btn" aria-label="Detay">
        <LuArrowRight />
      </Link>
    </div>
  );
}

function TypeFilter({ value, onChange, withAll = true }) {
  const opts = [["", "Tümü"], ["metin", "Metin"], ["gorsel", "Görsel"], ["pdf", "PDF"]].filter(([v]) => withAll || v);
  return (
    <div className="seg-control">
      {opts.map(([v, l]) => (
        <button key={v} className={value === v ? "on" : ""} onClick={() => onChange(v)}>
          {l}
        </button>
      ))}
    </div>
  );
}

export function History() {
  const [tur, setTur] = useState("");
  const [start, setStart] = useState("");
  const [end, setEnd] = useState("");
  const [items, setItems] = useState(null);
  const [error, setError] = useState(null);
  const [selected, setSelected] = useState([]);

  const load = useCallback(() => {
    setError(null);
    api
      .history({ tur, baslangic: dayStartIso(start), bitis: dayEndIso(end) })
      .then(setItems)
      .catch((e) => {
        setError(e.message);
        setItems([]);
      });
  }, [tur, start, end]);
  useEffect(load, [load]);

  const toggle = (a) =>
    setSelected((s) => (s.some((x) => x.analiz_id === a.analiz_id) ? s.filter((x) => x.analiz_id !== a.analiz_id) : [...s, a].slice(-2)));
  const sameType = selected.length === 2 && selected[0].tur === selected[1].tur;

  return (
    <div>
      <PageHeader eyebrow="Kayıtlı kullanıcı" icon={<LuHistory />} title="Analiz Geçmişi"
        subtitle={FEATURES.karsilastir ? "Analizlerini tür ve tarih aralığına göre filtrele; iki analizi seçip karşılaştır." : "Analizlerini tür ve tarih aralığına göre filtrele."} />
      <div className="filters">
        <TypeFilter value={tur} onChange={setTur} />
        <label className="small">
          Başlangıç <input type="date" value={start} onChange={(e) => setStart(e.target.value)} />
        </label>
        <label className="small">
          Bitiş <input type="date" value={end} onChange={(e) => setEnd(e.target.value)} />
        </label>
        {(start || end || tur) && (
          <button className="btn btn-ghost btn-sm" onClick={() => { setTur(""); setStart(""); setEnd(""); }}>
            Filtreyi temizle
          </button>
        )}
        {FEATURES.karsilastir && (<button
          className="btn btn-primary btn-sm push-right"
          disabled={!sameType}
          title={selected.length === 2 && !sameType ? "Yalnız aynı türde iki analiz karşılaştırılabilir" : ""}
          onClick={() => navigate(`/karsilastir?a=${selected[0].analiz_id}&b=${selected[1].analiz_id}`)}
        >
          <LuGitCompare aria-hidden /> Karşılaştır ({selected.length}/2)
        </button>)}
      </div>
      {error && <Notice kind="error">{error}</Notice>}
      {items === null ? (
        <Spinner />
      ) : items.length === 0 ? (
        <EmptyState
          icon={<LuHistory />}
          title={tur || start || end ? "Filtreye uyan analiz yok" : "Henüz analiz geçmişi yok"}
          text="Giriş yapmışken yaptığın analizler burada listelenir (içerik 24 saat, özet 180 gün saklanır)."
          action={<Link to="/analiz" className="btn btn-ghost">Analiz Başlat <LuArrowRight aria-hidden /></Link>}
        />
      ) : (
        <div className="card list">
          {items.map((a) => (
            <HistoryRow key={a.analiz_id} a={a} selectable={FEATURES.karsilastir} selected={selected.some((x) => x.analiz_id === a.analiz_id)} onSelect={toggle} />
          ))}
        </div>
      )}
    </div>
  );
}

export function Detail({ id }) {
  const [a, setA] = useState(null);
  const [error, setError] = useState(null);
  useEffect(() => {
    api.detail(id).then(setA).catch((e) => setError(e.message));
  }, [id]);

  const remove = async () => {
    if (!window.confirm("Bu analiz ve tüm bileşenleri kalıcı olarak silinecek. Emin misiniz?")) return;
    try {
      await api.remove(id);
      navigate("/gecmis");
    } catch (e) {
      setError(e.message);
    }
  };

  return (
    <div>
      <div className="detail-bar">
        <Link to="/gecmis" className="link-strong">
          <LuArrowLeft aria-hidden /> Geçmişe dön
        </Link>
        {a && (
          <button className="btn btn-ghost btn-sm danger" onClick={remove}>
            <LuTrash2 aria-hidden /> Sil
          </button>
        )}
      </div>
      {error && <Notice kind="error">{error}</Notice>}
      {!a && !error && <Spinner />}
      {a && <ResultView analysis={a} />}
    </div>
  );
}

export function Favorites() {
  const [tur, setTur] = useState("");
  const [items, setItems] = useState(null);
  const [error, setError] = useState(null);
  const load = useCallback(() => {
    api.favorites(tur).then(setItems).catch((e) => { setError(e.message); setItems([]); });
  }, [tur]);
  useEffect(load, [load]);

  return (
    <div>
      <PageHeader eyebrow="Kayıtlı kullanıcı" icon={<LuHeart />} title="Favoriler" subtitle="Kaydettiğin analizlere hızlıca tekrar eriş." />
      <div className="filters">
        <TypeFilter value={tur} onChange={setTur} />
      </div>
      {error && <Notice kind="error">{error}</Notice>}
      {items === null ? (
        <Spinner />
      ) : items.length === 0 ? (
        <EmptyState
          icon={<LuHeart />}
          title="Favori analiz yok"
          text="Bir analiz sonucunda “Favorilere ekle” düğmesine bastığında burada görünür."
          action={<Link to="/gecmis" className="btn btn-ghost">Geçmişe git <LuArrowRight aria-hidden /></Link>}
        />
      ) : (
        <div className="card list">
          {items.map((a) => (
            <div key={a.analiz_id} className="row-with-action">
              <HistoryRow a={a} />
              <button
                className="btn btn-ghost btn-sm"
                onClick={async () => {
                  await api.removeFavorite(a.analiz_id);
                  load();
                }}
              >
                Çıkar
              </button>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

function CompareColumn({ a }) {
  return (
    <div className="card compare-col">
      <h3>
        {TYPE_LABEL[a.tur]} analizi #{a.analiz_id} <StatusBadge status={a.durum} />
      </h3>
      <p className="small muted">{formatDate(a.tarih)}</p>
      {a.tur === "pdf" ? (
        a.bilesenler.map((c) => (
          <div key={c.sira} className="compare-comp">
            <div className="small muted">
              Sayfa {c.sayfa_no} · {c.tur === "metin" ? "metin parçası" : "görsel"}
            </div>
            {c.sonuc ? (
              c.tur === "metin" ? (
                <ScoreBars scores={binaryText(c.sonuc).skorlar} predicted={binaryText(c.sonuc).sinif} notes={TEXT_SCORE_NOTES} />
              ) : (
                <ScoreBars scores={c.sonuc.skorlar} predicted={c.sonuc.sinif} />
              )
            ) : (
              <span className="small warn-text">{c.hata}</span>
            )}
          </div>
        ))
      ) : (
        <ComponentResult comp={a.bilesenler[0]} />
      )}
      <Link to={`/gecmis/${a.analiz_id}`} className="small link-strong">
        Detayı aç <LuArrowRight aria-hidden />
      </Link>
    </div>
  );
}

export function Compare({ query }) {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const [history, setHistory] = useState([]);
  const [tur, setTur] = useState("metin");
  const [a, setA] = useState("");
  const [b, setB] = useState("");

  useEffect(() => {
    api.history().then(setHistory).catch(() => {});
  }, []);
  useEffect(() => {
    setError(null);
    setData(null);
    if (query.a && query.b) api.compare(query.a, query.b).then(setData).catch((e) => setError(e.message));
  }, [query.a, query.b]);

  const options = useMemo(() => history.filter((h) => h.tur === tur), [history, tur]);

  return (
    <div>
      <PageHeader eyebrow="Kayıtlı kullanıcı" icon={<LuGitCompare />} title="Analiz Karşılaştırma" subtitle="Aynı türdeki iki analizini yan yana incele." />
      <div className="card filters">
        <TypeFilter withAll={false} value={tur} onChange={(v) => { setTur(v); setA(""); setB(""); }} />
        <select value={a} onChange={(e) => setA(e.target.value)} aria-label="Birinci analiz">
          <option value="">1. analiz seç</option>
          {options.map((h) => (
            <option key={h.analiz_id} value={h.analiz_id}>#{h.analiz_id} · {formatDate(h.tarih)}</option>
          ))}
        </select>
        <select value={b} onChange={(e) => setB(e.target.value)} aria-label="İkinci analiz">
          <option value="">2. analiz seç</option>
          {options.map((h) => (
            <option key={h.analiz_id} value={h.analiz_id}>#{h.analiz_id} · {formatDate(h.tarih)}</option>
          ))}
        </select>
        <button className="btn btn-primary btn-sm" disabled={!a || !b || a === b} onClick={() => navigate(`/karsilastir?a=${a}&b=${b}`)}>
          Karşılaştır
        </button>
      </div>
      {error && <Notice kind="error">{error}</Notice>}
      {query.a && query.b && !data && !error && <Spinner />}
      {data && (
        <div className="compare-grid">
          <CompareColumn a={data.a} />
          <CompareColumn a={data.b} />
        </div>
      )}
    </div>
  );
}

const formatDay = (iso) =>
  iso ? new Date(iso).toLocaleDateString("tr-TR", { day: "numeric", month: "long", year: "numeric" }) : "-";

function EmailChange({ current, onChanged }) {
  const { setUser } = useAuth();
  const [open, setOpen] = useState(false);
  const [email, setEmail] = useState("");
  const [pw, setPw] = useState("");
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState(null);

  const close = () => {
    setOpen(false);
    setEmail("");
    setPw("");
  };

  const submit = async (e) => {
    e.preventDefault();
    setMsg(null);
    setBusy(true);
    try {
      const u = await api.changeEmail(email, pw);
      onChanged(u.e_posta);
      setUser((prev) => (prev ? { ...prev, e_posta: u.e_posta } : prev));
      close();
      setMsg({ kind: "ok", text: "E-posta adresin güncellendi. Bundan sonra yeni adresinle giriş yapacaksın." });
    } catch (err) {
      setMsg({ kind: "error", text: err.message });
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="email-change">
      {!open ? (
        <button className="btn btn-ghost btn-sm" onClick={() => { setMsg(null); setOpen(true); }}>
          E-postayı değiştir
        </button>
      ) : (
        <form className="form settings-form" onSubmit={submit}>
          <label className="field-label" htmlFor="s-email">Yeni e-posta adresi</label>
          <input id="s-email" type="email" autoComplete="email" placeholder={current} value={email} onChange={(e) => setEmail(e.target.value)} required />
          <label className="field-label" htmlFor="s-email-pw">Onaylamak için parolanı gir</label>
          <input id="s-email-pw" type="password" autoComplete="current-password" value={pw} onChange={(e) => setPw(e.target.value)} required />
          {msg && <Notice kind={msg.kind}>{msg.text}</Notice>}
          <div className="settings-actions">
            <button className="btn btn-primary" disabled={busy}>
              {busy ? "Kaydediliyor..." : "Kaydet"}
            </button>
            <button type="button" className="btn btn-ghost" onClick={() => { close(); setMsg(null); }}>
              Vazgeç
            </button>
          </div>
        </form>
      )}
      {!open && msg && <Notice kind={msg.kind}>{msg.text}</Notice>}
    </div>
  );
}

function PasswordSection() {
  const [cur, setCur] = useState("");
  const [pw, setPw] = useState("");
  const [pw2, setPw2] = useState("");
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState(null);

  const submit = async (e) => {
    e.preventDefault();
    setMsg(null);
    if (pw.length < 8) return setMsg({ kind: "error", text: "Yeni parola en az 8 karakter olmalıdır." });
    if (pw !== pw2) return setMsg({ kind: "error", text: "Yeni parolalar birbiriyle eşleşmiyor." });
    setBusy(true);
    try {
      await api.changePassword(cur, pw);
      setCur("");
      setPw("");
      setPw2("");
      setMsg({ kind: "ok", text: "Parolan güncellendi. Diğer cihazlardaki oturumların kapatıldı." });
    } catch (err) {
      setMsg({ kind: "error", text: err.message });
    } finally {
      setBusy(false);
    }
  };

  return (
    <section className="card settings-section" aria-labelledby="s-pw">
      <div className="settings-head">
        <LuKeyRound aria-hidden />
        <div>
          <h2 id="s-pw">Parolayı değiştir</h2>
          <p className="small muted">Parolanı değiştirdiğinde diğer cihazlardaki oturumların kapatılır.</p>
        </div>
      </div>
      <form className="form settings-form" onSubmit={submit}>
        <label className="field-label" htmlFor="s-cur">Mevcut parola</label>
        <input id="s-cur" type="password" autoComplete="current-password" value={cur} onChange={(e) => setCur(e.target.value)} required />
        <label className="field-label" htmlFor="s-new">Yeni parola (en az 8 karakter)</label>
        <input id="s-new" type="password" autoComplete="new-password" value={pw} onChange={(e) => setPw(e.target.value)} required />
        <label className="field-label" htmlFor="s-new2">Yeni parola (tekrar)</label>
        <input id="s-new2" type="password" autoComplete="new-password" value={pw2} onChange={(e) => setPw2(e.target.value)} required />
        {msg && <Notice kind={msg.kind}>{msg.text}</Notice>}
        <button className="btn btn-primary" disabled={busy}>
          {busy ? "Güncelleniyor..." : "Parolayı güncelle"}
        </button>
      </form>
    </section>
  );
}

function DeleteAccountSection() {
  const { setUser } = useAuth();
  const [open, setOpen] = useState(false);
  const [pw, setPw] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);

  const submit = async (e) => {
    e.preventDefault();
    setError(null);
    setBusy(true);
    try {
      await api.deleteAccount(pw);
      setUser(null);
      navigate("/");
    } catch (err) {
      setError(err.message);
      setBusy(false);
    }
  };

  return (
    <section className="card settings-section danger-zone" aria-labelledby="s-del">
      <div className="settings-head">
        <LuTrash2 aria-hidden />
        <div>
          <h2 id="s-del">Hesabı sil</h2>
          <p className="small muted">
            Hesabın, analiz geçmişin ve favorilerin kalıcı olarak silinir. Bu işlem geri alınamaz.
          </p>
        </div>
      </div>
      {!open ? (
        <button className="btn btn-ghost danger" onClick={() => setOpen(true)}>
          Hesabımı sil
        </button>
      ) : (
        <form className="form settings-form" onSubmit={submit}>
          <label className="field-label" htmlFor="s-del-pw">Onaylamak için parolanı gir</label>
          <input id="s-del-pw" type="password" autoComplete="current-password" value={pw} onChange={(e) => setPw(e.target.value)} required />
          {error && <Notice kind="error">{error}</Notice>}
          <div className="settings-actions">
            <button className="btn btn-danger" disabled={busy}>
              {busy ? "Siliniyor..." : "Hesabımı kalıcı olarak sil"}
            </button>
            <button type="button" className="btn btn-ghost" onClick={() => { setOpen(false); setPw(""); setError(null); }}>
              Vazgeç
            </button>
          </div>
        </form>
      )}
    </section>
  );
}

export function Settings() {
  const { logout } = useAuth();
  const [acc, setAcc] = useState(null);
  const [error, setError] = useState(null);
  useEffect(() => {
    api.account().then(setAcc).catch((e) => setError(e.message));
  }, []);
  return (
    <div className="settings-page">
      <PageHeader eyebrow="Hesap" icon={<LuSettings />} title="Ayarlar" subtitle="Hesap bilgilerini ve güvenlik ayarlarını yönet." />
      {error && <Notice kind="error">{error}</Notice>}
      {!acc && !error && <Spinner />}
      {acc && (
        <>
          <section className="card settings-section" aria-labelledby="s-profile">
            <div className="settings-head">
              <LuUser aria-hidden />
              <div>
                <h2 id="s-profile">Profil</h2>
                <p className="small muted">Hesabına ait temel bilgiler.</p>
              </div>
            </div>
            <div className="profile-row">
              <span className="avatar avatar-lg" aria-hidden>
                {(acc.e_posta || "?")[0].toUpperCase()}
              </span>
              <div>
                <div className="profile-email">{acc.e_posta}</div>
                <div className="small muted">Üyelik tarihi: {formatDay(acc.olusturma_tarihi)}</div>
              </div>
            </div>
            <EmailChange current={acc.e_posta} onChanged={(e) => setAcc((a) => ({ ...a, e_posta: e }))} />
            <div className="stat-row">
              <Link to="/gecmis" className="stat">
                <strong>{acc.analiz_sayisi}</strong>
                <span>Kayıtlı analiz</span>
              </Link>
              <Link to="/favoriler" className="stat">
                <strong>{acc.favori_sayisi}</strong>
                <span>Favori</span>
              </Link>
            </div>
          </section>

          <PasswordSection />

          <section className="card settings-section" aria-labelledby="s-privacy">
            <div className="settings-head">
              <LuShieldCheck aria-hidden />
              <div>
                <h2 id="s-privacy">Gizlilik</h2>
                <p className="small">
                  Analiz ettiğin metin ve görseller 24 saat sonra, analiz özetlerin 180 gün sonra otomatik olarak
                  silinir. Ayrıntılar için <Link to="/hakkinda">Hakkında</Link> sayfasına bakabilirsin.
                </p>
              </div>
            </div>
          </section>

          <section className="card settings-section" aria-labelledby="s-session">
            <div className="settings-head">
              <LuLogOut aria-hidden />
              <div className="settings-grow">
                <h2 id="s-session">Oturum</h2>
                <p className="small muted">Bu cihazdaki oturumunu kapat.</p>
              </div>
              <button className="btn btn-ghost" onClick={async () => { await logout(); navigate("/"); }}>
                Çıkış yap
              </button>
            </div>
          </section>

          <DeleteAccountSection />
        </>
      )}
    </div>
  );
}
