// Başlangıç (slayt 18), giriş (slayt 24) ve kayıt (slayt 25) ekranları.
import { useState } from "react";
import { LuArrowRight, LuFileText, LuImage, LuScanSearch, LuUser } from "react-icons/lu";
import { api } from "../api";
import { useAuth } from "../auth";
import { Logo, Notice } from "../components/ui";
import { Link, navigate } from "../router";

function Illustration() {
  return (
    <div className="illus" aria-hidden>
      <div className="illus-card a">
        <LuFileText />
      </div>
      <div className="illus-card b">
        <LuImage />
      </div>
      <div className="illus-lens">
        <LuScanSearch />
      </div>
    </div>
  );
}

function AuthFrame({ children }) {
  return (
    <div className="auth-bg">
      <div className="auth-card">
        <div className="auth-left">
          <Logo />
          <p className="auth-tag">Açıklanabilir Çok Modlu Yapay İçerik Tespit ve Doğrulama Platformu</p>
          <Illustration />
        </div>
        <div className="auth-right">{children}</div>
      </div>
      <p className="small muted center">BİL493 Bitirme Projesi prototipi · Başkent Üniversitesi</p>
    </div>
  );
}

export function Landing() {
  const { setGuest } = useAuth();
  return (
    <AuthFrame>
      <div className="eyebrow center">AI Sentinel'e hoş geldin</div>
      <h2 className="center">Devam Et</h2>
      <p className="muted center small">AI Sentinel'i nasıl kullanmak istersiniz?</p>
      <button className="btn btn-primary btn-block" onClick={() => navigate("/giris")}>
        <LuUser aria-hidden /> Giriş Yap
      </button>
      <button
        className="btn btn-ghost btn-block"
        onClick={() => {
          setGuest(true);
          navigate("/");
        }}
      >
        Misafir Olarak Devam Et <LuArrowRight aria-hidden />
      </button>
      <p className="small center">
        Hesabın yok mu? <Link to="/kayit">Kayıt Ol</Link>
      </p>
    </AuthFrame>
  );
}

export function Login() {
  const { login } = useAuth();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);

  const submit = async (e) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await login(email, password);
      navigate("/");
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <AuthFrame>
      <h2>Giriş Yap</h2>
      <p className="muted small">Geçmiş analizlerine ve favorilerine erişmek için giriş yap.</p>
      <form onSubmit={submit} className="form">
        <label className="field-label" htmlFor="email">E-posta</label>
        <input id="email" type="email" autoComplete="username" value={email} onChange={(e) => setEmail(e.target.value)} required />
        <label className="field-label" htmlFor="pw">Parola</label>
        <input id="pw" type="password" autoComplete="current-password" value={password} onChange={(e) => setPassword(e.target.value)} required />
        {error && <Notice kind="error">{error}</Notice>}
        <button className="btn btn-primary btn-block" disabled={busy}>
          {busy ? "Giriş yapılıyor..." : "Giriş Yap"}
        </button>
      </form>
      <p className="small center">
        Hesabın yok mu? <Link to="/kayit">Kayıt Ol</Link> · <Link to="/">Geri dön</Link>
      </p>
    </AuthFrame>
  );
}

export function Register() {
  const { login } = useAuth();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [password2, setPassword2] = useState("");
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);

  const submit = async (e) => {
    e.preventDefault();
    setError(null);
    if (password.length < 8) return setError("Parola en az 8 karakter olmalıdır.");
    if (password !== password2) return setError("Parolalar eşleşmiyor.");
    setBusy(true);
    try {
      await api.register(email, password);
      await login(email, password); // kayıt sonrası doğrudan giriş (slayt 26)
      navigate("/");
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <AuthFrame>
      <h2>Kayıt Ol</h2>
      <p className="muted small">Analizlerini kaydetmek, favorilere eklemek ve rapor indirmek için hesap oluştur.</p>
      <form onSubmit={submit} className="form">
        <label className="field-label" htmlFor="r-email">E-posta</label>
        <input id="r-email" type="email" autoComplete="username" value={email} onChange={(e) => setEmail(e.target.value)} required />
        <label className="field-label" htmlFor="r-pw">Parola (en az 8 karakter)</label>
        <input id="r-pw" type="password" autoComplete="new-password" value={password} onChange={(e) => setPassword(e.target.value)} required />
        <label className="field-label" htmlFor="r-pw2">Parola (tekrar)</label>
        <input id="r-pw2" type="password" autoComplete="new-password" value={password2} onChange={(e) => setPassword2(e.target.value)} required />
        {error && <Notice kind="error">{error}</Notice>}
        <button className="btn btn-primary btn-block" disabled={busy}>
          {busy ? "Hesap oluşturuluyor..." : "Hesap Oluştur"}
        </button>
      </form>
      <p className="small center">
        Zaten hesabın var mı? <Link to="/giris">Giriş Yap</Link>
      </p>
    </AuthFrame>
  );
}
