// İki düzen: misafir için üst menü (mockup slayt 19-21), üye için sol menü (slayt 27-31).
import { FEATURES } from "../features";
import {
  LuFileSearch, LuGitCompare, LuHeart, LuHistory, LuHouse, LuInfo, LuLogOut, LuSettings, LuSparkles, LuUser,
} from "react-icons/lu";
import { useAuth } from "../auth";
import { Link, navigate } from "../router";
import { Logo } from "./ui";

function Footer() {
  return (
    <footer className="footer">
      © 2026 AI Sentinel · BİL493 Bitirme Projesi prototipi · Sonuçlar olasılıksal tahmindir, kesin köken kanıtı değildir.
    </footer>
  );
}

export function GuestLayout({ path, children }) {
  const { setGuest } = useAuth();
  const nav = [
    ["/", "Ana Sayfa"],
    ["/analiz", "Analiz"],
    ["/hakkinda", "Hakkında"],
  ];
  return (
    <div className="guest-shell">
      <header className="topbar">
        <div className="topbar-inner">
          <Logo />
          <nav className="topnav" aria-label="Ana menü">
            {nav.map(([to, label]) => (
              <Link key={to} to={to} className={path === to ? "active" : ""}>
                {label}
              </Link>
            ))}
          </nav>
          <div className="topbar-right">
            <span className="pill">
              <LuUser aria-hidden /> Misafir Modu
            </span>
            <button
              className="btn btn-ghost btn-sm"
              onClick={() => {
                setGuest(false);
                navigate("/giris");
              }}
            >
              Giriş Yap
            </button>
          </div>
        </div>
      </header>
      <main className="container">{children}</main>
      <Footer />
    </div>
  );
}

export function MemberLayout({ path, children }) {
  const { user, logout } = useAuth();
  const items = [
    ["/", "Ana Sayfa", LuHouse],
    ["/analiz", "İçerik Analizi", LuFileSearch],
    ["/gecmis", "Analiz Geçmişi", LuHistory],
    ["/favoriler", "Favoriler", LuHeart],
    ...(FEATURES.karsilastir ? [["/karsilastir", "Karşılaştır", LuGitCompare]] : []),
    ["/hakkinda", "Hakkında", LuInfo],
    ["/ayarlar", "Ayarlar", LuSettings],
  ];
  const active = (to) => (to === "/" ? path === "/" : path.startsWith(to));
  return (
    <div className="member-shell">
      <aside className="sidebar">
        <Logo />
        <nav aria-label="Üye menüsü">
          {items.map(([to, label, Icon]) => (
            <Link key={to} to={to} className={`side-link ${active(to) ? "active" : ""}`}>
              <Icon aria-hidden /> {label}
            </Link>
          ))}
        </nav>
        <button
          className="side-link logout"
          onClick={async () => {
            await logout();
            navigate("/");
          }}
        >
          <LuLogOut aria-hidden /> Çıkış Yap
        </button>
      </aside>
      <div className="member-main">
        <header className="member-top">
          <span className="muted small">
            <LuSparkles aria-hidden /> Açıklanabilir içerik analizi
          </span>
          <span className="avatar" title={user?.e_posta}>
            {(user?.e_posta || "?")[0].toUpperCase()}
          </span>
        </header>
        <main className="container">{children}</main>
        <Footer />
      </div>
    </div>
  );
}
