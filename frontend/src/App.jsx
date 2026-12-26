// Uygulama iskeleti: kullanıcının durumuna göre düzen seçer ve sayfayı yönlendirir.
import { FEATURES } from "./features";
import { useEffect, useState } from "react";
import { api } from "./api";
import { useAuth } from "./auth";
import { GuestLayout, MemberLayout } from "./components/Layout";
import { Notice, Spinner } from "./components/ui";
import About from "./pages/About";
import Analyze from "./pages/Analyze";
import { Landing, Login, Register } from "./pages/AuthPages";
import Home from "./pages/Home";
import { Compare, Detail, Favorites, History, Settings } from "./pages/MemberPages";
import { Link, match, navigate, useRoute } from "./router";

const MEMBER_ONLY = ["/gecmis", "/favoriler", "/karsilastir", "/ayarlar"];

export default function App() {
  const { user, guest, loading } = useAuth();
  const { path, query } = useRoute();
  const [status, setStatus] = useState(null);

  useEffect(() => {
    api.status().then(setStatus).catch(() => setStatus(null));
  }, [user]);

  if (loading) return <Spinner />;

  if (path === "/giris") return user ? (navigate("/"), null) : <Login />;
  if (path === "/kayit") return user ? (navigate("/"), null) : <Register />;
  if (!user && !guest) return <Landing />;

  const memberOnly = MEMBER_ONLY.some((p) => path === p || path.startsWith(p + "/"));
  let page;
  if (memberOnly && !user) {
    // FR-21: misafir üye işlevlerine erişemez; giriş/kayıt önerilir
    page = (
      <Notice kind="warn">
        Bu bölüm yalnızca kayıtlı kullanıcılar içindir. <Link to="/giris">Giriş yapın</Link> veya{" "}
        <Link to="/kayit">hesap oluşturun</Link>.
      </Notice>
    );
  } else if (path === "/") page = <Home status={status} />;
  else if (path === "/analiz") page = <Analyze query={query} status={status} />;
  else if (path === "/hakkinda") page = <About status={status} />;
  else if (path === "/gecmis") page = <History />;
  else if (match("/gecmis/:id", path)) page = <Detail id={match("/gecmis/:id", path).id} key={path} />;
  else if (path === "/favoriler") page = <Favorites />;
  else if (path === "/karsilastir" && FEATURES.karsilastir) page = <Compare query={query} />;
  else if (path === "/ayarlar") page = <Settings />;
  else page = <Notice kind="warn">Sayfa bulunamadı. <Link to="/">Ana sayfaya dön</Link></Notice>;

  const Layout = user ? MemberLayout : GuestLayout;
  return <Layout path={path}>{page}</Layout>;
}
