// Küçük hash tabanlı yönlendirici (#/analiz, #/gecmis/12 ...).
// Uygulama küçük olduğu için ek kütüphane (react-router) yerine ~40 satırlık kendi çözümümüz.
// Hash kullanıldığı için sayfa yenilense de sunucu tarafında ayar gerekmez.
import { useEffect, useState } from "react";

function parse() {
  const raw = window.location.hash.replace(/^#/, "") || "/";
  const [path, query = ""] = raw.split("?");
  return { path, query: Object.fromEntries(new URLSearchParams(query)) };
}

export function useRoute() {
  const [route, setRoute] = useState(parse);
  useEffect(() => {
    const onChange = () => {
      setRoute(parse());
      window.scrollTo(0, 0);
    };
    window.addEventListener("hashchange", onChange);
    return () => window.removeEventListener("hashchange", onChange);
  }, []);
  return route;
}

export function navigate(to) {
  window.location.hash = to;
}

// "/gecmis/:id" kalıbını eşleştirir; eşleşirse parametreleri döndürür
export function match(pattern, path) {
  const p = pattern.split("/");
  const s = path.split("/");
  if (p.length !== s.length) return null;
  const params = {};
  for (let i = 0; i < p.length; i++) {
    if (p[i].startsWith(":")) params[p[i].slice(1)] = decodeURIComponent(s[i]);
    else if (p[i] !== s[i]) return null;
  }
  return params;
}

export function Link({ to, children, className, ...rest }) {
  return (
    <a href={"#" + to} className={className} {...rest}>
      {children}
    </a>
  );
}
