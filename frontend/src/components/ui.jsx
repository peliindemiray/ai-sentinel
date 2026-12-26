// Küçük, tekrar kullanılan arayüz parçaları.
import { LuCircleCheck, LuInfo, LuLoaderCircle, LuShieldCheck, LuTriangleAlert } from "react-icons/lu";
import { Link } from "../router";

export function Logo({ to = "/" }) {
  return (
    <Link to={to} className="logo">
      <LuShieldCheck aria-hidden /> <span>AI Sentinel</span>
    </Link>
  );
}

export function Eyebrow({ icon, children }) {
  return (
    <div className="eyebrow">
      {icon} {children}
    </div>
  );
}

export function PageHeader({ eyebrow, title, subtitle, icon }) {
  return (
    <header className="page-header">
      {eyebrow && <Eyebrow icon={icon}>{eyebrow}</Eyebrow>}
      <h1>{title}</h1>
      {subtitle && <p className="muted">{subtitle}</p>}
    </header>
  );
}

const NOTICE_ICONS = { info: LuInfo, warn: LuTriangleAlert, error: LuTriangleAlert, ok: LuCircleCheck };

export function Notice({ kind = "info", children }) {
  const Icon = NOTICE_ICONS[kind];
  return (
    <div className={`notice notice-${kind}`} role={kind === "error" ? "alert" : "status"}>
      <Icon aria-hidden className="notice-icon" />
      <div>{children}</div>
    </div>
  );
}

export function Spinner({ label = "Yükleniyor..." }) {
  return (
    <div className="spinner" role="status">
      <LuLoaderCircle className="spin" aria-hidden /> {label}
    </div>
  );
}

export function EmptyState({ icon, title, text, action }) {
  return (
    <div className="card empty">
      <div className="empty-icon">{icon}</div>
      <h3>{title}</h3>
      {text && <p className="muted">{text}</p>}
      {action}
    </div>
  );
}

export function StatusBadge({ status }) {
  const label = { basarili: "Başarılı", kismi: "Kısmi", basarisiz: "Başarısız" }[status] || status;
  return <span className={`badge badge-${status}`}>{label}</span>;
}
