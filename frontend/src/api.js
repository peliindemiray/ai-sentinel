// Backend ile iletişim. Oturum httpOnly çerezde tutulur; JavaScript token'ı hiç görmez.
// Hatalar backend'in Türkçe "detail" mesajıyla fırlatılır ve arayüzde gösterilir (FR-20).

export class ApiError extends Error {
  constructor(message, status) {
    super(message);
    this.status = status;
  }
}

async function request(method, url, { json, form } = {}) {
  const opts = { method, credentials: "same-origin", headers: {} };
  if (json !== undefined) {
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(json);
  } else if (form) {
    opts.body = form;
  }
  let res;
  try {
    res = await fetch(url, opts);
  } catch {
    throw new ApiError("Sunucuya ulaşılamadı. Backend'in çalıştığından emin olun.", 0);
  }
  if (res.status === 204) return null;
  const isJson = (res.headers.get("content-type") || "").includes("application/json");
  const data = isJson ? await res.json() : await res.blob();
  if (!res.ok) {
    const msg = (isJson && data && data.detail) || `İstek başarısız (${res.status}).`;
    throw new ApiError(typeof msg === "string" ? msg : "İstek başarısız.", res.status);
  }
  return data;
}

const fileForm = (file) => {
  const fd = new FormData();
  fd.append("dosya", file);
  return fd;
};

const qs = (params) => {
  const s = new URLSearchParams(Object.entries(params).filter(([, v]) => v !== undefined && v !== null && v !== ""));
  const str = s.toString();
  return str ? "?" + str : "";
};

export const api = {
  status: () => request("GET", "/api/durum"),
  me: () => request("GET", "/api/auth/ben"),
  register: (e_posta, parola) => request("POST", "/api/auth/kayit", { json: { e_posta, parola } }),
  login: (e_posta, parola) => request("POST", "/api/auth/giris", { json: { e_posta, parola } }),
  logout: () => request("POST", "/api/auth/cikis"),

  analyzeText: (metin) => request("POST", "/api/analiz/metin", { json: { metin } }),
  analyzeImage: (file) => request("POST", "/api/analiz/gorsel", { form: fileForm(file) }),
  analyzePdf: (file) => request("POST", "/api/analiz/pdf", { form: fileForm(file) }),

  history: (filters = {}) => request("GET", "/api/analizler" + qs(filters)),
  detail: (id) => request("GET", `/api/analizler/${id}`),
  remove: (id) => request("DELETE", `/api/analizler/${id}`),
  compare: (a, b) => request("GET", `/api/analizler/karsilastir${qs({ a, b })}`),
  reportUrl: (id) => `/api/analizler/${id}/rapor.pdf`,

  favorites: (tur) => request("GET", "/api/favoriler" + qs({ tur })),
  addFavorite: (id) => request("PUT", `/api/favoriler/${id}`),
  removeFavorite: (id) => request("DELETE", `/api/favoriler/${id}`),

  account: () => request("GET", "/api/hesap"),
  changePassword: (mevcut_parola, yeni_parola) => request("PUT", "/api/hesap/parola", { json: { mevcut_parola, yeni_parola } }),
  changeEmail: (yeni_e_posta, parola) => request("PUT", "/api/hesap/e-posta", { json: { yeni_e_posta, parola } }),
  deleteAccount: (parola) => request("POST", "/api/hesap/sil", { json: { parola } }),
  samples: () => request("GET", "/api/ornekler"),
  sampleFile: (id) => request("GET", `/api/ornekler/${encodeURIComponent(id)}/dosya`),
};
