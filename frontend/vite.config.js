import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Geliştirme sırasında /api istekleri FastAPI sunucusuna (8000) yönlendirilir.
// Böylece tarayıcı açısından aynı kaynak (same-origin) olur; oturum çerezi sorunsuz çalışır.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: { "/api": "http://127.0.0.1:8000" },
  },
});
