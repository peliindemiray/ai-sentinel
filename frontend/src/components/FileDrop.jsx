// Dosya seçme / sürükle-bırak alanı. İstemci tarafı kontrol yalnız kullanıcıya hızlı geri bildirim içindir;
// asıl doğrulama (gerçek dosya türü, boyut, açılabilirlik) sunucuda yapılır (FR-19).
import { useRef, useState } from "react";
import { LuCloudUpload, LuX } from "react-icons/lu";

export default function FileDrop({ accept, hint, maxBytes, file, onFile, preview }) {
  const input = useRef(null);
  const [drag, setDrag] = useState(false);
  const [err, setErr] = useState(null);

  const take = (f) => {
    setErr(null);
    if (!f) return;
    if (maxBytes && f.size > maxBytes) {
      setErr(`Dosya çok büyük (${(f.size / 1e6).toFixed(1)} MB). En fazla ${(maxBytes / 1e6).toFixed(0)} MB.`);
      return;
    }
    onFile(f);
  };

  return (
    <div>
      <div
        className={`drop ${drag ? "drag" : ""}`}
        onClick={() => input.current?.click()}
        onDragOver={(e) => {
          e.preventDefault();
          setDrag(true);
        }}
        onDragLeave={() => setDrag(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDrag(false);
          take(e.dataTransfer.files[0]);
        }}
        role="button"
        tabIndex={0}
        onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && input.current?.click()}
      >
        <input ref={input} type="file" accept={accept} hidden onChange={(e) => take(e.target.files[0])} />
        {file ? (
          <div className="drop-file">
            {preview && <img src={preview} alt="Seçilen görsel" className="drop-preview" />}
            <div>
              <strong>{file.name}</strong>
              <div className="small muted">{(file.size / 1e6).toFixed(2)} MB</div>
            </div>
            <button
              className="icon-btn"
              aria-label="Dosyayı kaldır"
              onClick={(e) => {
                e.stopPropagation();
                onFile(null);
              }}
            >
              <LuX />
            </button>
          </div>
        ) : (
          <>
            <div className="drop-icon">
              <LuCloudUpload aria-hidden />
            </div>
            <strong>Dosya seçmek için tıklayın veya sürükleyip bırakın</strong>
            <div className="small muted">{hint}</div>
          </>
        )}
      </div>
      {err && <div className="field-error">{err}</div>}
    </div>
  );
}
