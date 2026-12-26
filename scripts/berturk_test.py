"""
BERTurk kurulum ve bellek testi.

1) dbmdz/bert-base-turkish-cased modelini indirir (~440 MB, Hugging Face önbelleğine; bir kez).
2) Türkçe bir cümleyi tokenlara ayırır ve modeli GPU'da çalıştırır.
3) Bu ekran kartında eğitimin hangi ayarlarla belleğe sığdığını ölçer ve
   train_transformer.py için önerilen komutu yazdırır.

Çalıştırma:  berturk_kur.bat   (veya .venv etkinken: python scripts\\berturk_test.py)
"""
import os
import sys
import time

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")  # "yeni başlatılan ağırlıklar" uyarısı beklenen bir durumdur
os.environ.setdefault("USE_HUB_KERNELS", "NO")  # transformers 5: Hub'dan "kernel" kodu indirip çalıştırmayı kapat

import torch  # noqa: E402
from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402

NAME = "dbmdz/bert-base-turkish-cased"
CUMLE = "Yapay zekâ tarafından üretilen metinlerin tespiti, Türkçe gibi eklemeli dillerde ayrı bir zorluk taşır."


def main():
    print("=" * 64)
    print(" BERTurk kurulum ve bellek testi")
    print("=" * 64)
    print(f"PyTorch {torch.__version__}")
    cuda = torch.cuda.is_available()
    dev = torch.device("cuda" if cuda else "cpu")
    if cuda:
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {props.name}  ({props.total_memory / 1e9:.1f} GB)")
    else:
        print("UYARI: GPU bulunamadı; eğitim CPU'da çok yavaş olur.")

    print(f"\n[1/3] {NAME} indiriliyor / yükleniyor (ilk seferde ~440 MB)...")
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(NAME)
    model = AutoModelForSequenceClassification.from_pretrained(NAME, num_labels=3).to(dev)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"      Tamam ({time.time() - t0:.0f} sn). Parametre sayısı: {n_params:.0f} milyon")

    print("\n[2/3] Türkçe tokenizer ve model testi")
    enc = tok(CUMLE, return_tensors="pt")
    pieces = tok.convert_ids_to_tokens(enc["input_ids"][0])
    print(f"      Cümle : {CUMLE}")
    print(f"      Tokenlar ({len(pieces)}): {' '.join(pieces)}")
    model.eval()
    with torch.no_grad():
        logits = model(**{k: v.to(dev) for k, v in enc.items()}).logits
    print(f"      Model çıktısı (henüz eğitilmemiş 3 sınıflı başlık): {logits.softmax(-1)[0].cpu().numpy().round(3)}")
    print("      Not: Sınıflandırma katmanı rastgele başlatıldığı için bu skorların anlamı yok; eğitimden sonra anlamlı olur.")

    if not cuda:
        print("\nGPU olmadığı için bellek testi atlandı.")
        return

    print("\n[3/3] Eğitim bellek testi (her ayar için 1 eğitim adımı)")
    amp = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    model.train()
    optim = torch.optim.AdamW(model.parameters(), lr=2e-5)
    loss_fn = torch.nn.CrossEntropyLoss()
    trials = [(2, 256), (4, 256), (8, 256), (2, 512), (4, 512), (8, 512)]
    fits = []
    for bs, L in trials:
        ids = mask = y = out = None
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            ids = torch.randint(1000, 30000, (bs, L), device=dev)
            mask = torch.ones_like(ids)
            y = torch.randint(0, 3, (bs,), device=dev)
            with torch.autocast("cuda", dtype=amp):
                out = model(input_ids=ids, attention_mask=mask).logits
            loss_fn(out.float(), y).backward()
            optim.step()
            optim.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() / 1e9
            fits.append((bs, L, peak))
            print(f"      batch={bs:<2} max-len={L:<4} -> SIĞIYOR   (tepe bellek {peak:.2f} GB)")
        except torch.cuda.OutOfMemoryError:
            optim.zero_grad(set_to_none=True)
            print(f"      batch={bs:<2} max-len={L:<4} -> SIĞMIYOR (bellek yetersiz)")
        finally:
            ids = mask = y = out = None  # başarısız denemenin hesap grafiği bellekte kalmasın
            torch.cuda.empty_cache()

    total = torch.cuda.get_device_properties(0).total_memory / 1e9
    safe = [f for f in fits if f[2] < total * 0.85]  # %15 pay bırak
    print("\n" + "=" * 64)
    if not safe:
        print("Bu kartta eğitim belleğe sığmıyor. Eğitimi RTX 4070'li bilgisayarda yapın.")
    else:
        best512 = [f for f in safe if f[1] == 512]
        bs, L, _ = max(best512 or safe, key=lambda f: (f[1], f[0]))
        accum = max(1, 16 // bs)
        extra = f" --batch-size {bs} --grad-accum {accum}" + (f" --max-len {L}" if L != 512 else "")
        print("Önerilen eğitim komutu (CSV hazırlandıktan sonra):")
        print(f"  python training\\text\\train_transformer.py{extra}")
        if L != 512:
            print("  (512 token sığmadığı için 256 ile eğitilecek; daha uzun metinlerin sonu modele girmez.)")
    print("BERTurk bu bilgisayarda kullanıma hazır.")
    print("=" * 64)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # kullanıcıya anlaşılır mesaj
        print(f"\n[HATA] {type(exc).__name__}: {exc}")
        print("Bu satırın ekran görüntüsünü gönderin.")
        sys.exit(1)
