"""Blind manual content review of the AI Sentinel CLIP pilot.
Usage: python manual_review_gui.py
Run from AI-Sentinel-Image. No CLIP inference, network, or changes to dataset/models.
"""
import argparse
import csv
from pathlib import Path

CATEGORIES = [
    ("human", "İnsan / portre"),
    ("animal", "Hayvan"),
    ("nature", "Doğa / manzara"),
    ("object", "Nesne / ürün"),
    ("architecture", "Mimari / şehir"),
    ("food", "Yemek / içecek"),
    ("transport", "Taşıt"),
    ("other", "Diğer / soyut"),
    ("uncertain", "Belirsiz / çoklu içerik"),
]
VALID = {k for k, _ in CATEGORIES}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        first = f.readline()
        f.seek(0)
        delimiter = ";" if first.count(";") > first.count(",") else ","
        return list(csv.DictReader(f, delimiter=delimiter))


def review_data(folder, root):
    review = read_csv(folder / "manual_review.csv")
    predictions = read_csv(folder / "predictions.csv")
    if not review or not predictions:
        raise ValueError("Empty review or prediction CSV")
    # Only use paths and identifiers; never display CLIP's predictions or Real/AI labels.
    paths = {str(r["id"]).strip(): (root / r["path"]).resolve() for r in predictions}
    items = []
    ids = set()
    for r in review:
        i = str(r["id"]).strip()
        if i in ids or i not in paths:
            raise ValueError(f"Duplicate/unknown review ID: {i}")
        ids.add(i)
        category = (r.get("manual_category") or "").strip().lower()
        if category and category not in VALID:
            raise ValueError(f"Invalid manual category: {category}")
        items.append({"id": i, "path": paths[i], "manual_category": category,
                      "notes": r.get("notes") or ""})
    output = folder / "manual_review_labeled.csv"
    if output.exists():
        previous = read_csv(output)
        if len(previous) != len(items) or {r["id"] for r in previous} != ids:
            raise ValueError("Saved review IDs do not match original. Do not overwrite.")
        old = {r["id"]: r for r in previous}
        for item in items:
            r = old[item["id"]]
            category = (r.get("manual_category") or "").strip().lower()
            if category and category not in VALID:
                raise ValueError(f"Invalid saved category: {category}")
            item["manual_category"] = category
            item["notes"] = r.get("notes") or ""
    return items, output


def save(items, output):
    temp = output.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "manual_category", "notes"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(items)
    temp.replace(output)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--review", default="results/content_audit_pilot")
    p.add_argument("--data", default="dataset_expanded_split")
    args = p.parse_args()
    items, output = review_data(Path(args.review).resolve(), Path(args.data).resolve())

    import tkinter as tk
    from tkinter import ttk, messagebox
    from PIL import Image, ImageOps, ImageTk

    navy = "#1f3a5f"
    bg = "#f1f5fa"
    muted = "#54657a"
    root = tk.Tk()
    root.title("AI Sentinel | İçerik doğrulama")
    root.configure(bg=bg)
    root.geometry("1080x820")
    root.minsize(700, 580)
    current = next((j for j, it in enumerate(items) if not it["manual_category"]), 0)
    photo = None
    image_ok = False
    resize_job = None

    header = tk.Frame(root, bg=navy, padx=20, pady=14)
    header.pack(fill="x")
    tk.Label(header, text="AI Sentinel   •   İçerik doğrulama", bg=navy, fg="white",
             font=("Segoe UI", 19, "bold")).pack(anchor="w")
    progress_text = tk.Label(header, bg=navy, fg="#dce8f7", font=("Segoe UI", 11))
    progress_text.pack(anchor="w", pady=(4, 0))
    progress = ttk.Progressbar(header, maximum=len(items))
    progress.pack(fill="x", pady=(8, 0))

    instruction = tk.Label(root, text="Görselin baskın içeriğini seç. Birden fazla eşit baskın içerik varsa Belirsiz seç.",
                           bg=bg, fg=navy, font=("Segoe UI", 11), wraplength=820)
    instruction.pack(pady=(12, 4))
    caption = tk.Label(root, bg=bg, fg=muted, font=("Segoe UI", 11, "bold"))
    caption.pack()
    image_frame = tk.Frame(root, bg="#dfe8f4", padx=8, pady=8)
    image_frame.pack(fill="both", expand=True, padx=22, pady=10)
    # Canvas avoids image size changing layout geometry.
    canvas = tk.Canvas(image_frame, bg="#dfe8f4", highlightthickness=0, width=500, height=300)
    canvas.pack(fill="both", expand=True)

    buttons_frame = tk.Frame(root, bg=bg)
    buttons_frame.pack(fill="x", padx=22)
    buttons = {}
    for j, (category, title) in enumerate(CATEGORIES):
        b = tk.Button(buttons_frame, text=f"{j+1}   {title}", bg="white", fg=navy,
                      font=("Segoe UI", 11, "bold"), bd=1, relief="solid",
                      cursor="hand2", activebackground="#d2e0f3",
                      command=lambda c=category: mark(c))
        b.grid(row=j//3, column=j%3, sticky="ew", padx=4, pady=4, ipady=6)
        buttons_frame.columnconfigure(j%3, weight=1)
        buttons[category] = b

    bottom = tk.Frame(root, bg=bg)
    bottom.pack(fill="x", padx=22, pady=(8, 13))
    status = tk.Label(bottom, text="", bg=bg, fg=muted, font=("Segoe UI", 10))
    status.pack(side="left")
    tk.Button(bottom, text="Sonraki →", command=lambda: move(1), padx=14).pack(side="right", padx=(5, 0))
    tk.Button(bottom, text="← Önceki", command=lambda: move(-1), padx=14).pack(side="right")
    tk.Button(bottom, text="İlk boş", command=lambda: go_unlabeled(), padx=14).pack(side="right", padx=6)

    def display_image():
        nonlocal photo, image_ok
        canvas.delete("all")
        w = max(100, canvas.winfo_width())
        h = max(100, canvas.winfo_height())
        try:
            with Image.open(items[current]["path"]) as source:
                im = ImageOps.exif_transpose(source).convert("RGB")
                im.thumbnail((max(80, w-16), max(80, h-16)), Image.Resampling.LANCZOS)
                photo = ImageTk.PhotoImage(im)
            canvas.create_image(w//2, h//2, image=photo)
            image_ok = True
        except Exception:
            photo = None
            image_ok = False
            canvas.create_text(w//2, h//2, text="Görsel açılamadı. Etiketlemeden Sonraki'ye geç.",
                               width=max(80,w-36), fill=navy, font=("Segoe UI", 12))
        for b in buttons.values():
            b.configure(state="normal" if image_ok else "disabled")

    def refresh():
        item = items[current]
        done = sum(bool(i["manual_category"]) for i in items)
        progress["value"] = done
        progress_text.configure(text=f"{done} / {len(items)} etiketlendi   •   %{done*100/len(items):.0f}")
        label = next((title for k,title in CATEGORIES if k==item["manual_category"]), "Henüz seçilmedi")
        caption.configure(text=f"Görsel {current+1}/{len(items)}  •  ID {item['id']}  •  {label}")
        for k,b in buttons.items():
            selected = item["manual_category"] == k
            b.configure(bg=navy if selected else "white", fg="white" if selected else navy)
        display_image()

    def go_unlabeled():
        nonlocal current
        j = next((j for j,it in enumerate(items) if not it["manual_category"]), None)
        if j is None:
            messagebox.showinfo("Tamamlandı", f"Tüm {len(items)} görsel etiketlendi.\nDosya:\n{output}")
            return
        current = j
        refresh()

    def move(direction):
        nonlocal current
        current = max(0, min(len(items)-1, current+direction))
        refresh()

    def mark(category):
        nonlocal current
        if not image_ok:
            return
        old = items[current]["manual_category"]
        items[current]["manual_category"] = category
        try:
            save(items, output)
        except Exception as e:
            items[current]["manual_category"] = old
            messagebox.showerror("Kayıt başarısız", str(e) + "\nCSV Excel'de açıksa kapatıp tekrar dene.")
            return
        status.configure(text="Kaydedildi • Çıkıp sonra devam edebilirsin")
        if current < len(items)-1:
            current += 1
            refresh()
        else:
            refresh()
            go_unlabeled()

    def resize(_event):
        nonlocal resize_job
        if resize_job is not None:
            root.after_cancel(resize_job)
        resize_job = root.after(120, display_image)

    for j,(category,_) in enumerate(CATEGORIES):
        root.bind(str(j+1), lambda e,c=category: mark(c))
    root.bind("<Left>", lambda e: move(-1))
    root.bind("<Right>", lambda e: move(1))
    canvas.bind("<Configure>", resize)
    root.update_idletasks()
    refresh()
    root.mainloop()
    print("Review file:", output)


if __name__ == "__main__":
    main()
