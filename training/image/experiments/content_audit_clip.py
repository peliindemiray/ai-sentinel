"""AI Sentinel: CLIP pilot / full dataset content audit (read only).
Run from AI-Sentinel-Image. Uses a fixed, pretrained CLIP checkpoint, not the AI detector.
"""
import argparse
import csv
import hashlib
import html
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

MODEL = "openai/clip-vit-base-patch32"
REVISION = "4cc56155249b33c56cf4c00db1cb66c4462cd17a"

# Subject (not authenticity or image medium). Fixed before the pilot.
PROMPTS = {
    "human": ["a portrait of a person", "people as the main subject", "a human face or human figure"],
    "animal": ["an animal as the main subject", "a pet or wild animal", "a close view of a bird or animal"],
    "nature": ["a natural landscape", "mountains, forest, sea or countryside scenery", "a nature scene dominated by vegetation or sky"],
    "object": ["an everyday object as the main subject", "a product or still life", "a close view of an inanimate object"],
    "architecture": ["a cityscape or street scene", "a building or architectural interior", "architecture as the main subject"],
    "food": ["food or a prepared meal", "a photograph or image of a dish", "food and drinks as the main subject"],
    "transport": ["a vehicle as the main subject", "a car, train, airplane or boat", "a means of transportation"],
    "other": ["an abstract pattern or texture", "a document, text or graphic design", "an abstract image without a clear main subject"],
}
LABELS = ["Real", "AI-Generated"]
CATEGORIES = list(PROMPTS) + ["uncertain"]


def write_csv(path, fields, records):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


def image_path(root, row):
    return (root / row["path"]).resolve()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="dataset_expanded_split")
    p.add_argument("--out", required=True)
    p.add_argument("--per-class", type=int, default=500, help="Random train-only pilot, per class")
    p.add_argument("--all", action="store_true", help="Full train/val/test audit; run only after pilot review")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--margin", type=float, default=0.02, help="Heuristic cosine score gap; not calibrated")
    args = p.parse_args()
    if args.per_class < 1 or args.batch_size < 1 or not 0 <= args.margin <= 2:
        p.error("Invalid parameters")
    root = Path(args.data).resolve()
    manifest = root / "manifest.csv"
    out = Path(args.out).resolve()
    if out.exists() and any(out.iterdir()):
        p.error("Output folder must be new or empty; no overwrite.")
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    groups = defaultdict(list)
    for row in rows:
        split, label = row["split"], int(row["label_id"])
        if split in ("train", "val", "test"):
            if label not in (0, 1):
                raise ValueError("Unexpected label")
            groups[split, label].append(row)
    rng = random.Random(args.seed)
    if args.all:
        selected = [r for s in ("train", "val", "test") for y in (0, 1) for r in groups[s, y]]
    else:
        selected = []
        for y in (0, 1):
            population = groups["train", y]
            if len(population) < args.per_class:
                raise ValueError("Not enough train samples")
            selected.extend(rng.sample(population, args.per_class))
    rng.shuffle(selected)
    if not selected:
        raise ValueError("No data")
    out.mkdir(parents=True, exist_ok=True)

    import torch
    import transformers
    from PIL import Image, ImageOps
    from transformers import CLIPModel, CLIPProcessor

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available. Use AI-Sentinel-Image GPU venv.")
    device = torch.device("cuda")
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    print("Selected:", len(selected), "images. Loading pretrained CLIP...", flush=True)
    processor = CLIPProcessor.from_pretrained(MODEL, revision=REVISION)
    model = CLIPModel.from_pretrained(MODEL, revision=REVISION, use_safetensors=True).to(device).eval()

    config = {
        "model": MODEL, "revision": REVISION, "transformers": transformers.__version__,
        "torch": str(torch.__version__), "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "parameters": vars(args), "prompts": PROMPTS, "selected_count": len(selected),
        "description": "Approximate dominant semantic subject; heuristic cosine margin, not probability. No AI authenticity inference."
    }
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    keys = list(PROMPTS)
    prompts = [t for k in keys for t in PROMPTS[k]]
    fields = ["id", "path", "split", "label_id", "label", "category", "top_category", "second_category",
              "top_cosine", "margin", "error"] + ["score_" + k for k in keys]
    results = []
    with torch.inference_mode():
        txt = processor(text=prompts, padding=True, return_tensors="pt")
        text_vectors = model.get_text_features(**{k: v.to(device) for k, v in txt.items()})
        text_vectors = torch.nn.functional.normalize(text_vectors.float(), dim=-1)
        # Keep 3 prompts per category and average their normalized cosine scores.
        assert all(len(PROMPTS[k]) == 3 for k in keys)
        with (out / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for start in range(0, len(selected), args.batch_size):
                batch = selected[start:start + args.batch_size]
                records, ims, good = [], [], []
                for i, r in enumerate(batch):
                    rec = {"id": start+i+1, "path": r["path"], "split": r["split"],
                           "label_id": r["label_id"], "label": LABELS[int(r["label_id"])], "error": ""}
                    records.append(rec)
                    try:
                        with Image.open(image_path(root, r)) as im:
                            ims.append(ImageOps.exif_transpose(im).convert("RGB"))
                        good.append(i)
                    except Exception as exc:
                        rec.update(category="error", error=str(exc))
                if ims:
                    inp = processor(images=ims, return_tensors="pt")
                    iv = model.get_image_features(pixel_values=inp["pixel_values"].to(device))
                    iv = torch.nn.functional.normalize(iv.float(), dim=-1)
                    scores = (iv @ text_vectors.T).reshape(len(ims), len(keys), 3).mean(dim=-1).cpu()
                    for i, score in zip(good, scores):
                        v, ix = score.topk(2)
                        margin = float(v[0] - v[1])
                        top, second = keys[int(ix[0])], keys[int(ix[1])]
                        records[i].update(category=top if margin >= args.margin else "uncertain",
                                          top_category=top, second_category=second,
                                          top_cosine=round(float(v[0]), 6), margin=round(margin, 6))
                        records[i].update({"score_" + k: round(float(x), 6) for k, x in zip(keys, score)})
                writer.writerows(records)
                results.extend(records)
                f.flush()
                if start == 0 or (start // args.batch_size) % 10 == 0 or start + len(batch) == len(selected):
                    print(f"Processed {start + len(batch)}/{len(selected)}", flush=True)
    counts = Counter((r["split"], r["label"], r["category"]) for r in results)
    totals = Counter((r["split"], r["label"]) for r in results)
    summary = []
    for (split, label), total in sorted(totals.items()):
        for cat in CATEGORIES + ["error"]:
            count = counts[split, label, cat]
            summary.append(dict(split=split, label=label, category=cat, count=count, total=total,
                                percent=round(100*count/total, 2)))
    write_csv(out / "distribution.csv", ["split","label","category","count","total","percent"], summary)
    print("\nDistribution (% within each split and authenticity class):")
    for s in summary:
        print(f"{s['split']:5} {s['label']:12} {s['category']:12} {s['count']:6}  {s['percent']:6.2f}%")

    # Blind random manual review, 50 per authenticity class from train. Separate from model scores.
    review_rng = random.Random(args.seed + 100)
    review = []
    for label in LABELS:
        pool = [r for r in results if r["split"] == "train" and r["label"] == label and r["category"] != "error"]
        review.extend(review_rng.sample(pool, min(50, len(pool))))
    review_rng.shuffle(review)
    write_csv(out / "manual_review.csv", ["id", "manual_category", "notes"],
              [dict(id=r["id"], manual_category="", notes="") for r in review])
    page = ["<!doctype html><html><head><meta charset='utf-8'><title>Blind content review</title>",
            "<style>body{font:16px Arial;background:#f7f9fc;color:#1f3a5f;margin:24px}.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:14px}.item{background:white;border:1px solid #ccd5e3;padding:8px}.item img{width:100%;height:204px;object-fit:contain}</style></head><body>",
            "<h1>Manual content review (blind)</h1><p>Choose the dominant subject: human, animal, nature, object, architecture, food, transport, other, uncertain. Enter each ID in manual_review.csv. Labels and CLIP predictions are hidden.</p><div class='grid'>"]
    for r in review:
        src = html.escape(image_path(root, r).as_uri(), quote=True)
        page.append(f"<div class='item'><b>ID {r['id']}</b><img loading='lazy' src='{src}' alt='Image {r['id']}'></div>")
    page.append("</div></body></html>")
    (out / "manual_review.html").write_text("".join(page), encoding="utf-8")
    print("Saved:", out, flush=True)
    print("No original dataset or trained detector files changed.", flush=True)


if __name__ == "__main__":
    main()
