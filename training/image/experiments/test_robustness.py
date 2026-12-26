"""AI Sentinel: paired external robustness diagnostics, no training or deployment."""
import argparse
import csv
import io
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageOps
from test_external_images import collect_samples
from train_diverse import project_dir

BASE = Path(__file__).resolve().parent
MODELS = {
    "convnext_tiny": BASE / "models/expanded_convnext_tiny_v1/model.pt",
}
CONDITIONS = ("original", "max1024", "max512", "max1024_jpeg70", "max512_jpeg70", "center_crop1024")


def limit_size(im, max_side):
    result = im.copy()
    result.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return result


def jpeg(im, quality):
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality, subsampling=2)
    buf.seek(0)
    with Image.open(buf) as restored:
        return restored.convert("RGB")


def variants(im):
    # Original intentionally matches the previous external test (RGB conversion).
    yield "original", im
    im1024 = limit_size(im, 1024)
    im512 = limit_size(im, 512)
    yield "max1024", im1024
    yield "max512", im512
    yield "max1024_jpeg70", jpeg(im1024, 70)
    yield "max512_jpeg70", jpeg(im512, 70)
    # Center crop preserves aspect ratio but discards peripheral content.
    # It is NOT an isolated aspect-ratio intervention.
    side = min(im1024.size)
    yield "center_crop1024", ImageOps.fit(
        im1024, (side, side), method=Image.Resampling.LANCZOS)


def summary(rows):
    base_predictions = {(r["model"], r["image"]): r["prediction"]
                        for r in rows if r["condition"] == "original"}
    results = {}
    for model in MODELS:
        results[model] = {}
        for condition in CONDITIONS:
            subset = [r for r in rows if r["model"] == model and r["condition"] == condition]
            n = len(subset)
            if not n:
                continue
            by_label = {}
            for label in ("real", "ai"):
                group = [r for r in subset if r["actual"] == label]
                by_label[label] = {"correct": sum(r["correct"] == 1 for r in group),
                                   "n": len(group)}
            valid_pairs = [r for r in subset if r["prediction"] != "ERROR" and
                           base_predictions.get((model, r["image"])) in ("real", "ai")]
            flips = sum(r["prediction"] != base_predictions[(model, r["image"])] for r in valid_pairs)
            correct = sum(r["correct"] == 1 for r in subset)
            results[model][condition] = {
                "n": n, "correct": correct, "accuracy": correct / n,
                "errors": sum(r["prediction"] == "ERROR" for r in subset),
                "by_label": by_label, "flips": flips, "valid_pairs": len(valid_pairs),
            }
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", help="Pelin'in ai-sentinel klasoru")
    args = ap.parse_args()
    samples = collect_samples()
    if not samples:
        return
    project = project_dir(args.project)
    sys.path.insert(0, str(project / "backend"))
    import torch
    from app.ml.image_cnn import CnnImageModel
    from app.ml.labels import softmax
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device, flush=True)
    rows = []
    for name, checkpoint in MODELS.items():
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        model = CnnImageModel(checkpoint, device)
        if model.arch != name or model.preprocess != "canonical_v1":
            raise RuntimeError(f"Unexpected checkpoint arch/profile: {name}")
        for i, (path, actual) in enumerate(samples, 1):
            raw_size = ("", "")
            made = set()
            try:
                with Image.open(path) as source:
                    im = source.convert("RGB")
                raw_size = im.size
                for condition, transformed in variants(im):
                    tensor = model.transform(transformed).unsqueeze(0).to(device)
                    with torch.inference_mode():
                        logits = model.model(tensor)[0].float().cpu().numpy()
                    probs = dict(zip(model.classes, map(float, softmax(logits, model.temperature))))
                    score = probs["AI-Generated"]
                    pred = "ai" if score > probs["Real"] else "real"
                    rows.append(dict(model=name, image=str(path), actual=actual,
                                     condition=condition, original_w=raw_size[0],
                                     original_h=raw_size[1], input_w=transformed.width,
                                     input_h=transformed.height, ai_score=score,
                                     prediction=pred, correct=int(pred == actual), error=""))
                    made.add(condition)
            except Exception as exc:
                print("Image error:", path.name, exc, flush=True)
                for condition in CONDITIONS:
                    if condition not in made:
                        rows.append(dict(model=name, image=str(path), actual=actual,
                                         condition=condition, original_w=raw_size[0],
                                         original_h=raw_size[1], input_w="", input_h="",
                                         ai_score="", prediction="ERROR", correct=0, error=str(exc)))
            print(f"{name}: {i}/{len(samples)}", flush=True)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    results = summary(rows)
    out = BASE / "results"
    out.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    csv_path = out / f"robustness_{stamp}.csv"
    json_path = out / f"robustness_{stamp}.json"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with json_path.open("w", encoding="utf-8") as f:
        json.dump({"diagnostic_only": True, "sample_count": len(samples),
                   "class_counts": dict(Counter(a for _, a in samples)),
                   "models": results}, f, indent=2)
    print("\nPAIRED ROBUSTNESS TEST (not a final independent accuracy estimate)")
    for name, conditions in results.items():
        print("\n", name)
        for condition, r in conditions.items():
            real, ai = r["by_label"]["real"], r["by_label"]["ai"]
            print(f"{condition:20} {r['correct']:3}/{r['n']} ({r['accuracy']:.1%}) "
                  f"Real={real['correct']}/{real['n']} AI={ai['correct']}/{ai['n']} "
                  f"flips={r['flips']}/{r['valid_pairs']} errors={r['errors']}")
    print("\nCSV:", csv_path)
    print("JSON:", json_path)
    print("No models, originals or backend files changed.")


if __name__ == "__main__":
    main()
