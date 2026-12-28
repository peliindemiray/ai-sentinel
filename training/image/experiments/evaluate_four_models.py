"""Read-only comparison of the four AI Sentinel audit checkpoints.
Place next to train_cnn_audit.py in training/image. Run from AI-Sentinel-Image.
The existing 10,000-image test set is a reused benchmark, NOT a fresh external test.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path

ARCHS = ("convnext_tiny", "resnet50", "efficientnet_b0", "densenet121")
LABELS = ("Real", "AI-Generated")


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def path_key(root, value):
    return os.path.normcase(str((root / value).resolve()))


def read_test(root, clip_path):
    manifest = root / "manifest.csv"
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    rows = [r for r in read_csv(manifest) if r["split"] == "test"]
    if len(rows) != 10000 or any(sum(int(r["label_id"]) == y for r in rows) != 5000 for y in (0, 1)):
        raise ValueError("Expected fixed test: 5,000 Real + 5,000 AI")
    paths = {path_key(root, r["path"]): r for r in rows}
    if len(paths) != len(rows):
        raise ValueError("Duplicate test paths")
    clip_config = json.loads((clip_path.parent / "config.json").read_text(encoding="utf-8"))
    if clip_config["manifest_sha256"] != digest:
        raise ValueError("CLIP analysis manifest hash differs")
    clips = {}
    for r in read_csv(clip_path):
        if r["split"] != "test":
            continue
        k = path_key(root, r["path"])
        if k in clips or k not in paths or int(r["label_id"]) != int(paths[k]["label_id"]):
            raise ValueError("CLIP row/path/label mismatch")
        clips[k] = r
    if set(clips) != set(paths):
        raise ValueError("Missing CLIP test rows")
    for r in rows:
        c = clips[path_key(root, r["path"])]
        r["clip_top"] = c["top_category"] or "error"
        r["clip_category"] = c["category"] or "error"
        r["clip_margin"] = c["margin"]
        if not (root / r["path"]).is_file():
            raise FileNotFoundError(r["path"])
    return rows, digest


def export(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def group_results(rows, pred, arch, condition):
    groups = defaultdict(lambda: [0, 0])
    for row, yhat in zip(rows, pred):
        y = int(row["label_id"])
        pairs = [("all", "all"), ("format", row.get("format", "unknown")),
                 ("clip_top", row["clip_top"]), ("clip_thresholded", row["clip_category"]),
                 ("resolution", row.get("resolution", "unknown"))]
        for kind, value in pairs:
            groups[kind, value, LABELS[y]][0] += 1
            groups[kind, value, LABELS[y]][1] += int(y == int(yhat))
    return [dict(model=arch, condition=condition, group_type=k[0], group=k[1], true_class=k[2],
                 n=v[0], correct=v[1], recall=v[1]/v[0])
            for k,v in sorted(groups.items())]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset_expanded_split")
    ap.add_argument("--clip", default="results/content_audit_full/predictions.csv")
    ap.add_argument("--models", default="models")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--stress", action="store_true", help="Also run paired JPEG70/512 stress test")
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()
    if args.batch_size < 1:
        ap.error("batch size must be positive")
    root, models, out = Path(args.data).resolve(), Path(args.models).resolve(), Path(args.out).resolve()
    rows, digest = read_test(root, Path(args.clip).resolve())
    configs = {}
    for arch in ARCHS:
        d = models / f"audit_{arch}_v1"
        report = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        if report["manifest_sha256"] != digest:
            raise ValueError(f"Manifest mismatch: {arch}")
        checkpoint = d / "model.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        configs[arch] = (d, report, checkpoint)
    print("CHECK OK: same 10,000 test images, four checkpoints, matching manifest and CLIP labels.", flush=True)
    if args.check_only:
        return
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Use a new output directory: {out}")
    import torch
    import numpy as np
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    from train_cnn_audit import build_model, eval_transform, classification_report, softmax
    from torchvision.models import densenet121

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Use the existing GPU .venv.")
    device = torch.device("cuda")
    amp = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    torch.backends.cudnn.benchmark = True

    class Images(Dataset):
        def __init__(self, transform, condition):
            self.transform, self.condition = transform, condition
        def __len__(self):
            return len(rows)
        def __getitem__(self, i):
            import io
            r = rows[i]
            with Image.open(root / r["path"]) as im:
                img = im.convert("RGB")
            if self.condition == "jpeg70_max512":
                img.thumbnail((512,512), Image.Resampling.LANCZOS)
                with io.BytesIO() as buf:
                    img.save(buf, format="JPEG", quality=70, subsampling=2)
                    buf.seek(0)
                    with Image.open(buf) as dec:
                        img = dec.convert("RGB")
            return self.transform(img), int(r["label_id"])

    out.mkdir(parents=True, exist_ok=True)
    results, breakdown = [], []
    conditions = ["original"] + (["jpeg70_max512"] if args.stress else [])
    for arch, (d, old, checkpoint) in configs.items():
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if ckpt["arch"] != arch or list(ckpt["classes"]) != list(LABELS):
            raise ValueError(f"Unexpected checkpoint metadata: {arch}")
        if ckpt.get("preprocess") != "canonical_v1" or ckpt["img_size"] != 224:
            raise ValueError(f"Unexpected preprocessing: {arch}")
        temperature = float(ckpt["temperature"])
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError(f"Invalid temperature: {arch}")
        if arch == "densenet121":
            model = densenet121(weights=None)
            model.classifier = torch.nn.Linear(model.classifier.in_features, 2)
        else:
            model = build_model(arch, 2, pretrained=False)
        model.load_state_dict(ckpt["state_dict"], strict=True)
        del ckpt
        model = model.to(device).eval()
        params = sum(p.numel() for p in model.parameters())
        tf = eval_transform(224, "canonical_v1")
        # Warm up single-image GPU forward; measure synchronized forward only.
        sample = Images(tf, "original")[0][0].unsqueeze(0).to(device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=amp):
            for _ in range(10):
                model(sample)
            torch.cuda.synchronize()
            t = time.perf_counter()
            for _ in range(50):
                model(sample)
                torch.cuda.synchronize()
            forward_ms = 1000 * (time.perf_counter()-t)/50
        del sample
        for condition in conditions:
            loader = DataLoader(Images(tf, condition), batch_size=args.batch_size,
                                shuffle=False, num_workers=0, pin_memory=True)
            all_logits, all_labels = [], []
            print(f"{arch} | {condition}", flush=True)
            torch.cuda.synchronize()
            started = time.perf_counter()
            with torch.inference_mode():
                for i,(x,y) in enumerate(loader,1):
                    with torch.autocast("cuda", dtype=amp):
                        z = model(x.to(device,non_blocking=True))
                    all_logits.append(z.float().cpu().numpy())
                    all_labels.append(y.numpy())
                    if i%100==0 or i==len(loader):
                        print(f"  {min(i*args.batch_size,len(rows))}/{len(rows)}", flush=True)
            torch.cuda.synchronize()
            elapsed = time.perf_counter()-started
            labels = np.concatenate(all_labels)
            assert np.array_equal(labels,np.array([int(r["label_id"]) for r in rows]))
            probs = softmax(np.concatenate(all_logits),temperature)
            pred = probs.argmax(1)
            rep = classification_report(labels,probs,list(LABELS))
            acc = float((labels==pred).mean())
            results.append(dict(model=arch,condition=condition,n=len(rows),accuracy=acc,
                                macro_f1=float(rep["macro_f1"]),real_recall=float((pred[labels==0]==0).mean()),
                                ai_recall=float((pred[labels==1]==1).mean()),false_alarm=float((pred[labels==0]==1).mean()),
                                ece=float(rep["ece"]),best_epoch=old["en_iyi_epoch"],
                                best_val_loss=old["validation_best"]["val_loss"],best_val_macro_f1=old["validation_best"]["val_macro_f1"],
                                training_minutes=old["egitim_suresi_dk"],parameters=params,checkpoint_mb=round(checkpoint.stat().st_size/1e6,3),
                                gpu_forward_ms=round(forward_ms,3),batch_pipeline_images_sec=round(len(rows)/elapsed,2)))
            if condition=="original":
                print(f"  Saved test accuracy: {old['accuracy']:.4f} / rerun: {acc:.4f}",flush=True)
            print(f"  accuracy={acc:.4f} macro-F1={rep['macro_f1']:.4f}",flush=True)
            breakdown.extend(group_results(rows,pred,arch,condition))
            export(out/f"{arch}_{condition}_predictions.csv",
                   [dict(path=r["path"],label_id=int(r["label_id"]),prediction=int(yhat),
                         ai_score=float(q[1]),format=r.get("format",""),resolution=r.get("resolution",""),
                         clip_top=r["clip_top"],clip_category=r["clip_category"],clip_margin=r["clip_margin"])
                    for r,yhat,q in zip(rows,pred,probs)])
            export(out/"model_comparison.csv",results)
            export(out/"group_comparison.csv",breakdown)
        del model
        torch.cuda.empty_cache()
    (out/"evaluation_config.json").write_text(json.dumps(dict(manifest_sha256=digest,
        gpu=torch.cuda.get_device_name(0),torch=str(torch.__version__),batch_size=args.batch_size,
        autocast=str(amp),conditions=conditions,notes="Reused fixed test; CLIP categories approximate. GPU forward time excludes image preprocessing and transfer. Pipeline throughput includes file reads/preprocessing/batched inference."),indent=2),encoding="utf-8")
    print("Saved:",out)


if __name__=="__main__":
    main()
