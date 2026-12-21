"""Download the exact 104k metadata-based sample planned for CommunityForensics.
Keep both this file and diverse_download_plan.json in AI-Sentinel-Image.
Rerun after interruption; completed shards are not downloaded again.
"""
from pathlib import Path
from collections import Counter, defaultdict
from tempfile import TemporaryDirectory
from PIL import Image
import hashlib
import io
import json
import os
import random
import shutil
import sys

BASE = Path(__file__).resolve().parent
PLAN = BASE / "diverse_download_plan.json"
OUT = BASE / "diverse_dataset_raw"
EXT = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp"}


def key(row):
    def norm(value):
        return "N/A" if value is None else str(value)
    return (int(row["label"]), norm(row["model_name"]),
            norm(row["real_source"]), norm(row["subset"]))


def select_rows(rows, limits, seed):
    candidates = defaultdict(list)
    for i, r in enumerate(rows):
        k = key(r)
        if k in limits and str(r["nsfw_flag"]) == "False" and str(r["split"]) == "train":
            candidates[k].append(i)
    rng = random.Random(seed)
    picked = set()
    for k, n in limits.items():
        available = candidates[k]
        if len(available) < n:
            raise ValueError(f"Inventory mismatch: {k}, expected {n}, found {len(available)}")
        picked.update(rng.sample(available, n))
    return picked


def write_image(row, data, out, seen, shard, i):
    sha = hashlib.sha256(data).hexdigest()
    if sha in seen:
        return None
    try:
        with Image.open(io.BytesIO(data)) as image:
            fmt, size = image.format, image.size
            image.verify()
        # Verify full decoding as well, not just headers.
        with Image.open(io.BytesIO(data)) as image:
            image.load()
    except Exception:
        return None
    if fmt not in EXT:
        return None
    label = int(row["label"])
    path = Path("ai" if label else "real") / (sha + EXT[fmt])
    dest = out / path
    if dest.exists():
        # Possible leftover from an interrupted shard. Repair partial/corrupt writes.
        if hashlib.sha256(dest.read_bytes()).hexdigest() != sha:
            dest.write_bytes(data)
    else:
        dest.write_bytes(data)
    seen.add(sha)
    return {
        "path": path.as_posix(), "sha256": sha, "label": label,
        "model_name": str(row["model_name"]), "real_source": str(row["real_source"]),
        "architecture": str(row["architecture"]), "subset": str(row["subset"]),
        "format": fmt, "resolution": list(size),
        "image_name": str(row.get("image_name", "")), "prompt": str(row.get("prompt") or ""),
        "parquet_file": shard, "row_index": i,
    }


def read_done(path, out):
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not all((out / r["path"]).is_file() for r in rows):
        raise RuntimeError(f"Missing saved images for {path.name}; investigate before resuming.")
    return rows


def main():
    # Disable optional Xet chunk disk cache; retain normal download mechanism.
    os.environ.setdefault("HF_XET_CHUNK_CACHE_SIZE_BYTES", "0")
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    plan_sha = hashlib.sha256(PLAN.read_bytes()).hexdigest()
    OUT.mkdir(exist_ok=True)
    status = OUT / "plan_sha256.txt"
    if status.exists() and status.read_text().strip() != plan_sha:
        raise RuntimeError("A different plan already uses this output folder.")
    if not status.exists():
        if any(OUT.iterdir()):
            raise RuntimeError("Output folder not empty and no plan identifier.")
        status.write_text(plan_sha)
    for name in ["real", "ai", "completed", "temporary"]:
        (OUT / name).mkdir(exist_ok=True)
    seen = set()
    counts = Counter()
    completed = {}
    for shard in plan["shards"]:
        name = shard["file"]
        state = OUT / "completed" / (Path(name).stem + ".json")
        if state.exists():
            rows = read_done(state, OUT)
            for r in rows:
                if r["sha256"] in seen:
                    raise RuntimeError("Duplicate record in completed shards.")
                seen.add(r["sha256"])
                counts[r["label"]] += 1
            completed[name] = rows
    print(f"Already saved: Real={counts[0]}, AI={counts[1]}", flush=True)
    print(f"Plan: {len(plan['shards'])} shards; planned raw sample: 52,000 per class", flush=True)

    cols = ["label", "model_name", "real_source", "subset", "split", "nsfw_flag",
            "architecture", "image_name", "prompt"]
    for number, shard in enumerate(plan["shards"], 1):
        name = shard["file"]
        if name in completed:
            print(f"[{number}/{len(plan['shards'])}] Already finished: {name}", flush=True)
            continue
        # Leave 15 GB for Windows and other project data.
        free = shutil.disk_usage(OUT).free
        if free < 15_000_000_000 + 2 * shard["bytes"]:
            raise RuntimeError(f"Low disk space ({free/1e9:.1f} GB free). Stop safely.")
        limits = {key(r): int(r["count"]) for r in shard["rules"]}
        state = OUT / "completed" / (Path(name).stem + ".json")
        print(f"\n[{number}/{len(plan['shards'])}] {name}: "
              f"{sum(limits.values())} planned images, {shard['bytes']/1e9:.2f} GB transfer", flush=True)
        saved = []
        with TemporaryDirectory(prefix="shard_", dir=OUT / "temporary") as temp:
            local = hf_hub_download(repo_id=plan["repo"], repo_type="dataset",
                                    revision=plan["revision"], filename=name, local_dir=temp)
            parquet = pq.ParquetFile(local)
            try:
                rows = parquet.read(columns=cols).to_pylist()
                picked = select_rows(rows, limits, name + "|42")
                index = 0
                for batch in parquet.iter_batches(batch_size=16, columns=["image_data"]):
                    for data in batch.column(0).to_pylist():
                        if index in picked:
                            r = write_image(rows[index], data, OUT, seen, name, index)
                            if r is not None:
                                saved.append(r)
                                counts[r["label"]] += 1
                                if len(saved) % 250 == 0:
                                    print(f"  Saved {len(saved)} / {len(picked)}", flush=True)
                        index += 1
                assert index == len(rows)
            finally:
                parquet.close()
            del rows
        # Atomic completed marker: the shard is replayed if interrupted before here.
        t = state.with_suffix(".tmp")
        t.write_text(json.dumps(saved, ensure_ascii=False), encoding="utf-8")
        t.replace(state)
        completed[name] = saved
        print(f"Shard done: {len(saved)}/{sum(limits.values())}; "
              f"total Real={counts[0]}, AI={counts[1]}", flush=True)

    # A combined metadata file is the authoritative inventory for cleaning/splitting.
    dest = OUT / "metadata.jsonl"
    temp = dest.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8") as f:
        for shard in plan["shards"]:
            for r in completed[shard["file"]]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    temp.replace(dest)
    records = [r for x in completed.values() for r in x]
    models = Counter(r["model_name"] for r in records if r["label"] == 1)
    sources = Counter(r["model_name"] for r in records if r["label"] == 0)
    summary = {"real": counts[0], "ai": counts[1], "total": sum(counts.values()),
               "ai_model_names": len(models), "ai_models": dict(models),
               "real_sources": dict(sources)}
    (OUT / "download_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n--- DOWNLOAD COMPLETE ---")
    print(f"Real={counts[0]}, AI={counts[1]}, AI model names={len(models)}")
    print("Raw counts are not final balanced train/val/test counts.")
    print("Send download_summary.json; keep metadata.jsonl for cleaning.")
    print(dest)


if __name__ == "__main__":
    main()
