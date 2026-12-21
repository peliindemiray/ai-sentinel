"""CommunityForensics-Small metadata inventory; no image_data column is read.
Run from AI-Sentinel-Image: python plan_diverse_dataset.py
Resume by re-running. Outputs dataset_inventory/dataset_inventory.zip.
"""
from collections import Counter
from pathlib import Path
import csv
import json
import time
import zipfile

REPO = "OwensLab/CommunityForensics-Small"
OUT = Path(__file__).resolve().parent / "dataset_inventory"
COLS = ["label", "model_name", "real_source", "architecture",
        "subset", "format", "resolution", "split", "nsfw_flag"]
FIELDS = ["label", "model_name", "real_source", "architecture", "subset",
          "format", "resolution", "original_split", "nsfw_flag"]


def normalize(value):
    if isinstance(value, (list, tuple)):
        return "x".join(map(str, value))
    return str(value) if value is not None else "N/A"


def count_rows(rows):
    return Counter(tuple(normalize(row.get(k)) for k in COLS) for row in rows)


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def summarize(entries, sizes, revision, out):
    total = Counter()
    models, sources, formats, resolutions, archs = (Counter() for _ in range(5))
    for filename, counts in entries:
        total.update(counts)
        for (label, model, source, arch, subset, fmt, res, split, flag), n in counts.items():
            if label not in ("0", "1"):
                raise ValueError(f"Unknown label: {label}")
            sources[(label, model if label == "0" else source)] += n
            formats[(label, fmt)] += n
            resolutions[(label, res)] += n
            if label == "1":
                models[(model, arch, subset, source)] += n
                archs[arch] += n
    write_csv(out / "shard_inventory.csv", ["parquet_file", "shard_bytes", *FIELDS, "count"],
              ([filename, sizes.get(filename, ""), *key, n]
               for filename, counts in entries for key, n in counts.items()))
    write_csv(out / "model_inventory.csv", ["model_name", "architecture", "subset", "real_source", "count"],
              ([*k, n] for k, n in models.most_common()))
    write_csv(out / "real_ai_sources.csv", ["label", "source", "count"],
              ([*k, n] for k, n in sources.most_common()))
    write_csv(out / "formats.csv", ["label", "format", "count"], ([*k, n] for k, n in formats.most_common()))
    write_csv(out / "resolutions.csv", ["label", "resolution", "count"], ([*k, n] for k, n in resolutions.most_common()))
    labels = Counter()
    split_counts = Counter()
    model_totals = Counter()
    for key, n in total.items():
        labels[key[0]] += n
        split_counts[(key[0], key[7])] += n
        if key[0] == "1":
            model_totals[key[1]] += n
    summary = {
        "repo": REPO, "revision": revision, "shards_scanned": len(entries),
        "counts_by_label": dict(labels),
        "counts_by_original_split": [{"label": k[0], "split": k[1], "count": n}
                                     for k, n in split_counts.items()],
        "different_ai_model_names": len(model_totals),
        "ai_architectures": dict(archs),
        "top_ai_models": model_totals.most_common(30),
        "total_remote_parquet_bytes": sum(v for v in sizes.values() if isinstance(v, int)),
        "note": "Counts are metadata only, before deduplication or suitability filtering."
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with zipfile.ZipFile(out / "dataset_inventory.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for name in ["summary.json", "shard_inventory.csv", "model_inventory.csv",
                     "real_ai_sources.csv", "formats.csv", "resolutions.csv"]:
            z.write(out / name, name)
    print("\n--- INVENTORY ---")
    print("REAL:", labels["0"], "| AI:", labels["1"])
    print("AI model names:", len(model_totals))
    print("Architectures:", dict(archs))
    for model, n in model_totals.most_common(20):
        print(model, n)
    print("\nSend this ZIP:", out / "dataset_inventory.zip")


def main():
    from huggingface_hub import HfApi, HfFileSystem
    import pyarrow.parquet as pq

    OUT.mkdir(parents=True, exist_ok=True)
    api, fs = HfApi(), HfFileSystem()
    info = api.dataset_info(REPO, files_metadata=True)
    revision = info.sha
    sizes = {f.rfilename: f.size for f in info.siblings if f.rfilename.endswith(".parquet")}
    files = sorted(sizes)
    if not files or not revision:
        raise RuntimeError("Dataset revision or Parquet files not found.")
    cache = OUT / ("metadata_" + revision)
    cache.mkdir(exist_ok=True)
    entries = []
    for i, name in enumerate(files, 1):
        # Filename+revision identify the cached metadata.
        import hashlib
        local = cache / (hashlib.sha256(name.encode()).hexdigest() + ".json")
        if local.exists():
            payload = json.loads(local.read_text(encoding="utf-8"))
            counts = Counter({tuple(k): n for k, n in payload["counts"]})
            print(f"[{i}/{len(files)}] Cached: {name}", flush=True)
        else:
            print(f"[{i}/{len(files)}] Reading metadata: {name}", flush=True)
            remote = f"datasets/{REPO}@{revision}/{name}"
            for attempt in range(3):
                try:
                    with fs.open(remote, "rb", block_size=1024 * 1024) as f:
                        parquet = pq.ParquetFile(f)
                        try:
                            missing = set(COLS) - set(parquet.schema_arrow.names)
                            if missing:
                                raise ValueError(f"Missing columns: {missing}")
                            counts = Counter()
                            for batch in parquet.iter_batches(batch_size=8192, columns=COLS):
                                counts.update(count_rows(batch.to_pylist()))
                        finally:
                            parquet.close()
                    break
                except ValueError:
                    raise
                except Exception as exc:
                    if attempt == 2:
                        raise
                    print(f"Retry {attempt + 1}: {exc}", flush=True)
                    time.sleep(3 * (attempt + 1))
            payload = {"file": name, "counts": [[list(k), n] for k, n in counts.items()]}
            temp = local.with_suffix(".tmp")
            temp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            temp.replace(local)
            print("Rows:", sum(counts.values()), flush=True)
        entries.append((name, counts))
    summarize(entries, sizes, revision, OUT)


if __name__ == "__main__":
    main()
