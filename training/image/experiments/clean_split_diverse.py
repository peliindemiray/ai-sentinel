"""Clean the downloaded dataset and produce a balanced Pelin-compatible manifest.
Original images remain unchanged. Resume fingerprinting after interruption.
"""
from pathlib import Path
from PIL import Image, ImageOps
from scipy.fft import dctn
from collections import defaultdict, Counter
import numpy as np
import hashlib
import io
import json
import csv
import random
import sqlite3
import os

BASE = Path(__file__).resolve().parent
RAW = BASE / "diverse_dataset_raw"
OUT = BASE / "dataset_diverse_split"
SEED = 42
THRESHOLD = 4
TARGET_PER_CLASS = 50000
HOLDOUT_MANUAL = {"DeepFloyd", "StyleGAN3", "DiT"}


def phash(image):
    gray = image.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    vals = dctn(np.asarray(gray, dtype=float), norm="ortho")[:8, :8].flatten()[1:]
    h = 0
    for b in vals > np.median(vals):
        h = (h << 1) | int(b)
    return h


def fingerprint(path, sha):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError("SHA256 mismatch")
    with Image.open(io.BytesIO(data)) as im:
        image = ImageOps.exif_transpose(im).convert("RGB")
        exact = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
        return exact, phash(image)


def fingerprints(rows):
    db = sqlite3.connect(OUT / "fingerprints.sqlite")
    db.execute("""CREATE TABLE IF NOT EXISTS hashes (
        path TEXT PRIMARY KEY, sha TEXT, size INTEGER, mtime INTEGER,
        pixel TEXT, phash TEXT, error TEXT)""")
    cache = {r[0]: r[1:] for r in db.execute("SELECT * FROM hashes")}
    valid, invalid = [], []
    try:
        for i, row in enumerate(rows, 1):
            path = (RAW / row["path"]).resolve()
            if not path.is_relative_to(RAW.resolve()):
                raise ValueError(f"Invalid relative path: {row['path']}")
            if not path.is_file():
                invalid.append((row["path"], "Missing file"))
                continue
            stat = path.stat()
            token = (row["sha256"], stat.st_size, stat.st_mtime_ns)
            old = cache.get(row["path"])
            if old is not None and old[:3] == token:
                pixel, h, err = old[3:]
            else:
                try:
                    pixel, h = fingerprint(path, row["sha256"])
                    h = str(h)
                    err = ""
                except Exception as exc:
                    pixel, h, err = "", "", str(exc)
                db.execute("INSERT OR REPLACE INTO hashes VALUES (?,?,?,?,?,?,?)",
                           (row["path"], *token, pixel, h, err))
            if err:
                invalid.append((row["path"], err))
            else:
                valid.append((row, pixel, int(h)))
            if i % 500 == 0:
                db.commit()
            if i % 2000 == 0:
                print(f"Fingerprint: {i}/{len(rows)} | valid={len(valid)} invalid={len(invalid)}", flush=True)
        db.commit()
    finally:
        db.close()
    return valid, invalid


def dedup(valid):
    parents = list(range(len(valid)))
    sizes = [1] * len(valid)
    def find(x):
        while parents[x] != x:
            parents[x] = parents[parents[x]]
            x = parents[x]
        return x
    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            if sizes[a] < sizes[b]:
                a, b = b, a
            parents[b] = a
            sizes[a] += sizes[b]
    exact = {}
    buckets = defaultdict(list)
    values = []
    for i, (_, pixel, h) in enumerate(valid):
        if pixel in exact:
            union(i, exact[pixel])
        else:
            exact[pixel] = i
        # Five nonoverlapping blocks: distance <=4 must share at least one block.
        keys = [(shift, (h >> shift) & 8191) for shift in range(0, 63, 13)]
        candidates = set()
        for k in keys:
            candidates.update(buckets[k])
        for j in candidates:
            if (h ^ values[j]).bit_count() <= THRESHOLD:
                union(i, j)
        # Only one representative per identical pHash is needed in these buckets.
        if not any(values[j] == h for j in candidates):
            for k in keys:
                buckets[k].append(i)
        values.append(h)
        if (i + 1) % 5000 == 0:
            print(f"Near-duplicate check: {i+1}/{len(valid)}", flush=True)
    components = defaultdict(list)
    for i in range(len(valid)):
        components[find(i)].append(i)
    rng = random.Random(SEED)
    clean = []
    conflicts = repeated = 0
    for indices in components.values():
        labels = {int(valid[i][0]["label"]) for i in indices}
        if len(labels) != 1:
            conflicts += len(indices)
            continue
        repeated += len(indices) - 1
        clean.append(valid[rng.choice(indices)][0])
    return clean, repeated, conflicts


def proportional_take(rows, n, group, rng):
    """Sample n while preserving group proportions as closely as integer counts allow."""
    groups = defaultdict(list)
    for r in rows:
        groups[group(r)].append(r)
    if not 0 <= n <= len(rows):
        raise ValueError(f"Cannot sample {n} from {len(rows)}")
    if not rows:
        return [], []
    quotas = {k: len(v) * n // len(rows) for k, v in groups.items()}
    # Hamilton apportionment.
    rem = n - sum(quotas.values())
    order = list(groups)
    rng.shuffle(order)
    order.sort(key=lambda k: len(groups[k]) * n % len(rows), reverse=True)
    for k in order[:rem]:
        quotas[k] += 1
    selected, remaining = [], []
    for k, items in groups.items():
        rng.shuffle(items)
        selected += items[:quotas[k]]
        remaining += items[quotas[k]:]
    rng.shuffle(selected)
    rng.shuffle(remaining)
    return selected, remaining


def make_splits(clean, target_per_class=TARGET_PER_CLASS):
    rng = random.Random(SEED)
    real = [r for r in clean if int(r["label"]) == 0]
    ai = [r for r in clean if int(r["label"]) == 1]
    by_model = defaultdict(list)
    for r in ai:
        by_model[r["model_name"]].append(r)
    limit = min(target_per_class, len(real), len(ai)) // 10 * 10
    systematic = [k for k, v in by_model.items()
                  if all(r.get("subset") == "Systematic" for r in v)]
    rng.shuffle(systematic)
    manual = sorted(HOLDOUT_MANUAL.intersection(by_model))
    # Reserve complete generator groups. Adjust final target if insufficient remainder.
    while limit >= 10:
        n_test = limit // 10
        held = set(manual)
        held_n = sum(len(by_model[k]) for k in held)
        if held_n > n_test * 0.8:
            raise RuntimeError("Too few clean images for specified generator holdout.")
        for model in systematic:
            if held_n >= n_test:
                break
            held.add(model)
            held_n += len(by_model[model])
        if held_n < n_test:
            raise RuntimeError("Not enough distinct generator groups for test.")
        if len(ai) - held_n >= limit - n_test:
            break
        limit -= 10
    else:
        raise RuntimeError("Not enough clean balanced images.")
    n_val = n_test = limit // 10
    n_train = limit - n_val - n_test
    held_pool = [r for r in ai if r["model_name"] in held]
    ai_pool = [r for r in ai if r["model_name"] not in held]
    ai_test, _ = proportional_take(held_pool, n_test, lambda r:r["model_name"], rng)
    ai_val, ai_remaining = proportional_take(ai_pool, n_val, lambda r:r["model_name"], rng)
    ai_train, _ = proportional_take(ai_remaining, n_train, lambda r:r["model_name"], rng)
    real_test, real_remaining = proportional_take(real, n_test, lambda r:r["model_name"], rng)
    real_val, real_remaining = proportional_take(real_remaining, n_val, lambda r:r["model_name"], rng)
    real_train, _ = proportional_take(real_remaining, n_train, lambda r:r["model_name"], rng)
    splits = {"train": real_train+ai_train, "val":real_val+ai_val, "test":real_test+ai_test}
    train_models = {r["model_name"] for r in ai_train+ai_val}
    test_models = {r["model_name"] for r in ai_test}
    assert not train_models & test_models
    paths = [r["path"] for records in splits.values() for r in records]
    assert len(set(paths)) == len(paths)
    for split, records in splits.items():
        c = Counter(int(r["label"]) for r in records)
        assert c[0] == c[1] and c[0] > 0
        rng.shuffle(records)
    return splits, sorted(held)


def output(splits, held, raw_count, valid_count, repeat_count, conflicts, invalid):
    fields = ["path", "label_id", "split", "model_name", "real_source",
              "architecture", "subset", "format", "resolution", "sha256",
              "parquet_file", "row_index"]
    temp = OUT / "manifest.tmp"
    details = {}
    for split, rows in splits.items():
        c = Counter(int(r["label"]) for r in rows)
        details[split] = {"Real":c[0], "AI-Generated":c[1],
                          "ai_model_names":len({r["model_name"] for r in rows if int(r["label"])==1}),
                          "ai_architectures":dict(Counter(r["architecture"] for r in rows if int(r["label"])==1)),
                          "real_sources":dict(Counter(r["model_name"] for r in rows if int(r["label"])==0))}
        print(f"{split}: Real={c[0]}, AI={c[1]}, total={len(rows)}", flush=True)
    with temp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for split, rows in splits.items():
            for row in rows:
                r = {k:row.get(k,"") for k in fields}
                r.update(path=(Path("..") / RAW.name / row["path"]).as_posix(),
                         label_id=int(row["label"]), split=split,
                         resolution="x".join(map(str,row["resolution"])))
                w.writerow(r)
    temp.replace(OUT / "manifest.csv")
    summary = {"raw_count":raw_count, "valid_count":valid_count,
               "same_label_duplicates_removed":repeat_count,
               "cross_label_conflicting_images_removed":conflicts,
               "invalid_images":len(invalid),
               "clean_before_sampling":valid_count-repeat_count-conflicts,
               "final_count":sum(map(len,splits.values())),
               "splits":details,
               "kume_etiket":{k:{a:v[a] for a in ("Real","AI-Generated")} for k,v in details.items()},
               "heldout_ai_model_names":held,
               "test_model_name_overlap_with_train_val":0,
               "note":"AI model names are held out, not necessarily underlying architectures. Images and original formats are unchanged. Independent external evaluation and common preprocessing are still needed."}
    (OUT / "summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    with (OUT / "invalid_images.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f);w.writerow(["path","error"]);w.writerows(invalid)
    print("FINAL:", summary["final_count"])
    print("Near/exact duplicates removed:",repeat_count,"Cross-label conflicts:",conflicts)
    print("Send:",OUT / "summary.json")


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT / "manifest.csv").exists():
        raise RuntimeError("Final manifest already exists. It was not overwritten.")
    with (RAW / "metadata.jsonl").open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if len({r["path"] for r in rows}) != len(rows):
        raise ValueError("Duplicate paths in input metadata.")
    print(f"Metadata loaded: {len(rows)}",flush=True)
    valid, invalid = fingerprints(rows)
    clean, repeated, conflicts = dedup(valid)
    splits, held = make_splits(clean)
    output(splits, held, len(rows), len(valid), repeated, conflicts, invalid)


if __name__ == "__main__":
    main()
