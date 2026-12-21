"""Append balanced, deduplicated training data to the fixed 100k split.
Never changes original images, original manifest, checkpoints, or backend.
Requires the existing clean_split_diverse.py and its dependencies.
"""
from pathlib import Path
from collections import Counter, defaultdict
import csv
import hashlib
import json
import random
import sqlite3
import sys

from clean_split_diverse import fingerprint, dedup, proportional_take, THRESHOLD

BASE = Path(__file__).resolve().parent
OLD = BASE / "dataset_diverse_split"
OLD_RAW = BASE / "diverse_dataset_raw"
RAW = BASE / "expanded_dataset_raw"
OUT = BASE / "dataset_expanded_split"
TARGET = 50000
SEED = 20261219


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_meta(root):
    with (root / "metadata.jsonl").open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def safe_path(root, relative):
    p = (root / relative).resolve()
    if not p.is_relative_to(root.resolve()) or not p.is_file():
        raise ValueError(f"Missing or unsafe path: {p}")
    return p


def counts(rows):
    return Counter((r["split"], int(r["label_id"])) for r in rows)


class NearIndex:
    def __init__(self):
        self.pixels = set()
        self.buckets = defaultdict(set)
        self.hashes = set()

    @staticmethod
    def keys(h):
        return [(shift, (h >> shift) & 8191) for shift in range(0, 63, 13)]

    def add(self, pixel, h):
        self.pixels.add(pixel)
        if h not in self.hashes:
            self.hashes.add(h)
            for k in self.keys(h):
                self.buckets[k].add(h)

    def contains(self, pixel, h):
        if pixel in self.pixels or h in self.hashes:
            return True
        for k in self.keys(h):
            if any((h ^ v).bit_count() <= THRESHOLD for v in self.buckets.get(k, ())):
                return True
        return False


def load_cache(path):
    if not path.is_file():
        return {}
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        return {r[0]: r[1:] for r in db.execute("SELECT * FROM hashes")}


def cached_fingerprint(path, key, sha, cache, db):
    stat = path.stat()
    token = (sha, stat.st_size, stat.st_mtime_ns)
    old = cache.get(key)
    if old is not None and old[:3] == token and not old[-1]:
        return old[3], int(old[4])
    # Re-attempt failures on rerun, in case the file was repaired.
    try:
        pixel, h = fingerprint(path, sha)
        db.execute("INSERT OR REPLACE INTO hashes VALUES (?,?,?,?,?,?,?)",
                   (key, *token, pixel, str(h), ""))
        return pixel, h
    except Exception as exc:
        db.execute("INSERT OR REPLACE INTO hashes VALUES (?,?,?,?,?,?,?)",
                   (key, *token, "", "", str(exc)))
        raise


def main():
    original_hash = digest(OLD / "manifest.csv")
    with (OLD / "manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        original = list(reader)
    expected = {(s, i): n for s, n in (("train",40000),("val",5000),("test",5000)) for i in (0,1)}
    if counts(original) != expected:
        raise RuntimeError("Original manifest does not match the fixed 100k split.")
    summary = json.loads((OLD / "summary.json").read_text(encoding="utf-8-sig"))
    held = set(summary["heldout_ai_model_names"])
    old_test_models = {r["model_name"] for r in original if r["split"] == "test" and int(r["label_id"]) == 1}
    held.update(old_test_models)
    if held.intersection(r["model_name"] for r in original if r["split"] != "test" and int(r["label_id"]) == 1):
        raise RuntimeError("Original model holdout overlaps train/val.")
    old_meta = read_meta(OLD_RAW)
    old_sha = {r["sha256"] for r in old_meta} | {r["sha256"] for r in original}
    old_rows = {(r["parquet_file"], str(r["row_index"])) for r in old_meta}
    new = read_meta(RAW)
    if len({r["path"] for r in new}) != len(new):
        raise RuntimeError("Duplicate paths in expansion metadata.")
    OUT.mkdir(exist_ok=True)
    if (OUT / "manifest.csv").exists() or (OUT / "summary.json").exists():
        raise RuntimeError("Final output already exists; not overwritten.")

    old_cache = load_cache(OLD / "fingerprints.sqlite")
    new_cache = load_cache(OUT / "fingerprints.sqlite")
    index = NearIndex()
    original_paths = set()
    skipped = Counter()
    invalid = []
    valid = []
    print(f"Original: {len(original)} | New raw: {len(new)} | Old cached: {len(old_cache)}", flush=True)
    with sqlite3.connect(OUT / "fingerprints.sqlite") as db:
        db.execute("""CREATE TABLE IF NOT EXISTS hashes (
            path TEXT PRIMARY KEY, sha TEXT, size INTEGER, mtime INTEGER,
            pixel TEXT, phash TEXT, error TEXT)""")
        for i, row in enumerate(original, 1):
            p = (OLD / row["path"]).resolve()
            if not p.is_relative_to(OLD_RAW.resolve()) or not p.is_file() or p in original_paths:
                raise RuntimeError(f"Original image missing, repeated or unsafe: {p}")
            original_paths.add(p)
            key = p.relative_to(OLD_RAW.resolve()).as_posix()
            pixel, h = cached_fingerprint(p, key, row["sha256"], old_cache, db)
            index.add(pixel, h)
            if i % 500 == 0:
                db.commit()
            if i % 10000 == 0:
                print(f"Original index: {i}/{len(original)}", flush=True)
        # Exclude direct near/exact matches to existing external diagnostic images too.
        external_count = 0
        external_old_matches = 0
        for p in sorted((BASE / "external_test").rglob("*")):
            if p.is_file() and p.suffix.lower() in {".png", ".jpeg", ".jpg", ".webp"}:
                sha = digest(p)
                pixel, h = fingerprint(p, sha)
                external_old_matches += int(index.contains(pixel,h))
                index.add(pixel,h)
                old_sha.add(sha)
                external_count += 1
        print(f"Protected external images: {external_count}; possible matches to prior index: {external_old_matches}", flush=True)
        for i, row in enumerate(new, 1):
            label = int(row["label"])
            if label not in (0,1):
                raise ValueError("Unexpected class ID")
            sha = row["sha256"]
            if sha in old_sha or (row["parquet_file"], str(row["row_index"])) in old_rows:
                skipped["old_sha_or_source_row"] += 1
            elif label == 1 and row["model_name"] in held:
                skipped["heldout_generator"] += 1
            else:
                try:
                    p = safe_path(RAW, row["path"])
                    pixel, h = cached_fingerprint(p, "expanded/" + row["path"], sha, new_cache, db)
                except Exception as exc:
                    invalid.append((row["path"], str(exc)))
                else:
                    if index.contains(pixel,h):
                        skipped["old_or_external_pixel_phash"] += 1
                    else:
                        valid.append((row,pixel,h))
            if i % 500 == 0:
                db.commit()
            if i % 2000 == 0:
                print(f"New scan: {i}/{len(new)} | eligible={len(valid)} | skipped={sum(skipped.values())} | invalid={len(invalid)}", flush=True)
        db.commit()

    print(f"Deduplicating {len(valid)} eligible new images...", flush=True)
    clean, repeats, conflicts = dedup(valid)
    pools = {i:[r for r in clean if int(r["label"]) == i] for i in (0,1)}
    n = min(TARGET, len(pools[0]), len(pools[1]))
    if n == 0:
        raise RuntimeError("No balanced additional images available.")
    rng = random.Random(SEED)
    selected = []
    for i in (0,1):
        chosen, _ = proportional_take(pools[i], n, lambda r: r["model_name"], rng)
        selected.extend(chosen)
    rng.shuffle(selected)
    additions = []
    for row in selected:
        a = {k:row.get(k,"") for k in fields}
        a.update(path=(Path("..")/RAW.name/row["path"]).as_posix(),
                 label_id=str(row["label"]), split="train",
                 resolution="x".join(map(str,row["resolution"])))
        additions.append(a)
    combined = original + additions
    final_expected = dict(expected)
    for i in (0,1):
        final_expected[("train",i)] += n
    if counts(combined) != final_expected or len({r["sha256"] for r in combined}) != len(combined):
        raise RuntimeError("Final balance or SHA uniqueness check failed.")
    if [r for r in combined if r["split"] != "train"] != [r for r in original if r["split"] != "train"]:
        raise RuntimeError("Fixed validation/test changed.")
    train_models = {r["model_name"] for r in combined if r["split"] != "test" and int(r["label_id"]) == 1}
    if train_models & held or digest(OLD/"manifest.csv") != original_hash:
        raise RuntimeError("Holdout or original integrity check failed.")
    details = {}
    for split in ("train","val","test"):
        subset = [r for r in combined if r["split"] == split]
        details[split] = {
            "Real": final_expected[(split,0)],
            "AI-Generated": final_expected[(split,1)],
            "ai_model_names": len({r["model_name"] for r in subset if int(r["label_id"]) == 1}),
            "ai_architectures": dict(Counter(r["architecture"] for r in subset if int(r["label_id"]) == 1)),
            "real_sources": dict(Counter(r["model_name"] for r in subset if int(r["label_id"]) == 0))
        }
    result = {
        "original_manifest_sha256": original_hash,
        "original_count": len(original), "new_raw_count": len(new),
        "new_invalid": len(invalid), "new_excluded": dict(skipped),
        "new_same_label_duplicates_removed": repeats,
        "new_cross_label_conflicting_images_removed": conflicts,
        "new_clean_per_class": {"Real": len(pools[0]), "AI-Generated": len(pools[1])},
        "new_selected_per_class": n, "target_reached": n == TARGET,
        "final_count":len(combined), "splits":details,
        "kume_etiket": {s:{k:details[s][k] for k in ("Real","AI-Generated")} for s in details},
        "heldout_ai_model_names":sorted(held),
        "test_model_name_overlap_with_train_val":0,
        "fixed_validation_and_test":True,
        "external_diagnostic_images_protected":external_count,
        "possible_external_matches_to_original_or_prior_external":external_old_matches,
        "note":"New rows are training only. Direct SHA/pixel/pHash checks do not guarantee absence of every near duplicate or architecture overlap."
    }
    tmp=OUT/"manifest.tmp"
    with tmp.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(combined)
    with (OUT/"invalid_images.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f)
        w.writerow(["path","error"])
        w.writerows(invalid)
    summary_tmp=OUT/"summary.tmp"
    summary_tmp.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    tmp.replace(OUT/"manifest.csv")
    summary_tmp.replace(OUT/"summary.json")
    for s, c in result["kume_etiket"].items():
        print(f"{s}: {c}")
    print("FINAL:",len(combined),"| Target reached:", n == TARGET)
    print("Fixed val/test preserved; generator name overlap: 0")
    print("No images, previous checkpoints, or backend files changed.")
    print("Send:",OUT/"summary.json")


if __name__ == "__main__":
    main()
