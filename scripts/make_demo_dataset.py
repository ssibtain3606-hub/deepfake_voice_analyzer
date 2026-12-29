"""Build a SMALL demo dataset for the Deep Fake Voice Analyzer.

Instead of downloading the full 7.6 GB ASVspoof 2019 LA set, this streams a few
hundred clips from Hugging Face (SpeechAntiSpoofingBenchmarks/ASVspoof2019_LA),
saves them as .flac files and writes train.csv / val.csv / test.csv.

Labels follow the project convention: 0 = real (bonafide), 1 = fake (spoof).
Clips are split BY SPEAKER, so the same voice never appears in both train and test.

Usage (run from the project folder, the one that contains config.yaml):
    .\\.venv\\Scripts\\python.exe -m pip install datasets soundfile
    .\\.venv\\Scripts\\python.exe scripts/make_demo_dataset.py

Options:
    --per-class 200      clips per class (200 real + 200 fake = 400 clips)
    --selftest           use synthetic tones instead of Hugging Face (pipeline check only)
"""
import argparse
import csv
import json
import os
import random
import shutil
import sys

HF_NAME = "SpeechAntiSpoofingBenchmarks/ASVspoof2019_LA"
LABEL_NAMES = {0: "real", 1: "fake"}


def hf_rows():
    """Yield (path, label, speaker_id, flac_bytes) from Hugging Face, streaming."""
    try:
        from datasets import Audio, load_dataset
    except ImportError as exc:
        sys.exit(
            f"Failed to import 'datasets' ({exc}). "
            "Run:  python -m pip install datasets soundfile (or check numpy/pyarrow version compatibility)."
        )
    ds = load_dataset(HF_NAME, split="test", streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))  # raw bytes, no torchcodec needed
    for ex in ds:
        audio = ex["audio"]
        data = audio.get("bytes")
        if not data:
            continue
        try:
            speaker = str(json.loads(ex["notes"]).get("speaker_id", "unknown"))
        except Exception:
            speaker = "unknown"
        yield os.path.basename(ex["path"]), int(ex["label"]), speaker, data


def synthetic_rows(n=4000):
    """Fake generator for --selftest. NOT real speech: only checks the pipeline."""
    import io

    import numpy as np
    import soundfile as sf

    rng = np.random.default_rng(0)
    for i in range(n):
        label = 0 if rng.random() < 0.3 else 1
        sr, dur = 16000, 2.0
        t = np.arange(int(sr * dur)) / sr
        f0 = rng.uniform(100, 250)
        sig = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 6))
        sig = sig + (0.05 if label == 0 else 0.3) * rng.standard_normal(len(t))
        buf = io.BytesIO()
        sf.write(buf, (0.2 * sig / np.abs(sig).max()).astype("float32"), sr, format="FLAC")
        yield f"SYN_{i:05d}.flac", label, f"spk{i % 20:02d}", buf.getvalue()


def collect(rows, per_class, max_scan):
    """Take rows until both classes have per_class clips (or max_scan rows scanned)."""
    got = {0: [], 1: []}
    scanned = 0
    for path, label, speaker, data in rows:
        scanned += 1
        if label in got and len(got[label]) < per_class:
            got[label].append((path, label, speaker, data))
        if scanned % 500 == 0:
            print(f"  scanned {scanned} clips | real {len(got[0])} | fake {len(got[1])}", flush=True)
        if all(len(v) >= per_class for v in got.values()) or scanned >= max_scan:
            break
    return got, scanned


def split_by_speaker(items, seed):
    """70/15/15 split by speaker. Falls back to a clip split if a class goes missing."""
    speakers = sorted({it[2] for it in items})
    rng = random.Random(seed)
    rng.shuffle(speakers)
    n = len(speakers)
    n_val = max(1, round(n * 0.15))
    n_test = max(1, round(n * 0.15))
    test_s, val_s = set(speakers[:n_test]), set(speakers[n_test:n_test + n_val])
    parts = {"train": [], "val": [], "test": []}
    for it in items:
        parts["test" if it[2] in test_s else "val" if it[2] in val_s else "train"].append(it)
    ok = all({it[1] for it in p} == {0, 1} for p in parts.values())
    if ok:
        return parts, "by speaker"
    items = items[:]
    rng.shuffle(items)
    a, b = int(len(items) * 0.7), int(len(items) * 0.85)
    return {"train": items[:a], "val": items[a:b], "test": items[b:]}, "by clip (too few speakers)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=200)
    ap.add_argument("--max-scan", type=int, default=30000)
    ap.add_argument("--out-dir", default="data/raw/demo")
    ap.add_argument("--splits-dir", default="data/splits")
    ap.add_argument("--path-col", default="filepath", help="column name for the audio path in the CSV")
    ap.add_argument("--label-col", default="label", help="column name for the label in the CSV")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()

    print("Collecting clips" + (" (SELFTEST, synthetic audio)" if a.selftest else " from Hugging Face") + " ...")
    rows = synthetic_rows() if a.selftest else hf_rows()
    got, scanned = collect(rows, a.per_class, a.max_scan)
    items = got[0] + got[1]
    print(f"Scanned {scanned} clips. Kept real={len(got[0])}, fake={len(got[1])}")
    if min(len(got[0]), len(got[1])) < 10:
        sys.exit("Too few clips of one class. Check your internet connection and try again.")

    for name in LABEL_NAMES.values():
        os.makedirs(os.path.join(a.out_dir, name), exist_ok=True)
    os.makedirs(a.splits_dir, exist_ok=True)

    paths = {}
    for path, label, speaker, data in items:
        p = os.path.join(a.out_dir, LABEL_NAMES[label], path)
        with open(p, "wb") as fh:
            fh.write(data)
        paths[(path, label)] = p.replace("\\", "/")

    parts, how = split_by_speaker(items, a.seed)
    print(f"Split {how}:")
    for split, its in parts.items():
        csv_path = os.path.join(a.splits_dir, f"{split}.csv")
        if os.path.exists(csv_path):
            shutil.copyfile(csv_path, csv_path + ".bak")
        random.Random(a.seed).shuffle(its)
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow([a.path_col, a.label_col])
            for path, label, speaker, data in its:
                w.writerow([paths[(path, label)], label])
        r = sum(1 for it in its if it[1] == 0)
        print(f"  {csv_path}: {len(its)} clips (real {r}, fake {len(its) - r})")
    print("\nDone. Now train with:  .\\.venv\\Scripts\\python.exe -m src.train --config config.yaml")


if __name__ == "__main__":
    main()
