"""
ssdp/src/export_dataset.py — Stage 4: Export training-ready dataset.

Output format: HuggingFace AudioFolder
────────────────────────────────────────
Chosen because:
  1. Compatible with `datasets.load_dataset("audiofolder", ...)` out of the box.
  2. Whisper fine-tuning tutorials (official HuggingFace docs) use this format.
  3. Trivially convertible to Mozilla CommonVoice TSV if needed.
  4. Plain directory + JSONL — no binary blobs, easy to inspect and version.

Structure produced:
  data/export/
  ├── train/
  │   ├── audio/
  │   │   ├── abc12345.wav
  │   │   └── …
  │   └── metadata.jsonl
  ├── validation/
  │   ├── audio/
  │   └── metadata.jsonl
  └── test/
      ├── audio/
      └── metadata.jsonl

metadata.jsonl row:
  {
    "file_name": "audio/abc12345.wav",   ← relative to the split directory
    "transcription": "بيقول إيه؟",
    "domain": "everyday_conversation",
    "length_class": "short",
    "duration_seconds": 1.23,
    "quality_score": 1.0,
    "provider": "gtts"
  }

quality_score ∈ [0, 1] derived from: no quality flags → 1.0; each flag → –0.25.

CommonVoice TSV export is also generated for compatibility.
"""
from __future__ import annotations

import csv
import json
import os
import random
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import load_config, read_jsonl, setup_logging, write_manifest


def _quality_score(flags: list[str]) -> float:
    """Convert auto-quality flags to a [0,1] score."""
    score = 1.0
    for flag in flags:
        if "too_short" in flag or "too_long" in flag or "low_rms" in flag:
            score -= 0.25
        elif "read_error" in flag:
            score -= 0.5
    return max(0.0, round(score, 3))


def _split(records: list[dict], ratios: dict, seed: int = 42) -> dict[str, list[dict]]:
    """Stratified split preserving domain distribution."""
    rng = random.Random(seed)
    by_domain: dict[str, list[dict]] = {}
    for r in records:
        by_domain.setdefault(r.get("domain", "unknown"), []).append(r)

    splits: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}
    for domain_records in by_domain.values():
        rng.shuffle(domain_records)
        n = len(domain_records)
        n_val  = max(1, round(n * ratios["validation"])) if n >= 3 else 0
        n_test = max(1, round(n * ratios["test"]))       if n >= 3 else 0
        n_train = n - n_val - n_test
        splits["train"]      += domain_records[:n_train]
        splits["validation"] += domain_records[n_train:n_train + n_val]
        splits["test"]       += domain_records[n_train + n_val:]

    return splits


def _write_hf_split(split_name: str, records: list[dict],
                    export_dir: Path, include_quality: bool, log):
    split_dir = export_dir / split_name
    audio_dir = split_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    meta_path = split_dir / "metadata.jsonl"

    written = 0
    missing = 0
    with open(meta_path, "w", encoding="utf-8") as mf:
        for r in records:
            src = r.get("audio_path", "")
            if not src or not Path(src).exists():
                log.warning(f"  Audio not found, skipping: {src}")
                missing += 1
                continue

            uid = r["id"]
            dst = audio_dir / f"{uid}.wav"
            shutil.copy2(src, dst)

            score = _quality_score(r.get("quality_flags", []))
            row: dict = {
                "file_name": f"audio/{uid}.wav",
                "transcription": r["text"],
                "domain": r.get("domain", ""),
                "length_class": r.get("length_class", ""),
                "duration_seconds": r.get("duration_seconds", 0),
                "provider": r.get("provider", ""),
            }
            if include_quality:
                row["quality_score"] = score
                row["quality_flags"] = r.get("quality_flags", [])
                row["review_note"]   = r.get("note", "")
            mf.write(json.dumps(row, ensure_ascii=False) + "\n")
            written += 1

    log.info(f"  {split_name}: {written} samples written ({missing} skipped — missing audio)")
    return written


def _write_common_voice_tsv(records: list[dict], export_dir: Path, log):
    """Write a Mozilla Common Voice-compatible TSV."""
    tsv_path = export_dir / "validated.tsv"
    with open(tsv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["client_id", "path", "sentence", "up_votes", "down_votes",
                           "age", "gender", "accents", "locale", "segment"],
            delimiter="\t",
        )
        writer.writeheader()
        for r in records:
            writer.writerow({
                "client_id": "ssdp_synthetic",
                "path": r.get("audio_path", ""),
                "sentence": r["text"],
                "up_votes": 1,
                "down_votes": 0,
                "age": "",
                "gender": "",
                "accents": "egyptian",
                "locale": "ar-EG",
                "segment": r.get("domain", ""),
            })
    log.info(f"  CommonVoice TSV: {tsv_path}")


def run(cfg_path: str = "config/pipeline.yaml", from_review: bool = True):
    cfg = load_config(cfg_path)
    ecfg = cfg["export"]
    log = setup_logging(cfg["logging"]["log_file"], cfg["logging"]["level"])
    log.info("=== Stage 4: Export Dataset ===")

    # Decide input source: reviewed JSONL (from reviewer) or raw audio manifest
    if from_review and Path(ecfg["input_file"]).exists():
        records = read_jsonl(ecfg["input_file"])
        # Filter to accepted only
        accepted = [r for r in records if r.get("decision") == "accepted"]
        log.info(f"Loaded {len(records)} reviewed records → {len(accepted)} accepted")
        records = accepted
    else:
        # Fallback: use all audio manifest records that are not flagged
        manifest_path = cfg["tts"]["manifest_file"]
        if not Path(manifest_path).exists():
            log.error(f"Neither reviewed JSONL nor audio manifest found. Run earlier stages first.")
            sys.exit(1)
        with open(manifest_path, encoding="utf-8") as f:
            all_records = json.load(f)["records"]
        records = [r for r in all_records if r.get("status") in ("ok", "flagged")]
        log.info(f"No review file found — using all {len(records)} synthesised records")

    if not records:
        log.warning("No records to export.")
        return

    export_dir = Path(ecfg["output_dir"])
    export_dir.mkdir(parents=True, exist_ok=True)

    splits = _split(records, ecfg["split_ratios"])
    log.info(f"Split: train={len(splits['train'])}, "
             f"val={len(splits['validation'])}, test={len(splits['test'])}")

    total_written = 0
    for split_name, split_records in splits.items():
        written = _write_hf_split(
            split_name, split_records, export_dir,
            ecfg["include_quality_scores"], log,
        )
        total_written += written

    _write_common_voice_tsv(records, export_dir, log)

    # Write a dataset card (README.md) for HuggingFace Hub compatibility
    readme = f"""---
language:
- ar
dialect: egyptian-arabic
task_categories:
- automatic-speech-recognition
pretty_name: SSDP Egyptian Arabic Synthetic Speech
---

# Synthetic Egyptian Arabic Speech Dataset

Generated by the **Synthetic Speech Data Pipeline (SSDP)**.

| Split | Samples |
|-------|---------|
| train | {len(splits['train'])} |
| validation | {len(splits['validation'])} |
| test | {len(splits['test'])} |

## Usage

```python
from datasets import load_dataset
ds = load_dataset("audiofolder", data_dir="data/export")
```

## Fields
- `transcription`: Egyptian Arabic text (العامية المصرية)
- `domain`: one of everyday_conversation, commerce_and_services, …
- `length_class`: short / medium / long
- `duration_seconds`: audio duration
- `quality_score`: automated quality score ∈ [0, 1]
- `provider`: TTS system used

## Caveats
- Audio generated by {cfg['tts']['provider']} — see README for dialect fidelity notes.
- All samples are synthetic; model may over-fit to TTS voice characteristics.
"""
    (export_dir / "README.md").write_text(readme, encoding="utf-8")

    log.info(f"Stage 4 complete. {total_written} samples exported to {export_dir}/")
    return export_dir


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="SSDP Stage 4: Export Dataset")
    parser.add_argument("--config", default="config/pipeline.yaml")
    parser.add_argument("--no-review", action="store_true",
                        help="Export all synthesised records without review filter")
    args = parser.parse_args()
    run(args.config, from_review=not args.no_review)
