"""
ssdp/src/utils.py — Shared utilities for the SSDP pipeline.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from pathlib import Path

# Load .env automatically so callers never need to source it manually
try:
    from dotenv import load_dotenv
    # Walk up from this file to find .env (works regardless of cwd)
    _env_path = Path(__file__).parent.parent / ".env"
    load_dotenv(_env_path)
except ImportError:
    pass  # python-dotenv not installed; rely on shell environment
from pathlib import Path
from typing import Any

import yaml


# ── Logging ──────────────────────────────────────────────────────────────────

def setup_logging(log_file: str | None = None, level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger("ssdp")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger


# ── Config ────────────────────────────────────────────────────────────────────

def load_config(path: str = "config/pipeline.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


# ── Checkpointing ─────────────────────────────────────────────────────────────

class Checkpoint:
    """Simple JSON-backed checkpoint for resumable long-running stages."""

    def __init__(self, path: str):
        self.path = Path(path)
        self._data: dict[str, Any] = self._load()

    def _load(self) -> dict:
        if self.path.exists():
            with open(self.path, encoding="utf-8") as f:
                return json.load(f)
        return {"completed": [], "failed": [], "meta": {}}

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self._data, f, ensure_ascii=False, indent=2)

    def is_done(self, item_id: str) -> bool:
        return item_id in self._data["completed"]

    def mark_done(self, item_id: str, meta: dict | None = None):
        if item_id not in self._data["completed"]:
            self._data["completed"].append(item_id)
        if meta:
            self._data["meta"][item_id] = meta
        self._save()

    def mark_failed(self, item_id: str, reason: str):
        entry = {"id": item_id, "reason": reason, "ts": time.time()}
        self._data["failed"].append(entry)
        self._save()

    def stats(self) -> dict:
        return {
            "completed": len(self._data["completed"]),
            "failed": len(self._data["failed"]),
        }


# ── Manifest ──────────────────────────────────────────────────────────────────

def write_manifest(path: str, records: list[dict]):
    """Write a JSON manifest summarising a pipeline stage's outputs."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "count": len(records),
        "records": records,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)


def load_manifest(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)["records"]


# ── JSONL helpers ─────────────────────────────────────────────────────────────

def append_jsonl(path: str, record: dict):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_jsonl(path: str) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


# ── ID / hashing ──────────────────────────────────────────────────────────────

def make_id(text: str) -> str:
    """Stable 8-char ID derived from text content."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]


# ── Retry ─────────────────────────────────────────────────────────────────────

def with_retry(fn, attempts: int = 3, delay: float = 2.0, logger=None):
    """Call fn with exponential-backoff retries."""
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:
            if attempt == attempts:
                raise
            wait = delay * (2 ** (attempt - 1))
            if logger:
                logger.warning(f"Attempt {attempt} failed: {exc}. Retrying in {wait}s…")
            time.sleep(wait)
