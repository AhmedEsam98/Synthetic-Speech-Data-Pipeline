"""
ssdp/tests/test_pipeline.py — Tests for critical pipeline logic.

Run with: pytest tests/ -v
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).parent.parent))


# ── Utils tests ────────────────────────────────────────────────────────────────

class TestCheckpoint:
    def test_mark_and_check_done(self, tmp_path):
        from src.utils import Checkpoint
        cp = Checkpoint(str(tmp_path / "cp.json"))
        assert not cp.is_done("abc")
        cp.mark_done("abc", {"foo": 1})
        assert cp.is_done("abc")

    def test_mark_failed(self, tmp_path):
        from src.utils import Checkpoint
        cp = Checkpoint(str(tmp_path / "cp.json"))
        cp.mark_failed("xyz", "network error")
        stats = cp.stats()
        assert stats["failed"] == 1
        assert stats["completed"] == 0

    def test_persistence(self, tmp_path):
        from src.utils import Checkpoint
        path = str(tmp_path / "cp.json")
        cp1 = Checkpoint(path)
        cp1.mark_done("item1")
        # Reload
        cp2 = Checkpoint(path)
        assert cp2.is_done("item1")

    def test_no_duplicates(self, tmp_path):
        from src.utils import Checkpoint
        cp = Checkpoint(str(tmp_path / "cp.json"))
        cp.mark_done("dup")
        cp.mark_done("dup")
        cp.mark_done("dup")
        assert cp.stats()["completed"] == 1


class TestMakeId:
    def test_deterministic(self):
        from src.utils import make_id
        text = "أنا بروح البيت"
        assert make_id(text) == make_id(text)

    def test_different_texts_differ(self):
        from src.utils import make_id
        assert make_id("text one") != make_id("text two")

    def test_length(self):
        from src.utils import make_id
        assert len(make_id("any text")) == 8


class TestJsonl:
    def test_roundtrip(self, tmp_path):
        from src.utils import append_jsonl, read_jsonl
        path = str(tmp_path / "test.jsonl")
        records = [
            {"id": "a1", "text": "مرحبا"},
            {"id": "b2", "text": "إزيك"},
        ]
        for r in records:
            append_jsonl(path, r)
        loaded = read_jsonl(path)
        assert loaded == records


class TestManifest:
    def test_write_and_load(self, tmp_path):
        from src.utils import write_manifest, load_manifest
        path = str(tmp_path / "manifest.json")
        records = [{"id": "x", "text": "hello"}]
        write_manifest(path, records)
        loaded = load_manifest(path)
        assert loaded == records
        # Manifest also has metadata
        with open(path) as f:
            raw = json.load(f)
        assert raw["count"] == 1
        assert "generated_at" in raw


# ── Prompt generation tests ───────────────────────────────────────────────────

class TestPlanBatches:
    def _cfg(self, total=40, batch_size=10):
        return {
            "total_prompts": total,
            "batch_size": batch_size,
            "domains": {
                "everyday_conversation": 0.5,
                "commerce_and_services": 0.5,
            },
            "length_distribution": {
                "short":  {"min_words": 3,  "max_words": 8,  "ratio": 0.25},
                "medium": {"min_words": 9,  "max_words": 20, "ratio": 0.50},
                "long":   {"min_words": 21, "max_words": 40, "ratio": 0.25},
            },
        }

    def test_batch_ids_unique(self):
        from src.generate_prompts import plan_batches
        batches = plan_batches(self._cfg())
        ids = [b["batch_id"] for b in batches]
        assert len(ids) == len(set(ids))

    def test_all_counts_positive(self):
        from src.generate_prompts import plan_batches
        batches = plan_batches(self._cfg())
        for b in batches:
            assert b["count"] > 0

    def test_respects_batch_size(self):
        from src.generate_prompts import plan_batches
        batches = plan_batches(self._cfg(batch_size=5))
        for b in batches:
            assert b["count"] <= 5

    def test_all_domains_present(self):
        from src.generate_prompts import plan_batches
        batches = plan_batches(self._cfg())
        domains = {b["domain"] for b in batches}
        assert "everyday_conversation" in domains
        assert "commerce_and_services" in domains


# ── Export / quality score tests ──────────────────────────────────────────────

class TestQualityScore:
    def test_no_flags(self):
        from src.export_dataset import _quality_score
        assert _quality_score([]) == 1.0

    def test_each_flag_deducts(self):
        from src.export_dataset import _quality_score
        assert _quality_score(["too_short:0.2s"]) == 0.75
        assert _quality_score(["too_short:0.2s", "low_rms:50"]) == 0.5

    def test_min_zero(self):
        from src.export_dataset import _quality_score
        assert _quality_score(["too_short", "too_long", "low_rms", "read_error"]) >= 0.0


class TestSplit:
    def _make_records(self, n, domains=("dom_a", "dom_b")):
        records = []
        for i in range(n):
            records.append({
                "id": f"id{i:04d}",
                "text": f"نص {i}",
                "domain": domains[i % len(domains)],
            })
        return records

    def test_all_records_assigned(self):
        from src.export_dataset import _split
        records = self._make_records(30)
        splits = _split(records, {"train": 0.8, "validation": 0.1, "test": 0.1})
        total = sum(len(v) for v in splits.values())
        assert total == 30

    def test_no_overlap(self):
        from src.export_dataset import _split
        records = self._make_records(30)
        splits = _split(records, {"train": 0.8, "validation": 0.1, "test": 0.1})
        all_ids = []
        for split_records in splits.values():
            all_ids.extend(r["id"] for r in split_records)
        assert len(all_ids) == len(set(all_ids))

    def test_small_dataset(self):
        """Should not crash on tiny datasets."""
        from src.export_dataset import _split
        records = self._make_records(3)
        splits = _split(records, {"train": 0.8, "validation": 0.1, "test": 0.1})
        total = sum(len(v) for v in splits.values())
        assert total == 3


# ── Integration: dry-run stage 1 ──────────────────────────────────────────────

class TestDryRunStage1:
    def test_dry_run_creates_files(self, tmp_path, monkeypatch):
        """Stage 1 dry-run should produce JSONL and manifest without API calls."""
        import yaml
        cfg = {
            "prompt_generation": {
                "provider": "groq",
                "model": "llama3-70b-8192",
                "total_prompts": 4,
                "batch_size": 2,
                "max_tokens_per_batch": 500,
                "output_file": str(tmp_path / "prompts.jsonl"),
                "manifest_file": str(tmp_path / "manifest.json"),
                "domains": {"everyday_conversation": 1.0},
                "length_distribution": {
                    "short":  {"min_words": 3, "max_words": 8,  "ratio": 1.0},
                },
                "dialect_notes": "",
            },
            "logging": {"log_file": str(tmp_path / "test.log"), "level": "WARNING"},
        }
        cfg_path = str(tmp_path / "cfg.yaml")
        with open(cfg_path, "w") as f:
            yaml.dump(cfg, f)

        from src.generate_prompts import run
        run(cfg_path, dry_run=True)

        assert Path(cfg["prompt_generation"]["output_file"]).exists()
        assert Path(cfg["prompt_generation"]["manifest_file"]).exists()

        records = []
        with open(cfg["prompt_generation"]["output_file"]) as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
        assert len(records) >= 2  # at least 1 per batch; dedup may reduce exact count
        for r in records:
            assert "id" in r and "text" in r and "domain" in r
