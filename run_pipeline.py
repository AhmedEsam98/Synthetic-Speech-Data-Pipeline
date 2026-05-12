#!/usr/bin/env python3
"""
ssdp/run_pipeline.py — End-to-end pipeline runner.

Usage:
  python run_pipeline.py                    # Run all stages
  python run_pipeline.py --stages 1 2       # Run only stages 1 and 2
  python run_pipeline.py --dry-run          # Validate config, no API calls
  python run_pipeline.py --config custom.yaml
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.utils import load_config, setup_logging


def main():
    parser = argparse.ArgumentParser(
        description="SSDP — Synthetic Speech Data Pipeline for Egyptian Arabic"
    )
    parser.add_argument("--config", default="config/pipeline.yaml",
                        help="Path to pipeline YAML config")
    parser.add_argument("--stages", nargs="+", type=int, choices=[1, 2, 3, 4],
                        default=[1, 2, 3, 4], help="Which stages to run")
    parser.add_argument("--dry-run", action="store_true",
                        help="Run without making API/TTS calls")
    args = parser.parse_args()

    cfg = load_config(args.config)
    log = setup_logging(cfg["logging"]["log_file"], cfg["logging"]["level"])

    log.info("=" * 60)
    log.info("  Synthetic Speech Data Pipeline — Egyptian Arabic")
    log.info(f"  Config: {args.config}")
    log.info(f"  Stages: {args.stages}")
    log.info(f"  Dry-run: {args.dry_run}")
    log.info("=" * 60)

    stage_times = {}

    if 1 in args.stages:
        from src.generate_prompts import run as run_stage1
        t0 = time.time()
        run_stage1(args.config, dry_run=args.dry_run)
        stage_times[1] = time.time() - t0

    if 2 in args.stages:
        from src.synthesize_audio import run as run_stage2
        t0 = time.time()
        run_stage2(args.config, dry_run=args.dry_run)
        stage_times[2] = time.time() - t0

    if 3 in args.stages:
        from src.build_review_ui import run as run_stage3
        t0 = time.time()
        run_stage3(args.config)
        stage_times[3] = time.time() - t0
        if not args.dry_run:
            log.info("")
            log.info(">>> ACTION REQUIRED: Review the samples <<<")
            log.info("  1. Open data/reviewed/review_ui.html in your browser")
            log.info("  2. Listen to each clip and Accept / Reject / Skip")
            log.info("  3. Click 'Export reviewed.jsonl' → save to data/reviewed/reviewed.jsonl")
            log.info("  4. Re-run with --stages 4 to export the training dataset")
            log.info("")

    if 4 in args.stages:
        from src.export_dataset import run as run_stage4
        t0 = time.time()
        run_stage4(args.config)
        stage_times[4] = time.time() - t0

    log.info("=" * 60)
    log.info("Pipeline complete. Stage timings:")
    for stage, elapsed in stage_times.items():
        log.info(f"  Stage {stage}: {elapsed:.1f}s")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
