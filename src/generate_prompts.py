"""
ssdp/src/generate_prompts.py — Stage 1: Generate Egyptian Arabic text prompts.

Uses Google Gemini (gemini-2.0-flash) — free tier:
  15 requests/minute, 1500 requests/day.
  Get your key at: https://aistudio.google.com/app/apikey
  Set it in .env as: GEMINI_API_KEY=...
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import (
    Checkpoint, append_jsonl, load_config, make_id,
    setup_logging, with_retry, write_manifest,
)
from src.text_quality import filter_batch

try:
    # pyrefly: ignore [missing-import]
    from groq import Groq
    _HAS_GROQ = True
except ImportError:
    _HAS_GROQ = False


SYSTEM_PROMPT = """You are an expert in Egyptian Arabic (العامية المصرية / Colloquial Egyptian).
Your task is to generate natural, authentic Egyptian Arabic utterances for speech synthesis training data.

CRITICAL REQUIREMENTS:
1. Write ONLY in Egyptian Arabic colloquial — never in Modern Standard Arabic (فصحى).
2. Apply authentic Egyptian phonological features in spelling:
   - ق → أ or just omit (قلب → 'الب or أالب, قهوة → أهوة)
   - Use Egyptian colloquial verb patterns: بيروح، هيجي، اتكلم، بعمل، مش عارف
3. Use Egyptian vocabulary: عربية (car), أوضة (room), عيل/ولد (kid), شنطة (bag),
   فلوس (money), أهل (family), ناس (people), شارع (street)
4. Include natural fillers/discourse markers: يعني، بس، عشان، طب، ماشي، خلاص، تمام
5. Include natural code-switching loanwords where appropriate: موبايل، كمبيوتر، أوكي، باي
6. Use colloquial numbers: واحد، اتنين، تلاتة، أربعة، خمسة (not ثلاثة)
7. Write numbers as words, not digits.
8. DO NOT write translations or explanations — Arabic text only.
9. Output ONLY valid JSON — no preamble, no markdown fences."""

DOMAIN_INSTRUCTIONS: dict[str, str] = {
    "everyday_conversation":    "Greetings, small talk, family, daily routines, neighbors, café chat.",
    "commerce_and_services":    "Shopping, bargaining, prices, orders, complaints, customer service.",
    "transport_and_navigation": "Directions, taxis, metro, traffic (زحمة), Uber.",
    "food_and_restaurants":     "Ordering food, street food (كشري، فول، طعمية), describing taste, the bill.",
    "news_and_current_events":  "Football commentary, local events Cairo/Alexandria, announcements.",
    "health_and_medical":       "Symptoms, pharmacy, appointments, family health.",
    "entertainment_and_culture":"TV shows, football, music, cinema, weekend plans.",
    "education_and_work":       "School, university, work tasks, office, meetings.",
}

LENGTH_INSTRUCTIONS: dict[str, str] = {
    "short":  "3 to 8 words. Very short utterances, phrases, or quick replies.",
    "medium": "9 to 20 words. Complete natural sentences.",
    "long":   "21 to 40 words. Longer turns with some elaboration.",
}


def _build_prompt(domain: str, length: str, count: int) -> str:
    return (
        f"{SYSTEM_PROMPT}\n\n"
        f"Generate {count} Egyptian Arabic utterances.\n"
        f"Domain: {domain.replace('_', ' ').title()}\n"
        f"Context: {DOMAIN_INSTRUCTIONS[domain]}\n"
        f"Length: {LENGTH_INSTRUCTIONS[length]}\n\n"
        f'Return JSON: {{"utterances": ["...", ...]}}\n'
        f"Egyptian Arabic only. Valid JSON only."
    )


def _call_groq(client, model_name: str, prompt: str) -> list[str]:
    chat_completion = client.chat.completions.create(
        messages=[{"role": "user", "content": prompt}],
        model=model_name,
        response_format={"type": "json_object"},
    )
    raw = chat_completion.choices[0].message.content.strip()
    return json.loads(raw)["utterances"]


def plan_batches(cfg: dict) -> list[dict]:
    total      = cfg["total_prompts"]
    domains    = cfg["domains"]
    lengths    = cfg["length_distribution"]
    batch_size = cfg["batch_size"]
    batches    = []
    for domain, domain_ratio in domains.items():
        domain_count = round(total * domain_ratio)
        for length, length_cfg in lengths.items():
            length_count = round(domain_count * length_cfg["ratio"])
            if length_count == 0:
                continue
            num_batches = math.ceil(length_count / batch_size)
            for i in range(num_batches):
                count = min(batch_size, length_count - i * batch_size)
                if count <= 0:
                    break
                batches.append({
                    "domain":   domain,
                    "length":   length,
                    "count":    count,
                    "batch_id": f"{domain}__{length}__{i:03d}",
                })
    return batches


def run(cfg_path: str = "config/pipeline.yaml", dry_run: bool = False):
    cfg  = load_config(cfg_path)
    pcfg = cfg["prompt_generation"]
    log  = setup_logging(cfg["logging"]["log_file"], cfg["logging"]["level"])
    log.info("=== Stage 1: Prompt Generation (Groq) ===")

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key and not dry_run:
        log.error("GROQ_API_KEY not set. Add it to your .env file.")
        sys.exit(1)

    output_file     = pcfg["output_file"]
    manifest_file   = pcfg["manifest_file"]
    checkpoint_file = output_file.replace(".jsonl", ".checkpoint.json")
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)

    checkpoint = Checkpoint(checkpoint_file)
    client     = None
    model_name = pcfg.get("model", "llama3-70b-8192")

    if not _HAS_GROQ and not dry_run:
        log.error("The 'groq' package is not installed. Please run: pip install -r requirements.txt")
        sys.exit(1)

    if _HAS_GROQ and not dry_run:
        client = Groq(api_key=api_key)

    batches = plan_batches(pcfg)
    log.info(f"Planned {len(batches)} batches → target {pcfg['total_prompts']} prompts")

    all_records     = []
    total_generated = 0

    for batch in batches:
        bid = batch["batch_id"]

        if checkpoint.is_done(bid):
            log.info(f"  [skip] {bid} already done")
            continue

        log.info(f"  Generating {bid}  (n={batch['count']})")

        if dry_run:
            utterances = [
                f"جملة تجريبية رقم {i+1} في المجموعة رقم {bid} للتحقق من التشغيل"
                for i in range(batch["count"])
            ]
        else:
            prompt = _build_prompt(batch["domain"], batch["length"], batch["count"])
            try:
                utterances = with_retry(
                    lambda p=prompt: _call_groq(client, model_name, p),
                    attempts=3, delay=2.0, logger=log,
                )
            except Exception as exc:
                log.error(f"  FAILED {bid}: {exc}")
                checkpoint.mark_failed(bid, str(exc))
                continue

        accepted_texts, quality_results = filter_batch(utterances, min_score=0.50)

        rejected = [r for r in quality_results if not r.passed]
        if rejected:
            log.info(f"  ⚠ {bid}: {len(rejected)} filtered out")
            for r in rejected:
                log.info(f"      [{','.join(r.flags)}] {r.text[:60]}")

        records = []
        for text in accepted_texts:
            qr = next((r for r in quality_results if r.text == text), None)
            record = {
                "id":            make_id(text),
                "text":          text,
                "domain":        batch["domain"],
                "length_class":  batch["length"],
                "batch_id":      bid,
                "generated_at":  time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "quality_score": qr.score if qr else 1.0,
                "quality_flags": qr.flags if qr else [],
                "msa_markers":   qr.msa_markers_found if qr else [],
            }
            append_jsonl(output_file, record)
            records.append(record)
            all_records.append(record)

        total_generated += len(records)
        checkpoint.mark_done(bid, {"count": len(records), "filtered": len(rejected)})
        log.info(f"  ✓ {bid}: {len(records)}/{len(utterances)} kept (total: {total_generated})")

        # Groq is very fast, but let's add a small delay to respect free tier limits
        if not dry_run:
            time.sleep(2)

    write_manifest(manifest_file, all_records)
    log.info(f"Stage 1 complete. {total_generated} prompts → {output_file}")
    return all_records


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",  default="config/pipeline.yaml")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    run(args.config, dry_run=args.dry_run)
