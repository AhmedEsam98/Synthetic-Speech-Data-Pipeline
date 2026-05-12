"""
ssdp/src/synthesize_audio.py — Stage 2: TTS Synthesis.

Default provider: Edge TTS (completely free, no API key needed)
  - Uses Microsoft Edge's online speech engine
  - Voice: ar-EG-SalmaNeural — native Egyptian Arabic neural voice
  - Same voice as paid Azure Cognitive Services, exposed for free via Edge

Audio output: 16kHz mono WAV, normalised to -3 dBFS.
Resumable: per-file checkpoint skips already-synthesised clips on re-run.
"""
from __future__ import annotations

import asyncio
import io
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import (
    Checkpoint, load_config, read_jsonl,
    setup_logging, with_retry, write_manifest,
)

try:
    import edge_tts
    _HAS_EDGE_TTS = True
except ImportError:
    _HAS_EDGE_TTS = False

try:
    from pydub import AudioSegment
    from pydub.effects import normalize
    _HAS_PYDUB = True
except ImportError:
    _HAS_PYDUB = False


EDGE_TTS_VOICE = "ar-EG-SalmaNeural"


# ── Audio helpers ─────────────────────────────────────────────────────────────

def _get_duration(wav_path: str) -> float:
    if not _HAS_PYDUB:
        return 0.0
    try:
        seg = AudioSegment.from_wav(wav_path)
        return round(len(seg) / 1000.0, 3)
    except Exception:
        return 0.0


def _quality_flags(wav_path: str, min_dur: float, max_dur: float, min_rms: int) -> list[str]:
    if not _HAS_PYDUB:
        return []
    flags = []
    try:
        seg = AudioSegment.from_wav(wav_path)
        dur = len(seg) / 1000.0
        if dur < min_dur:
            flags.append(f"too_short:{dur:.2f}s")
        if dur > max_dur:
            flags.append(f"too_long:{dur:.2f}s")
        if seg.rms < min_rms:
            flags.append(f"low_rms:{seg.rms}")
    except Exception as e:
        flags.append(f"read_error:{e}")
    return flags


# ── Edge TTS synthesis ────────────────────────────────────────────────────────

async def _synth_edge_async(text: str, mp3_path: str):
    """Synthesise with Edge TTS and save as MP3."""
    communicate = edge_tts.Communicate(text, voice=EDGE_TTS_VOICE)
    await communicate.save(mp3_path)


def _synth_edge(text: str, wav_path: str, sample_rate: int = 16000):
    """Synthesise with Edge TTS, convert to 16kHz mono WAV."""
    if not _HAS_EDGE_TTS:
        raise RuntimeError("edge-tts not installed. Run: pip install edge-tts")

    mp3_path = wav_path.replace(".wav", ".mp3")
    asyncio.run(_synth_edge_async(text, mp3_path))

    if _HAS_PYDUB:
        seg = AudioSegment.from_mp3(mp3_path)
        seg = seg.set_channels(1).set_frame_rate(sample_rate)
        seg = normalize(seg, headroom=3.0)
        seg.export(wav_path, format="wav")
        Path(mp3_path).unlink(missing_ok=True)  # remove temp mp3
    else:
        # No pydub: keep the mp3
        Path(mp3_path).rename(wav_path.replace(".wav", ".mp3"))


# ── Optional providers (Azure / ElevenLabs) ───────────────────────────────────

def _synth_azure(text: str, wav_path: str, cfg: dict):
    try:
        import azure.cognitiveservices.speech as speechsdk
    except ImportError:
        raise RuntimeError("pip install azure-cognitiveservices-speech")
    key    = os.environ.get(cfg["api_key_env"])
    region = os.environ.get(cfg["region_env"])
    if not key or not region:
        raise RuntimeError(f"Missing env vars: {cfg['api_key_env']} / {cfg['region_env']}")
    sc = speechsdk.SpeechConfig(subscription=key, region=region)
    sc.speech_synthesis_voice_name = cfg["voice_name"]
    ac = speechsdk.audio.AudioOutputConfig(filename=wav_path)
    synth = speechsdk.SpeechSynthesizer(speech_config=sc, audio_config=ac)
    result = synth.speak_text_async(text).get()
    if result.reason != speechsdk.ResultReason.SynthesizingAudioCompleted:
        raise RuntimeError(f"Azure TTS failed: {result.reason}")


def _synth_elevenlabs(text: str, wav_path: str, cfg: dict):
    import requests
    api_key = os.environ.get(cfg["api_key_env"])
    if not api_key:
        raise RuntimeError(f"Missing env var: {cfg['api_key_env']}")
    url  = f"https://api.elevenlabs.io/v1/text-to-speech/{cfg['voice_id']}"
    resp = requests.post(url, json={
        "text": text, "model_id": cfg["model"],
        "voice_settings": {"stability": cfg["stability"], "similarity_boost": cfg["similarity_boost"]},
    }, headers={"xi-api-key": api_key}, timeout=30)
    resp.raise_for_status()
    if _HAS_PYDUB:
        seg = AudioSegment.from_mp3(io.BytesIO(resp.content))
        seg = seg.set_channels(1).set_frame_rate(16000)
        normalize(seg, headroom=3.0).export(wav_path, format="wav")
    else:
        with open(wav_path.replace(".wav", ".mp3"), "wb") as f:
            f.write(resp.content)


def _get_synth_fn(tcfg: dict):
    provider = tcfg["provider"]
    if provider == "edge_tts":
        return lambda text, wav: _synth_edge(text, wav, tcfg["sample_rate"])
    elif provider == "azure":
        return lambda text, wav: _synth_azure(text, wav, tcfg["azure"])
    elif provider == "elevenlabs":
        return lambda text, wav: _synth_elevenlabs(text, wav, tcfg["elevenlabs"])
    else:
        raise ValueError(f"Unknown TTS provider: {provider}")


# ── Main ──────────────────────────────────────────────────────────────────────

def run(cfg_path: str = "config/pipeline.yaml", dry_run: bool = False):
    cfg  = load_config(cfg_path)
    tcfg = cfg["tts"]
    qcfg = cfg["review"]["auto_quality"]
    log  = setup_logging(cfg["logging"]["log_file"], cfg["logging"]["level"])
    log.info(f"=== Stage 2: TTS Synthesis (provider={tcfg['provider']}) ===")

    prompts_file = cfg["prompt_generation"]["output_file"]
    if not Path(prompts_file).exists():
        log.error(f"Prompts file not found: {prompts_file}. Run Stage 1 first.")
        sys.exit(1)

    records    = read_jsonl(prompts_file)
    output_dir = Path(tcfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = Checkpoint(tcfg["checkpoint_file"])

    log.info(f"Loaded {len(records)} prompts")

    synth_fn = _get_synth_fn(tcfg) if not dry_run else None
    results  = []
    ok = flagged = failed = skipped = 0

    for i, r in enumerate(records):
        uid      = r["id"]
        wav_path = str(output_dir / f"{uid}.wav")

        if checkpoint.is_done(uid):
            skipped += 1
            continue

        if dry_run:
            results.append({**r, "audio_path": wav_path, "duration_seconds": 2.5,
                             "quality_flags": [], "provider": "dry_run", "status": "ok",
                             "synthesised_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
            checkpoint.mark_done(uid)
            ok += 1
            continue

        try:
            with_retry(lambda wp=wav_path, t=r["text"]: synth_fn(t, wp),
                       attempts=tcfg["retry_attempts"],
                       delay=tcfg["retry_delay_seconds"],
                       logger=log)
        except Exception as exc:
            log.warning(f"  FAIL {uid}: {exc}")
            checkpoint.mark_failed(uid, str(exc))
            failed += 1
            continue

        duration = _get_duration(wav_path)
        flags    = _quality_flags(wav_path,
                                   qcfg["min_duration_seconds"],
                                   qcfg["max_duration_seconds"],
                                   qcfg["min_audio_rms"])
        status   = "ok" if not flags else "flagged"
        if flags:
            flagged += 1
        else:
            ok += 1

        result = {**r, "audio_path": wav_path, "duration_seconds": duration,
                  "quality_flags": flags, "provider": tcfg["provider"], "status": status,
                  "synthesised_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        results.append(result)
        checkpoint.mark_done(uid, {"wav": wav_path, "duration": duration})

        if (i + 1) % 20 == 0 or (i + 1) == len(records):
            log.info(f"  {i+1}/{len(records)} — ok={ok} flagged={flagged} failed={failed} skipped={skipped}")

        # Small pause to avoid rate-limiting on Edge TTS
        time.sleep(0.3)

    write_manifest(tcfg["manifest_file"], results)
    log.info(f"Stage 2 complete. ok={ok}, flagged={flagged}, failed={failed}, skipped={skipped}")
    return results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",  default="config/pipeline.yaml")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    run(args.config, dry_run=args.dry_run)
