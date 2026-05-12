# Synthetic Speech Data Pipeline (SSDP) — Egyptian Arabic

A production-grade pipeline for generating, synthesising, reviewing, and exporting synthetic Egyptian Arabic speech training data for STT model fine-tuning.

---

## Quick Start

```bash
# Install dependencies
pip install groq edge-tts pydub tqdm pytest pyyaml python-dotenv

# Run end-to-end (requires GROQ_API_KEY in your .env file)
python run_pipeline.py

# Or run stages individually
python run_pipeline.py --stages 1        # Generate prompts
python run_pipeline.py --stages 2        # Synthesise audio
python run_pipeline.py --stages 3        # Build review UI
# → Open data/reviewed/review_ui.html and review samples
# → Export reviewed.jsonl from the UI → save to data/reviewed/reviewed.jsonl
python run_pipeline.py --stages 4        # Export training dataset

# Dry-run (no API calls, validates config and logic)
python run_pipeline.py --dry-run

# Run tests
pytest tests/ -v
```

---

## Architecture

```
run_pipeline.py
    │
    ├── Stage 1: generate_prompts.py
    │   ├── Plan batches (domain × length distribution)
    │   ├── Call Groq API (llama3-70b-8192) with Egyptian Arabic system prompt
    │   ├── Write data/raw_text/prompts.jsonl  (one record per utterance)
    │   └── Checkpoint per batch → resumable
    │
    ├── Stage 2: synthesize_audio.py
    │   ├── Load prompts.jsonl
    │   ├── Synthesise each utterance via TTS provider (gTTS / Azure / ElevenLabs)
    │   ├── Normalise to −3 dBFS, convert to 16kHz mono WAV
    │   ├── Run automated quality checks (duration, RMS)
    │   ├── Write data/audio/<id>.wav
    │   └── Checkpoint per file → resumable
    │
    ├── Stage 3: build_review_ui.py
    │   └── Generate data/reviewed/review_ui.html
    │       (self-contained HTML; reviewer opens in browser, rates clips, exports JSONL)
    │
    └── Stage 4: export_dataset.py
        ├── Load reviewed.jsonl (accepted samples only)
        ├── Stratified train/val/test split (80/10/10) by domain
        ├── Copy audio files + write metadata.jsonl per split
        └── Also export Mozilla CommonVoice TSV for compatibility
```

---

## Stage 1 — Prompt Generation

### Approach

We use **Groq** (`llama3-70b-8192`) as the generation engine rather than scraping existing text corpora. Rationale:

1. **Dialect control**: Egyptian Arabic (`ʕāmmiyya`) is difficult to source cleanly — most Arabic text online is MSA. The Llama 3 model can be prompted to produce authentic colloquial text with explicit phonological and lexical constraints.
2. **Domain diversity**: We specify 8 domains with distinct vocabulary and speech patterns, ensuring the resulting STT model generalises across realistic use cases.
3. **Length distribution**: Short (3–8 words), medium (9–20), and long (21–40) utterances mirror the distribution of real speech turns.

### Egyptian Arabic Dialect Features (injected into system prompt)

| Feature | Example |
|---------|---------|
| ق → أ substitution | قهوة → أهوة, قلب → 'الب |
| Colloquial verb morphology | بيروح، هيجي، اتكلم، بعمل |
| Discourse markers / fillers | يعني، بس، عشان، طب، ماشي، خلاص |
| Egyptian-specific vocabulary | عربية (car), أوضة (room), عيل (kid), شنطة (bag) |
| Code-switching | موبايل، كمبيوتر، أوكي، أوبر، واتساب |
| Colloquial numbers | تلاتة، أربعة (not ثلاثة) |

### Domains

| Domain | Share |
|--------|-------|
| Everyday conversation | 25% |
| Commerce & services | 15% |
| Transport & navigation | 10% |
| Food & restaurants | 10% |
| News & current events | 10% |
| Health & medical | 10% |
| Entertainment & culture | 10% |
| Education & work | 10% |

### Output format: `prompts.jsonl`

```jsonl
{"id": "4771fcec", "text": "أنا بروح الشغل كل يوم بالمترو عشان الزحمة بتاخد تلت ساعة في العربية", "domain": "everyday_conversation", "length_class": "medium", "batch_id": "everyday_conversation__medium__000", "generated_at": "2025-01-01T00:00:00Z"}
```

---

## Stage 2 — TTS Synthesis

### Provider Strategy

| Provider | Dialect Fidelity | Cost | Recommended for |
|----------|-----------------|------|-----------------|
| **gTTS** (default) | ⚠️ MSA-leaning | Free | Development / CI |
| **Azure `ar-EG-SalmaNeural`** | ✅ Native Egyptian Arabic | ~$4/1M chars | Production |
| **ElevenLabs `eleven_multilingual_v2`** | ✅ Good prosody | ~$0.30/1K chars | High-quality samples |

**Production recommendation**: Use **Azure Cognitive Services** with the `ar-EG-SalmaNeural` voice. This is a native Egyptian Arabic neural voice that handles the dialect's phonology, including the [g] realization of ج and Egyptian prosody patterns. Configure via:

```yaml
tts:
  provider: azure
  azure:
    api_key_env: AZURE_SPEECH_KEY
    region_env: AZURE_SPEECH_REGION
    voice_name: ar-EG-SalmaNeural
    output_format: riff-16khz-16bit-mono-pcm
```

### Audio Processing

Every clip is:
1. Converted to **16kHz mono WAV** (standard for Whisper, wav2vec2, Conformer)
2. Normalised to **−3 dBFS** to reduce cross-clip volume variance
3. Checked for duration bounds (0.5 s – 30 s) and minimum RMS (silence detection)

### Resumability

A per-file JSON checkpoint (`data/audio/.checkpoint.json`) records completed IDs. Re-running Stage 2 skips already-synthesised files — safe to interrupt and resume a long synthesis run.

---

## Stage 3 — Review

### Design

The review interface is a **self-contained single HTML file** (`data/reviewed/review_ui.html`). No server required — the reviewer opens it in any browser.

**Why this approach?**
- Zero infrastructure: works offline, no Flask/FastAPI setup
- Audio files are referenced by relative path (configurable base path in the UI)
- Decisions persist to `localStorage` — safe to close/reopen mid-review
- One-click **Export** downloads `reviewed.jsonl`

**Keyboard shortcuts**: `A` accept · `R` reject · `S` skip · `Space` play audio · `←/→` navigate

### What reviewers look for

| Issue | Sign |
|-------|------|
| MSA instead of dialect | Formal vocabulary, no fillers |
| Mispronounced text | TTS misreads words — especially code-switches |
| Clipping / silence | Audio starts/ends abruptly or is near-silent |
| Wrong prosody | Unnaturally flat or fast delivery |
| Encoding artifacts | Buzzing, distortion |

### Automated quality signals

Stage 2 attaches `quality_flags` to each record before review:
- `too_short:<Xs>` — under 0.5 s (likely synthesis failure)
- `too_long:<Xs>` — over 30 s (likely runaway synthesis)
- `low_rms:<N>` — near-silence, possible empty audio

Flagged samples are highlighted in the review UI. Reviewers can still accept them.

---

## Stage 4 — Export

### Format: HuggingFace AudioFolder

```
data/export/
├── train/
│   ├── audio/
│   │   └── *.wav
│   └── metadata.jsonl
├── validation/
│   ├── audio/
│   └── metadata.jsonl
└── test/
    ├── audio/
    └── metadata.jsonl
```

**Why AudioFolder?**
- Native `datasets.load_dataset("audiofolder", ...)` support — compatible with Whisper fine-tuning scripts and trl/SFTTrainer out of the box
- Human-readable: plain files + JSONL, no binary blobs
- Trivially uploadable to HuggingFace Hub

**metadata.jsonl row**:
```json
{
  "file_name": "audio/4771fcec.wav",
  "transcription": "أنا بروح الشغل كل يوم بالمترو عشان الزحمة بتاخد تلت ساعة في العربية",
  "domain": "everyday_conversation",
  "length_class": "medium",
  "duration_seconds": 5.695,
  "quality_score": 1.0,
  "quality_flags": [],
  "provider": "gtts"
}
```

**Split**: Stratified 80/10/10 by domain, so each split contains the same domain distribution.

A **Mozilla CommonVoice-compatible TSV** (`validated.tsv`) is also exported for interoperability.

**HuggingFace usage**:
```python
from datasets import load_dataset
ds = load_dataset("audiofolder", data_dir="data/export")
# → DatasetDict with train/validation/test splits
```

---

## Configuration

All tunable parameters are in `config/pipeline.yaml`. Nothing is hard-coded in source. Key parameters:

```yaml
prompt_generation:
  total_prompts: 200        # Scale up for production
  model: llama3-70b-8192

tts:
  provider: gtts            # Change to "azure" for production
  sample_rate: 16000

export:
  split_ratios:
    train: 0.80
    validation: 0.10
    test: 0.10
```

---

## Observed Quality Issues & Limitations

### Prompt Quality
- **MSA leakage**: Even with explicit prompting, Llama occasionally produces partial MSA phrasing — particularly in domain-specific vocabulary (medical, legal). Mitigation: the dialect notes in the system prompt catch most cases; reviewers catch the rest.
- **Formulaic repetition**: Adjacent batches for the same domain can produce structurally similar sentences. Mitigation: batch IDs are unique per domain/length/index; future work should add deduplication with embedding similarity.

### Audio Quality (gTTS)
- **Dialect fidelity**: gTTS produces MSA-accented Arabic. It does not capture ج→[g], ق→[ʔ], or Egyptian prosody. **This is the most significant quality issue** in the default configuration. Production deployments must use Azure `ar-EG-SalmaNeural`.
- **Prosody**: TTS prosody is flat compared to spontaneous speech. A model fine-tuned only on TTS data may fail on natural speech. Mitigation: blend with real data; use VTLP or speed perturbation augmentation.

### Synthetic Data Risks
- **TTS artefacts**: The model may learn to recognise TTS voice characteristics as a signal — overfitting to the synthesis engine rather than the language. Mitigation: use multiple TTS voices/providers; apply audio augmentation (room impulse response, noise).
- **Distribution mismatch**: Script-derived text lacks disfluencies, repairs, and the overlapping speech of real conversation. Mitigation: explicitly include disfluency patterns in prompt generation; add real-world data for robustness.
- **Dialect uniformity**: All samples share the same "polished" variant of Egyptian Arabic. Real speakers exhibit age, gender, and regional (Cairo vs. Alexandria vs. Upper Egypt) variation. Mitigation: use voice cloning or multiple TTS speakers.

---

## Intermediate Artifacts

| Artifact | Path | Description |
|----------|------|-------------|
| Prompts JSONL | `data/raw_text/prompts.jsonl` | All generated utterances |
| Prompts manifest | `data/raw_text/manifest.json` | Count + metadata per batch |
| Audio files | `data/audio/*.wav` | 16kHz mono WAV per utterance |
| Audio manifest | `data/audio/manifest.json` | Duration, flags, status per file |
| Synthesis checkpoint | `data/audio/.checkpoint.json` | Resumability state |
| Review UI | `data/reviewed/review_ui.html` | Browser-based review tool |
| Reviewed JSONL | `data/reviewed/reviewed.jsonl` | Accept/reject decisions |
| Pipeline log | `logs/pipeline.log` | Full run log |

---

## Running Tests

```bash
pytest tests/ -v
# 20 tests covering:
#   - Checkpoint persistence and deduplication
#   - JSONL / manifest round-trips
#   - Batch planning (uniqueness, coverage, batch-size bounds)
#   - Quality scoring
#   - Dataset split correctness (no overlap, full coverage)
#   - Stage 1 dry-run integration test
```

---

## Trade-offs Summary

| Decision | Choice | Trade-off |
|----------|--------|-----------|
| Text generation | Groq API | Fast and high quality dialect control vs. API dependency |
| Default TTS | gTTS | Free / zero-config vs. poor dialect fidelity |
| Production TTS | Azure ar-EG-SalmaNeural | Native dialect vs. cost ($4/1M chars) |
| Review UI | HTML file | Zero infrastructure vs. limited to ~500 samples |
| Export format | HuggingFace AudioFolder | Ecosystem compatibility vs. less flexible than custom format |
| Audio format | 16kHz mono WAV | STT training standard vs. larger file size vs. MP3 |
| Resumability | JSON checkpoint | Simple and reliable vs. not atomic under concurrent writes |
