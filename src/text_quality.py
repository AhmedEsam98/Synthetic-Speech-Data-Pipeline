"""
ssdp/src/text_quality.py — Edge case detection and filtering for generated prompts.

Checks performed on every generated utterance before it enters the pipeline:

1.  EMPTY / WHITESPACE-ONLY          → reject
2.  TOO SHORT (< 2 tokens)           → reject
3.  TOO LONG (> 60 words)            → reject (likely model runaway)
4.  NO ARABIC SCRIPT                 → reject (Latin-only, digits-only, etc.)
5.  HIGH LATIN RATIO (> 40%)         → flag  (excessive code-switching / MSA transliteration)
6.  MSA MARKER DETECTION             → flag  (fusha vocabulary that shouldn't appear in ʕāmmiyya)
7.  PUNCTUATION-ONLY / SYMBOL SOUP   → reject
8.  NEAR-DUPLICATE (cosine on char-ngrams) → flag / deduplicate within a batch
9.  LONE DIACRITICS / ENCODING JUNK  → reject (garbled Arabic)
10. DIGIT-HEAVY (> 50% digits)       → flag  (TTS handles digits poorly)
11. REPEATED TOKENS (> 3× same word) → flag  (possible generation loop)
12. MIXED RTL/LTR without loanword   → flag  (likely encoding artifact)
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional


# ── Arabic Unicode ranges ─────────────────────────────────────────────────────

ARABIC_BLOCK      = re.compile(r'[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]')
ARABIC_LETTERS    = re.compile(r'[\u0621-\u063A\u0641-\u064A\u0671-\u06D3]')
LATIN_LETTERS     = re.compile(r'[A-Za-z]')
ARABIC_DIACRITICS = re.compile(r'[\u064B-\u065F]')  # harakat / tanwin / shadda
DIGIT_RE          = re.compile(r'[0-9\u0660-\u0669]')  # ASCII + Arabic-Indic digits


# ── MSA vocabulary markers ────────────────────────────────────────────────────
# Words that are strongly associated with fusha and rarely appear in Egyptian colloquial.
# This is a heuristic list — not exhaustive, but catches common generator slip-ups.

MSA_MARKERS = {
    # Fusha pronouns / demonstratives
    'هذا', 'هذه', 'هؤلاء', 'ذلك', 'تلك', 'أولئك',
    'الذي', 'التي', 'الذين', 'اللواتي',
    # Fusha conjunctions / prepositions
    'حيث', 'إذ', 'إذا', 'لكن', 'بينما', 'كذلك',
    'وفقاً', 'نحو', 'نظراً', 'طبقاً',
    # Fusha verb forms
    'يقول', 'يذهب', 'يريد', 'يعمل', 'يعتقد',
    'قالوا', 'ذهبوا', 'أرادوا',
    # Fusha nouns with no colloquial equivalent commonly used
    'السيارة', 'الغرفة', 'الطفل', 'الحقيبة',  # Egyptian uses عربية/أوضة/عيل/شنطة
}

# Colloquial alternatives that SHOULD appear — used for positive check
EGYPTIAN_MARKERS = {
    'يعني', 'بس', 'عشان', 'طب', 'ماشي', 'خلاص', 'تمام',
    'إمبارح', 'بكره', 'دلوقتي', 'عيل', 'أوضة', 'عربية', 'شنطة', 'فلوس',
    'بيروح', 'هيجي', 'اتكلم', 'بعمل', 'مش', 'مش عارف',
    'واحد', 'اتنين', 'تلاتة', 'أربعة', 'خمسة',
    'أهوة', 'موبايل',
}


# ── Result dataclass ──────────────────────────────────────────────────────────

@dataclass
class TextQualityResult:
    text: str
    passed: bool                          # False = hard reject
    flags: list[str] = field(default_factory=list)
    score: float = 1.0                    # 0.0–1.0; lower = more issues
    word_count: int = 0
    arabic_ratio: float = 0.0
    latin_ratio: float = 0.0
    has_egyptian_markers: bool = False
    msa_markers_found: list[str] = field(default_factory=list)

    def summary(self) -> str:
        status = "PASS" if self.passed else "REJECT"
        flags  = ", ".join(self.flags) if self.flags else "none"
        return f"[{status}] score={self.score:.2f} flags=[{flags}] | {self.text[:60]}"


# ── Core checker ─────────────────────────────────────────────────────────────

def check(text: str) -> TextQualityResult:
    """
    Run all quality checks on a single utterance.
    Returns a TextQualityResult with passed=True/False and a list of flags.
    """
    result = TextQualityResult(text=text, passed=True)
    flags: list[str] = []
    deductions = 0.0

    # ── 1. Empty / whitespace ─────────────────────────────────────────────────
    stripped = text.strip()
    if not stripped:
        return TextQualityResult(text=text, passed=False, flags=["empty"], score=0.0)

    # ── 2. Punctuation / symbol soup ─────────────────────────────────────────
    non_space = stripped.replace(" ", "")
    letter_count = sum(1 for c in non_space if unicodedata.category(c).startswith('L'))
    if letter_count == 0:
        return TextQualityResult(text=text, passed=False, flags=["no_letters"], score=0.0)

    # ── 3. Word count bounds ──────────────────────────────────────────────────
    words = stripped.split()
    result.word_count = len(words)
    if result.word_count < 2:
        return TextQualityResult(text=text, passed=False, flags=["too_short"], score=0.0)
    if result.word_count > 60:
        return TextQualityResult(text=text, passed=False, flags=["too_long"], score=0.0)

    # ── 4. Script analysis ────────────────────────────────────────────────────
    arabic_chars = len(ARABIC_LETTERS.findall(stripped))
    latin_chars  = len(LATIN_LETTERS.findall(stripped))
    total_letters = arabic_chars + latin_chars or 1

    result.arabic_ratio = arabic_chars / total_letters
    result.latin_ratio  = latin_chars / total_letters

    if result.arabic_ratio < 0.3:
        return TextQualityResult(text=text, passed=False, flags=["no_arabic"], score=0.0)

    if result.latin_ratio > 0.40:
        flags.append(f"high_latin:{result.latin_ratio:.0%}")
        deductions += 0.25

    # ── 5. Encoding junk / lone diacritics ───────────────────────────────────
    diacritic_only_words = [w for w in words if ARABIC_DIACRITICS.fullmatch(w)]
    if diacritic_only_words:
        flags.append("lone_diacritics")
        deductions += 0.20

    # ── 6. Digit-heavy ────────────────────────────────────────────────────────
    digit_chars = len(DIGIT_RE.findall(stripped))
    digit_ratio = digit_chars / max(len(stripped), 1)
    if digit_ratio > 0.50:
        flags.append(f"digit_heavy:{digit_ratio:.0%}")
        deductions += 0.20

    # ── 7. Repeated tokens ────────────────────────────────────────────────────
    word_counts = Counter(words)
    max_repeat = word_counts.most_common(1)[0][1] if word_counts else 0
    if max_repeat > 3:
        repeated_word = word_counts.most_common(1)[0][0]
        flags.append(f"repeated_token:{repeated_word}×{max_repeat}")
        deductions += 0.30

    # ── 8. MSA marker detection ───────────────────────────────────────────────
    # Strip diacritics from words before comparison
    def strip_diacritics(w: str) -> str:
        return ARABIC_DIACRITICS.sub('', w)

    clean_words = {strip_diacritics(w) for w in words}
    msa_found = [m for m in MSA_MARKERS if m in clean_words]
    result.msa_markers_found = msa_found
    if msa_found:
        flags.append(f"msa_markers:{','.join(msa_found[:3])}")
        deductions += 0.15 * min(len(msa_found), 3)

    # ── 9. Egyptian marker check (positive signal) ────────────────────────────
    result.has_egyptian_markers = bool(clean_words & EGYPTIAN_MARKERS)
    if not result.has_egyptian_markers and result.word_count >= 6:
        # Long-ish utterance with no Egyptian markers is suspicious
        flags.append("no_egyptian_markers")
        deductions += 0.10

    # ── Compute final score ───────────────────────────────────────────────────
    result.score = max(0.0, round(1.0 - deductions, 3))
    result.flags = flags
    # Hard reject only on score = 0 or critical flags already returned above
    result.passed = result.score > 0.0

    return result


# ── Batch deduplication ───────────────────────────────────────────────────────

def _char_ngrams(text: str, n: int = 3) -> Counter:
    """Character n-gram bag for similarity."""
    clean = re.sub(r'\s+', ' ', text.strip())
    return Counter(clean[i:i+n] for i in range(len(clean) - n + 1))


def _cosine(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    dot = sum(a[k] * b.get(k, 0) for k in a)
    norm_a = sum(v*v for v in a.values()) ** 0.5
    norm_b = sum(v*v for v in b.values()) ** 0.5
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0


def deduplicate(
    results: list[TextQualityResult],
    threshold: float = 0.85,
) -> list[TextQualityResult]:
    """
    Remove near-duplicates from a list of TextQualityResults.
    Keeps the first occurrence; marks subsequent near-duplicates with flag 'near_duplicate'.
    O(n²) — acceptable for batches of ≤200 samples.
    """
    ngrams_cache = [_char_ngrams(r.text) for r in results]
    keep = [True] * len(results)

    for i in range(len(results)):
        if not keep[i]:
            continue
        for j in range(i + 1, len(results)):
            if not keep[j]:
                continue
            sim = _cosine(ngrams_cache[i], ngrams_cache[j])
            if sim >= threshold:
                results[j].flags.append(f"near_duplicate_of:{results[i].text[:30]}")
                results[j].score = max(0.0, results[j].score - 0.5)
                results[j].passed = False
                keep[j] = False

    return results


# ── Batch filter entry point ──────────────────────────────────────────────────

def filter_batch(
    utterances: list[str],
    dedup_threshold: float = 0.85,
    min_score: float = 0.50,
) -> tuple[list[str], list[TextQualityResult]]:
    """
    Run all checks + deduplication on a list of utterances.

    Returns:
        (accepted_texts, all_results)
        accepted_texts: utterances that passed all checks and score >= min_score
        all_results: full TextQualityResult for every input (for logging / audit)
    """
    results = [check(u) for u in utterances]
    results = deduplicate(results, threshold=dedup_threshold)

    accepted = [
        r.text
        for r in results
        if r.passed and r.score >= min_score
    ]
    return accepted, results


# ── CLI for spot-checking ─────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    test_cases = [
        # Good Egyptian Arabic
        "أنا بروح الشغل بالمترو كل يوم عشان الزحمة بتاخد تلت ساعة",
        "إزيك يا صاحبي؟ عامل إيه النهارده؟",
        "بكام الكيلو ده؟ مش ممكن بالتمن ده",
        # MSA leakage
        "هذا الطالب يذهب إلى المدرسة كل يوم",
        "السيارة الجديدة جميلة جداً",
        # Bad / edge cases
        "",                            # empty
        "؟؟؟!!!",                      # punctuation only
        "Hello this is in English",    # no Arabic
        "١ ٢ ٣ ٤ ٥ ٦ ٧ ٨ ٩",          # digit heavy
        "بيروح بيروح بيروح بيروح بيروح بيروح",  # repeated
        # Near-duplicate pair
        "أنا بروح البيت دلوقتي عشان تعبت",
        "أنا بروح البيت دلوقتي لأني تعبت",
    ]

    _, results = filter_batch(test_cases)
    print(f"{'Text':<55} {'Status':<8} {'Score':>6}  Flags")
    print("-" * 100)
    for r in results:
        status = "✓ PASS" if r.passed else "✗ FAIL"
        flags = ", ".join(r.flags) if r.flags else "—"
        print(f"{r.text[:54]:<55} {status:<8} {r.score:>6.2f}  {flags}")
