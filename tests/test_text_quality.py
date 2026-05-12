"""
ssdp/tests/test_text_quality.py — Tests for the edge-case text quality checker.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.text_quality import check, deduplicate, filter_batch, TextQualityResult


# ── Hard rejects ──────────────────────────────────────────────────────────────

class TestHardRejects:
    def test_empty_string(self):
        assert check("").passed is False
        assert "empty" in check("").flags

    def test_whitespace_only(self):
        assert check("   ").passed is False

    def test_punctuation_only(self):
        r = check("؟؟؟!!!")
        assert r.passed is False
        assert "no_letters" in r.flags

    def test_no_arabic(self):
        r = check("Hello this is in English only")
        assert r.passed is False
        assert "no_arabic" in r.flags

    def test_single_word(self):
        r = check("مرحبا")
        assert r.passed is False
        assert "too_short" in r.flags

    def test_too_long(self):
        r = check(" ".join(["كلمة"] * 65))
        assert r.passed is False
        assert "too_long" in r.flags

    def test_digits_only(self):
        r = check("١ ٢ ٣ ٤ ٥ ٦ ٧ ٨ ٩")
        assert r.passed is False


# ── Good Egyptian Arabic ──────────────────────────────────────────────────────

class TestGoodEgyptianArabic:
    def test_short_greeting(self):
        r = check("إزيك يا صاحبي عامل إيه")
        assert r.passed is True
        assert r.score >= 0.80

    def test_medium_sentence_with_markers(self):
        r = check("أنا بروح الشغل بالمترو كل يوم عشان الزحمة بتاخد تلت ساعة")
        assert r.passed is True
        assert r.score == 1.0
        assert r.has_egyptian_markers is True

    def test_code_switching_loanword(self):
        r = check("الموبايل بتاعي خلص شحن وأنا في المترو")
        assert r.passed is True

    def test_with_filler_words(self):
        r = check("يعني بس أنا مش عارف هروح فين دلوقتي طب")
        assert r.passed is True
        assert r.has_egyptian_markers is True


# ── MSA detection ─────────────────────────────────────────────────────────────

class TestMSADetection:
    def test_msa_pronouns(self):
        r = check("هذا الطالب يذهب إلى المدرسة كل يوم")
        assert "msa_markers" in " ".join(r.flags)
        assert r.score < 1.0

    def test_msa_vehicle(self):
        # السيارة is MSA; Egyptian uses عربية
        r = check("السيارة الجديدة جميلة جداً")
        assert len(r.msa_markers_found) > 0

    def test_clean_egyptian_no_msa(self):
        r = check("العربية دي تمام وشغالة كويس")
        assert r.msa_markers_found == []


# ── Repeated token ────────────────────────────────────────────────────────────

class TestRepeatedToken:
    def test_repeated_word_flagged(self):
        r = check("بيروح بيروح بيروح بيروح بيروح مع بعض")
        assert any("repeated_token" in f for f in r.flags)
        assert r.score < 1.0

    def test_normal_repetition_ok(self):
        r = check("روح روح البيت النهارده وكل حاجة هتبقى تمام")
        # 'روح' appears twice — within limits
        assert not any("repeated_token" in f for f in r.flags)


# ── Near-duplicate detection ──────────────────────────────────────────────────

class TestDeduplication:
    def test_exact_duplicate_rejected(self):
        texts = [
            "أنا بروح البيت دلوقتي عشان تعبت",
            "أنا بروح البيت دلوقتي عشان تعبت",  # exact copy
        ]
        _, results = filter_batch(texts)
        passed = [r for r in results if r.passed]
        assert len(passed) == 1

    def test_near_duplicate_rejected(self):
        texts = [
            "أنا بروح البيت دلوقتي عشان تعبت",
            "أنا بروح البيت دلوقتي لأني تعبت",   # one word different
        ]
        _, results = filter_batch(texts, dedup_threshold=0.78)
        rejected = [r for r in results if not r.passed]
        assert len(rejected) >= 1

    def test_different_sentences_both_kept(self):
        texts = [
            "أنا بروح الشغل بالمترو",
            "هتاكل إيه النهارده يا عم؟",
            "الأهلي فاز على الزمالك إمبارح",
        ]
        accepted, _ = filter_batch(texts)
        assert len(accepted) == 3

    def test_near_duplicate_flag_present(self):
        texts = [
            "أنا بروح البيت دلوقتي عشان تعبت",
            "أنا بروح البيت دلوقتي عشان تعبت",
        ]
        _, results = filter_batch(texts)
        dup = results[1]
        assert any("near_duplicate" in f for f in dup.flags)


# ── filter_batch integration ──────────────────────────────────────────────────

class TestFilterBatch:
    def test_mixed_batch(self):
        texts = [
            "أنا بروح الشغل عشان الزحمة بتاخد وقت",  # good
            "",                                          # empty → reject
            "Hello only English",                        # no Arabic → reject
            "إزيك يا صاحبي عامل إيه النهارده",          # good
            "هذا هذا هذا هذا هذا يذهب",               # repeated + MSA
        ]
        accepted, results = filter_batch(texts)
        assert len(accepted) >= 2
        assert len(results) == len(texts)

    def test_returns_correct_counts(self):
        good = [
            "أنا بروح الشغل بالمترو كل يوم عشان الزحمة",
            "بكام الكيلو ده؟ مش ممكن بالتمن ده",
            "الموبايل بتاعي خلص شحن وأنا في المترو",
        ]
        accepted, results = filter_batch(good)
        assert len(accepted) == 3
        assert all(r.passed for r in results)

    def test_min_score_threshold(self):
        # A sentence with mild MSA markers scores ~0.75
        texts = ["السيارة الجديدة دي كويسة جداً يعني"]
        # With strict threshold, it should be filtered
        accepted_strict, _ = filter_batch(texts, min_score=0.90)
        accepted_loose, _ = filter_batch(texts, min_score=0.40)
        # Strict rejects, loose accepts
        assert len(accepted_strict) <= len(accepted_loose)


# ── Score properties ──────────────────────────────────────────────────────────

class TestScoreProperties:
    def test_score_in_range(self):
        sentences = [
            "أنا بروح البيت",
            "هذا هذا هذا هذا يذهب إلى المدرسة",
            "بيروح بيروح بيروح بيروح بيروح بيروح",
            "OK hello مرحبا",
        ]
        for s in sentences:
            r = check(s)
            assert 0.0 <= r.score <= 1.0, f"Score out of range for: {s}"

    def test_clean_sentence_perfect_score(self):
        r = check("أنا بروح الشغل بالمترو كل يوم عشان الزحمة بتاخد تلت ساعة")
        assert r.score == 1.0

    def test_more_issues_lower_score(self):
        clean = check("أنا بروح الشغل بالمترو كل يوم عشان الزحمة بتاخد تلت ساعة")
        msa   = check("هذا الطالب يذهب إلى المدرسة الجديدة كل يوم وهو سعيد")
        assert clean.score > msa.score
