"""Tests for Devanagari->Roman Hinglish transliteration, classification, and confidence."""

from __future__ import annotations

import math

import pytest
from stt.config import PostprocessingConfig
from stt.models import (
    ConfidenceSource,
    Language,
    OutputStyle,
    ProviderTranscript,
    TranscriptSegment,
    WordTiming,
)
from stt.postprocessing import (
    DefaultTranscriptPostprocessor,
    DevanagariRomanizer,
    classify_language_and_style,
    contains_devanagari,
    resolve_confidence,
)


class TestDevanagariRomanizer:
    @pytest.mark.parametrize(
        ("source", "expected"),
        [
            ("नमन", "naman"),
            ("रमेश", "ramesh"),
            ("करना", "karna"),
            ("लड़का", "ladka"),
            ("बोलना", "bolna"),
            ("रुपये", "rupaye"),
            ("मतलब", "matlab"),
            ("बचपन", "bachpan"),
            ("नमस्ते", "namaste"),
            ("धन्यवाद", "dhanyavad"),
            ("कंपनी", "kampani"),
            ("हिंदी", "hindi"),
            ("ज्ञान", "gyan"),
            ("पुत्र", "putra"),
            ("ज़्यादा", "zyada"),
            ("फ़ोन", "fon"),
            ("पाँच सौ रुपये लिख दो", "panch sau rupaye likh do"),
            ("रमेश को ५०० रुपये दे दिए।", "ramesh ko 500 rupaye de diye."),
        ],
    )
    def test_transliterates_hindi_to_natural_roman_hinglish(
        self, source: str, expected: str
    ) -> None:
        romanizer = DevanagariRomanizer()
        result = romanizer.romanize(source)
        assert result == expected
        assert not contains_devanagari(result)

    def test_preserves_mixed_english_and_numbers(self) -> None:
        romanizer = DevanagariRomanizer()
        mixed = "Ramesh को 500 rupees का bill भेज दो।"
        result = romanizer.romanize(mixed)
        assert result == "Ramesh ko 500 rupees ka bill bhej do."
        assert not contains_devanagari(result)

    def test_preserves_pure_english_unchanged(self) -> None:
        romanizer = DevanagariRomanizer()
        text = "Please send the invoice of 1500 rupees to Sharma Traders."
        assert romanizer.romanize(text) == text


class TestLanguageAndStyleClassification:
    def test_pure_english_classification(self) -> None:
        lang, style = classify_language_and_style(
            raw_text="Send an invoice for 500 dollars to Acme Corp.",
            roman_text="Send an invoice for 500 dollars to Acme Corp.",
            provider_language="en-US",
        )
        assert lang is Language.ENGLISH
        assert style is OutputStyle.PURE_ENGLISH

    def test_pure_english_with_ambiguous_short_words_not_misclassified(self) -> None:
        lang, style = classify_language_and_style(
            raw_text="Do not go to the bus stop in the rain.",
            roman_text="Do not go to the bus stop in the rain.",
            provider_language="en",
        )
        assert lang is Language.ENGLISH
        assert style is OutputStyle.PURE_ENGLISH

    def test_devanagari_hindi_classified_as_hindi_with_hinglish_output_style(
        self,
    ) -> None:
        lang, style = classify_language_and_style(
            raw_text="मेरा नाम नमन है",
            roman_text="mera nam naman hai",
            provider_language="hi-IN",
        )
        assert lang is Language.HINDI
        assert style is OutputStyle.HINGLISH

    def test_mixed_devanagari_and_english_classified_as_hinglish(self) -> None:
        lang, style = classify_language_and_style(
            raw_text="आज का total हिसाब बताओ",
            roman_text="aaj ka total hisab batao",
            provider_language=None,
        )
        assert lang is Language.HINGLISH
        assert style is OutputStyle.HINGLISH

    def test_romanized_hinglish_detected_even_without_provider_language(self) -> None:
        lang, style = classify_language_and_style(
            raw_text="kal subah payment mil gaya hai",
            roman_text="kal subah payment mil gaya hai",
            provider_language="en-IN",
        )
        assert lang is Language.HINGLISH
        assert style is OutputStyle.HINGLISH


class TestConfidenceResolution:
    def test_uses_provider_confidence_first(self) -> None:
        transcript = ProviderTranscript(text="hello", confidence=0.88, avg_logprob=-0.5)
        score, source = resolve_confidence(transcript, final_text="hello")
        assert score == pytest.approx(0.88)
        assert source is ConfidenceSource.PROVIDER

    def test_empty_text_returns_zero_confidence(self) -> None:
        transcript = ProviderTranscript(text="   ", confidence=0.95)
        score, source = resolve_confidence(transcript, final_text="")
        assert score == 0.0
        assert source is ConfidenceSource.EMPTY

    def test_uses_duration_weighted_segment_confidences(self) -> None:
        transcript = ProviderTranscript(
            text="aaj ka hisab",
            segments=(
                TranscriptSegment(
                    text="aaj ka", start_seconds=0.0, end_seconds=1.0, confidence=0.6
                ),
                TranscriptSegment(
                    text="hisab", start_seconds=1.0, end_seconds=4.0, confidence=1.0
                ),
            ),
        )
        score, source = resolve_confidence(transcript, final_text="aaj ka hisab")
        # Weighted: (0.6 * 1 + 1.0 * 3) / 4 = 0.9
        assert score == pytest.approx(0.9)
        assert source is ConfidenceSource.SEGMENTS

    def test_uses_word_confidences_when_segment_confidence_absent(self) -> None:
        transcript = ProviderTranscript(
            text="hello world",
            segments=(
                TranscriptSegment(
                    text="hello world",
                    words=(
                        WordTiming(word="hello", confidence=0.8),
                        WordTiming(word="world", confidence=1.0),
                    ),
                ),
            ),
        )
        score, source = resolve_confidence(transcript, final_text="hello world")
        assert score == pytest.approx(0.9)
        assert source is ConfidenceSource.WORDS

    def test_uses_avg_logprob_when_no_explicit_scores(self) -> None:
        transcript = ProviderTranscript(text="ramesh ko bhej do", avg_logprob=-0.2)
        score, source = resolve_confidence(transcript, final_text="ramesh ko bhej do")
        assert score == pytest.approx(math.exp(-0.2), rel=1e-4)
        assert source is ConfidenceSource.LOGPROB

    def test_falls_back_to_default_confidence(self) -> None:
        transcript = ProviderTranscript(text="test")
        score, source = resolve_confidence(
            transcript, final_text="test", default_confidence=0.5
        )
        assert score == pytest.approx(0.5)
        assert source is ConfidenceSource.DEFAULT


class TestDefaultTranscriptPostprocessor:
    def test_romanizes_segments_and_words(self) -> None:
        post = DefaultTranscriptPostprocessor(PostprocessingConfig(min_confidence=0.7))
        transcript = ProviderTranscript(
            text="रमेश को 500 रुपये दे दिए।",
            confidence=0.91,
            language="hi",
            segments=(
                TranscriptSegment(
                    text="रमेश को 500 रुपये दे दिए।",
                    start_seconds=0.0,
                    end_seconds=2.5,
                    confidence=0.91,
                    words=(
                        WordTiming(
                            word="रमेश",
                            start_seconds=0.0,
                            end_seconds=0.6,
                            confidence=0.95,
                        ),
                        WordTiming(
                            word="रुपये",
                            start_seconds=1.2,
                            end_seconds=1.7,
                            confidence=0.88,
                        ),
                    ),
                ),
            ),
        )

        processed = post.process(transcript, provider_name="stub")
        assert processed.text == "ramesh ko 500 rupaye de diye."
        assert processed.raw_text == "रमेश को 500 रुपये दे दिए।"
        assert processed.was_romanized is True
        assert processed.output_style is OutputStyle.HINGLISH
        assert processed.segments[0].text == "ramesh ko 500 rupaye de diye."
        assert processed.segments[0].words[0].word == "ramesh"
        assert processed.segments[0].words[1].word == "rupaye"
