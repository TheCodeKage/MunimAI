"""Romanization, Hinglish/English classification, and confidence calibration."""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from stt.config import PostprocessingConfig
from stt.models import (
    ConfidenceSource,
    Language,
    OutputStyle,
    ProviderTranscript,
    TranscriptSegment,
    WordTiming,
)

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_DEVANAGARI_WORD_RE = re.compile(r"[\u0900-\u097F]+")
_LATIN_WORD_RE = re.compile(r"[A-Za-z]+")
_MULTISPACE_RE = re.compile(r"\s+")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:!?])")

_HALANT = "\u094d"
_NUKTA = "\u093c"
_ANUSVARA = "\u0902"
_CHANDRABINDU = "\u0901"
_VISARGA = "\u0903"

_LABIAL_CONSONANTS = frozenset({"प", "फ", "ब", "भ", "म"})
_FINAL_SCHWA_PRESERVING_SECOND = frozenset({"र", "य", "व", "ल"})

_INDEPENDENT_VOWELS: dict[str, str] = {
    "अ": "a",
    "आ": "aa",
    "इ": "i",
    "ई": "ee",
    "उ": "u",
    "ऊ": "oo",
    "ऋ": "ri",
    "ए": "e",
    "ऐ": "ai",
    "ओ": "o",
    "औ": "au",
    "ऑ": "o",
    "ऍ": "e",
    "ॲ": "a",
}

_CONSONANTS: dict[str, str] = {
    "क": "k",
    "ख": "kh",
    "ग": "g",
    "घ": "gh",
    "ङ": "ng",
    "च": "ch",
    "छ": "chh",
    "ज": "j",
    "झ": "jh",
    "ञ": "ny",
    "ट": "t",
    "ठ": "th",
    "ड": "d",
    "ढ": "dh",
    "ण": "n",
    "त": "t",
    "थ": "th",
    "द": "d",
    "ध": "dh",
    "न": "n",
    "प": "p",
    "फ": "ph",
    "ब": "b",
    "भ": "bh",
    "म": "m",
    "य": "y",
    "र": "r",
    "ल": "l",
    "ळ": "l",
    "व": "v",
    "श": "sh",
    "ष": "sh",
    "स": "s",
    "ह": "h",
}

_NUKTA_CONSONANTS: dict[str, str] = {
    "क": "q",
    "ख": "kh",
    "ग": "gh",
    "ज": "z",
    "ड": "d",
    "ढ": "dh",
    "फ": "f",
    "य": "y",
}

# Precomposed Unicode Devanagari nukta code points -> base consonant
_PRECOMPOSED_NUKTA: dict[str, str] = {
    "\u0958": "क",  # क़
    "\u0959": "ख",  # ख़
    "\u095a": "ग",  # ग़
    "\u095b": "ज",  # ज़
    "\u095c": "ड",  # ड़
    "\u095d": "ढ",  # ढ़
    "\u095e": "फ",  # फ़
    "\u095f": "य",  # य़
}

_MATRAS: dict[str, str] = {
    "\u093e": "a",  # ा
    "\u093f": "i",  # ि
    "\u0940": "i",  # ी
    "\u0941": "u",  # ु
    "\u0942": "oo",  # ू
    "\u0943": "ri",  # ृ
    "\u0945": "e",  # ॅ
    "\u0947": "e",  # े
    "\u0948": "ai",  # ै
    "\u0949": "o",  # ॉ
    "\u094b": "o",  # ो
    "\u094c": "au",  # ौ
}

_DEVANAGARI_DIGITS: dict[str, str] = {
    "०": "0",
    "१": "1",
    "२": "2",
    "३": "3",
    "४": "4",
    "५": "5",
    "६": "6",
    "७": "7",
    "८": "8",
    "९": "9",
}

_DEVANAGARI_PUNCT: dict[str, str] = {
    "।": ".",
    "॥": ".",
    "॰": ".",
}

# Curated set of unambiguous high-frequency Romanized Hindi / Hinglish words.
# Deliberately excludes words that are also valid common English words (e.g. "do",
# "to", "me", "par", "hum", "bus", "in", "is", "no", "so", "he", "hi") so pure
# English sentences are not falsely labeled as Hinglish.
DEFAULT_HINGLISH_MARKERS: frozenset[str] = frozenset(
    {
        "aaj",
        "aap",
        "aapka",
        "aapko",
        "abhi",
        "accha",
        "achha",
        "agar",
        "apna",
        "apne",
        "aur",
        "baad",
        "baat",
        "baje",
        "baki",
        "bata",
        "bataiye",
        "batao",
        "bhai",
        "bhej",
        "bheja",
        "bhejna",
        "bhejo",
        "bhi",
        "bohot",
        "bol",
        "bola",
        "chahiye",
        "chalo",
        "dekh",
        "dekho",
        "dena",
        "dhanyavad",
        "dikhao",
        "diya",
        "diye",
        "dukaan",
        "dukan",
        "ek",
        "gaya",
        "gaye",
        "gayi",
        "hai",
        "hain",
        "hamara",
        "hazaar",
        "hazar",
        "hisaab",
        "hisab",
        "hoga",
        "hogi",
        "hoon",
        "hua",
        "huye",
        "iska",
        "iske",
        "isme",
        "itna",
        "itne",
        "jab",
        "jaldi",
        "jama",
        "jana",
        "jao",
        "jisme",
        "kaam",
        "kab",
        "kaha",
        "kahan",
        "kaise",
        "kal",
        "kar",
        "kara",
        "karde",
        "kardo",
        "kare",
        "karenge",
        "karna",
        "karne",
        "karo",
        "karta",
        "kharch",
        "kharcha",
        "khata",
        "khate",
        "kis",
        "kisi",
        "kisko",
        "kitna",
        "kitne",
        "kiya",
        "kiye",
        "koi",
        "kuch",
        "kuchh",
        "kya",
        "kyon",
        "kyun",
        "kyunki",
        "lakh",
        "lekin",
        "lena",
        "likh",
        "likha",
        "likhna",
        "likho",
        "liya",
        "liye",
        "log",
        "mein",
        "mera",
        "mere",
        "meri",
        "mila",
        "mile",
        "mujhe",
        "naam",
        "nahi",
        "nahin",
        "namaste",
        "paanch",
        "paisa",
        "paise",
        "panch",
        "pehle",
        "phir",
        "poora",
        "pura",
        "raha",
        "rahe",
        "rahi",
        "rakho",
        "rupay",
        "rupaye",
        "rupiye",
        "sab",
        "sabhi",
        "sahi",
        "samajh",
        "samay",
        "sau",
        "shukriya",
        "sirf",
        "subah",
        "tera",
        "tha",
        "theek",
        "thi",
        "thik",
        "thoda",
        "tum",
        "tumhara",
        "udhaar",
        "udhar",
        "unhe",
        "unka",
        "unke",
        "unko",
        "uska",
        "uske",
        "usko",
        "wala",
        "wale",
        "wali",
        "wapas",
        "woh",
        "yaar",
        "yahan",
        "yeh",
        "zyada",
    }
)


@runtime_checkable
class Romanizer(Protocol):
    """Protocol for pluggable script Romanizers (e.g., rule-based, library, or LLM)."""

    def romanize(self, text: str) -> str:
        """Convert input text into Roman script (Hinglish or pure English)."""
        ...


@runtime_checkable
class TranscriptPostprocessor(Protocol):
    """Protocol for pluggable transcript post-processing pipelines."""

    def process(
        self,
        transcript: ProviderTranscript,
        *,
        provider_name: str,
        min_confidence: float | None = None,
        audio_duration_seconds: float | None = None,
    ) -> ProcessedTranscript:
        """Transform a raw ``ProviderTranscript`` into normalized Roman text and scores."""
        ...


@dataclass(frozen=True, slots=True)
class ProcessedTranscript:
    """Intermediate output returned by a ``TranscriptPostprocessor``."""

    text: str
    raw_text: str
    confidence: float
    confidence_source: ConfidenceSource
    detected_language: Language
    output_style: OutputStyle
    was_romanized: bool
    segments: tuple[TranscriptSegment, ...]
    min_confidence: float
    duration_seconds: float | None


@dataclass(slots=True)
class _DevanagariUnit:
    kind: str  # "vowel" | "consonant" | "other"
    roman: str
    base_char: str = ""
    has_halant: bool = False
    matra: str = ""
    modifier: str = ""
    preceded_by_halant: bool = False


def contains_devanagari(text: str) -> bool:
    """Return ``True`` if ``text`` contains any Devanagari Unicode characters."""
    return bool(_DEVANAGARI_RE.search(text))


def strip_latin_diacritics(text: str) -> str:
    """Fold accented Latin characters (e.g. ``ā``, ``é``) into plain ASCII Roman characters."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def _parse_devanagari_word(word: str) -> list[_DevanagariUnit]:
    """Parse a contiguous Devanagari token into structured phonological units."""
    units: list[_DevanagariUnit] = []
    idx = 0
    length = len(word)

    while idx < length:
        ch = word[idx]

        # Special conjunct: ज्ञ (ज + ् + ञ) -> gy
        if (
            ch == "ज"
            and idx + 2 < length
            and word[idx + 1] == _HALANT
            and word[idx + 2] == "ञ"
        ):
            idx += 3
            unit = _DevanagariUnit(kind="consonant", roman="gy", base_char="ज्ञ")
            idx = _consume_vowel_and_modifiers(word, idx, unit)
            units.append(unit)
            continue

        # Precomposed nukta consonant
        if ch in _PRECOMPOSED_NUKTA:
            base = _PRECOMPOSED_NUKTA[ch]
            roman = _NUKTA_CONSONANTS.get(base, _CONSONANTS.get(base, ""))
            preceded_by_halant = bool(units and units[-1].has_halant)
            unit = _DevanagariUnit(
                kind="consonant",
                roman=roman,
                base_char=base,
                preceded_by_halant=preceded_by_halant,
            )
            idx += 1
            idx = _consume_vowel_and_modifiers(word, idx, unit)
            units.append(unit)
            continue

        # Standard consonant (with optional following nukta)
        if ch in _CONSONANTS:
            idx += 1
            if idx < length and word[idx] == _NUKTA:
                roman = _NUKTA_CONSONANTS.get(ch, _CONSONANTS[ch])
                idx += 1
            else:
                roman = _CONSONANTS[ch]
            preceded_by_halant = bool(units and units[-1].has_halant)
            unit = _DevanagariUnit(
                kind="consonant",
                roman=roman,
                base_char=ch,
                preceded_by_halant=preceded_by_halant,
            )
            idx = _consume_vowel_and_modifiers(word, idx, unit)
            units.append(unit)
            continue

        # Independent vowel
        if ch in _INDEPENDENT_VOWELS:
            unit = _DevanagariUnit(
                kind="vowel", roman=_INDEPENDENT_VOWELS[ch], base_char=ch
            )
            idx += 1
            idx = _consume_modifiers_only(word, idx, unit)
            units.append(unit)
            continue

        if ch in _DEVANAGARI_DIGITS:
            units.append(
                _DevanagariUnit(
                    kind="other", roman=_DEVANAGARI_DIGITS[ch], base_char=ch
                )
            )
            idx += 1
            continue

        if ch in _DEVANAGARI_PUNCT:
            units.append(
                _DevanagariUnit(kind="other", roman=_DEVANAGARI_PUNCT[ch], base_char=ch)
            )
            idx += 1
            continue

        # Standalone modifiers or unrecognized Devanagari marks
        if ch in (_ANUSVARA, _CHANDRABINDU):
            units.append(_DevanagariUnit(kind="other", roman="n", base_char=ch))
        elif ch == _VISARGA:
            units.append(_DevanagariUnit(kind="other", roman="h", base_char=ch))
        idx += 1

    return units


def _consume_vowel_and_modifiers(word: str, idx: int, unit: _DevanagariUnit) -> int:
    """Consume optional halant, vowel matra, and nasal/visarga modifiers after a consonant."""
    length = len(word)
    if idx < length and word[idx] == _HALANT:
        unit.has_halant = True
        idx += 1
        # Consume optional zero-width joiner / non-joiner if present
        while idx < length and word[idx] in ("\u200c", "\u200d"):
            idx += 1
        return idx

    if idx < length and word[idx] in _MATRAS:
        unit.matra = _MATRAS[word[idx]]
        idx += 1

    return _consume_modifiers_only(word, idx, unit)


def _consume_modifiers_only(word: str, idx: int, unit: _DevanagariUnit) -> int:
    """Consume trailing anusvara, chandrabindu, or visarga modifiers."""
    length = len(word)
    modifiers: list[str] = []
    while idx < length and word[idx] in (_ANUSVARA, _CHANDRABINDU, _VISARGA):
        modifiers.append(word[idx])
        idx += 1
    unit.modifier = "".join(modifiers)
    return idx


def _render_modifier(modifier: str, next_unit: _DevanagariUnit | None) -> str:
    """Render anusvara/chandrabindu/visarga contextually (e.g. ``m`` before labials)."""
    out: list[str] = []
    for ch in modifier:
        if ch == _ANUSVARA:
            if (
                next_unit is not None
                and next_unit.kind == "consonant"
                and next_unit.base_char in _LABIAL_CONSONANTS
            ):
                out.append("m")
            else:
                out.append("n")
        elif ch == _CHANDRABINDU:
            out.append("n")
        elif ch == _VISARGA:
            out.append("h")
    return "".join(out)


def _romanize_devanagari_word(word: str) -> str:
    """Transliterate a single Devanagari word into readable Roman Hinglish."""
    units = _parse_devanagari_word(word)
    if not units:
        return ""

    # Count phonological (vowel/consonant) units for schwa deletion decisions
    out: list[str] = []
    prev_emitted_vowel = False
    last_idx = len(units) - 1

    for idx, unit in enumerate(units):
        next_unit = units[idx + 1] if idx < last_idx else None

        if unit.kind == "other":
            out.append(unit.roman)
            prev_emitted_vowel = False
            continue

        if unit.kind == "vowel":
            # Hindi glide insertion: independent ए following i (ि/इ) is pronounced
            # and written as "ye" in Hinglish (e.g. दिए -> diye, चाहिए -> chahiye).
            if (
                unit.base_char == "ए"
                and idx > 0
                and (
                    units[idx - 1].matra == "i"
                    or units[idx - 1].base_char in ("इ", "ई")
                )
            ):
                out.append("ye")
            else:
                out.append(unit.roman)
            out.append(_render_modifier(unit.modifier, next_unit))
            prev_emitted_vowel = True
            continue

        # Consonant unit
        out.append(unit.roman)

        if unit.has_halant:
            prev_emitted_vowel = False
            continue

        if unit.matra:
            out.append(unit.matra)
            out.append(_render_modifier(unit.modifier, next_unit))
            prev_emitted_vowel = True
            continue

        # Bare consonant (inherent schwa candidate)
        delete_schwa = False
        if not unit.modifier:
            if idx == last_idx:
                # Word-final bare consonant drops schwa unless single-letter word
                # or a liquid/glide conjunct like पुत्र -> putra, मुख्य -> mukhya.
                if len(units) > 1 and not (
                    unit.preceded_by_halant
                    and unit.base_char in _FINAL_SCHWA_PRESERVING_SECOND
                ):
                    delete_schwa = True
            elif (
                prev_emitted_vowel
                and not unit.preceded_by_halant
                and not (idx > 0 and units[idx - 1].modifier)
                and (
                    # Medial schwa deletion before a consonant carrying an explicit matra
                    # (except before य, e.g. रुपये -> rupaye)
                    (
                        next_unit is not None
                        and next_unit.kind == "consonant"
                        and bool(next_unit.matra)
                        and next_unit.base_char != "य"
                    )
                    or (
                        idx == last_idx - 2
                        and next_unit is not None
                        and next_unit.kind == "consonant"
                        and not next_unit.has_halant
                        and not next_unit.matra
                        and not next_unit.modifier
                        and units[idx + 2].kind == "consonant"
                        and not units[idx + 2].has_halant
                        and not units[idx + 2].matra
                        and not units[idx + 2].modifier
                    )
                )
            ):
                delete_schwa = True

        if not delete_schwa:
            out.append("a")
            prev_emitted_vowel = True
        else:
            prev_emitted_vowel = False

        if unit.modifier:
            out.append(_render_modifier(unit.modifier, next_unit))

    return "".join(out)


class DevanagariRomanizer:
    """Rule-based Devanagari-to-Roman Hinglish transliterator.

    Preserves existing Latin/English words, Arabic digits, and punctuation while
    converting Devanagari words, digits (``०-९``), and punctuation (``।``) into
    natural Roman Hinglish using Hindi schwa-deletion rules.
    """

    def __init__(self, *, strip_diacritics: bool = True) -> None:
        self._strip_diacritics = strip_diacritics

    def romanize(self, text: str) -> str:
        """Convert any Devanagari spans in ``text`` to readable Roman Hinglish."""
        if not text:
            return ""

        converted = _DEVANAGARI_WORD_RE.sub(
            lambda match: _romanize_devanagari_word(match.group(0)),
            text,
        )
        if self._strip_diacritics:
            converted = strip_latin_diacritics(converted)
        return converted


def normalize_roman_text(
    text: str,
    *,
    normalize_whitespace: bool = True,
    normalize_punctuation: bool = True,
) -> str:
    """Clean spacing and punctuation in a Roman-script transcript."""
    cleaned = text
    if normalize_punctuation:
        cleaned = cleaned.replace("।", ".").replace("॥", ".")
        cleaned = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", cleaned)
    if normalize_whitespace:
        cleaned = _MULTISPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def resolve_confidence(
    transcript: ProviderTranscript,
    *,
    final_text: str,
    default_confidence: float = 0.0,
) -> tuple[float, ConfidenceSource]:
    """Derive a calibrated confidence score in ``[0.0, 1.0]`` from a ``ProviderTranscript``.

    Resolution priority:
    1. Empty transcript -> ``(0.0, ConfidenceSource.EMPTY)``.
    2. Direct ``transcript.confidence`` -> ``ConfidenceSource.PROVIDER``.
    3. Duration-weighted (or uniform) mean of segment confidences -> ``ConfidenceSource.SEGMENTS``.
    4. Arithmetic mean of word confidences across segments -> ``ConfidenceSource.WORDS``.
    5. ``exp(transcript.avg_logprob)`` (or mean over segments) -> ``ConfidenceSource.LOGPROB``.
    6. ``default_confidence`` -> ``ConfidenceSource.DEFAULT``.
    """
    if not final_text.strip():
        return 0.0, ConfidenceSource.EMPTY

    if transcript.confidence is not None:
        return transcript.confidence, ConfidenceSource.PROVIDER

    # Segment-level confidences
    scored_segments = [seg for seg in transcript.segments if seg.confidence is not None]
    if scored_segments:
        durations = [seg.duration_seconds for seg in scored_segments]
        if all(d is not None and d > 0 for d in durations):
            total_dur = sum(d for d in durations if d is not None)
            weighted = (
                sum(
                    (seg.confidence or 0.0) * (seg.duration_seconds or 0.0)
                    for seg in scored_segments
                )
                / total_dur
            )
            return _clamp_unit(weighted), ConfidenceSource.SEGMENTS
        avg_seg = sum(seg.confidence or 0.0 for seg in scored_segments) / len(
            scored_segments
        )
        return _clamp_unit(avg_seg), ConfidenceSource.SEGMENTS

    # Word-level confidences
    word_scores = [
        word.confidence
        for seg in transcript.segments
        for word in seg.words
        if word.confidence is not None
    ]
    if word_scores:
        return _clamp_unit(sum(word_scores) / len(word_scores)), ConfidenceSource.WORDS

    # Log-probability fallback (common in Whisper-family engines)
    if transcript.avg_logprob is not None and math.isfinite(transcript.avg_logprob):
        return _clamp_unit(math.exp(transcript.avg_logprob)), ConfidenceSource.LOGPROB

    seg_logprobs = [
        seg.avg_logprob
        for seg in transcript.segments
        if seg.avg_logprob is not None and math.isfinite(seg.avg_logprob)
    ]
    if seg_logprobs:
        probs = [_clamp_unit(math.exp(lp)) for lp in seg_logprobs]
        return _clamp_unit(sum(probs) / len(probs)), ConfidenceSource.LOGPROB

    return _clamp_unit(default_confidence), ConfidenceSource.DEFAULT


def classify_language_and_style(
    *,
    raw_text: str,
    roman_text: str,
    provider_language: Language | str | None,
    hinglish_markers: frozenset[str] = DEFAULT_HINGLISH_MARKERS,
) -> tuple[Language, OutputStyle]:
    """Classify the spoken ``Language`` and ``OutputStyle`` (pure English vs Hinglish).

    Args:
        raw_text: Unmodified provider transcript before Romanization.
        roman_text: Cleaned Roman-script transcript.
        provider_language: Language reported by the STT provider, if any.
        hinglish_markers: Lowercase Roman Hindi cue words.

    Returns:
        Tuple of ``(detected_language, output_style)``.
    """
    if not roman_text.strip():
        return Language.UNKNOWN, OutputStyle.PURE_ENGLISH

    has_devanagari = contains_devanagari(raw_text)
    has_latin_raw = bool(_LATIN_WORD_RE.search(raw_text))
    normalized_lang = Language.from_code(provider_language)

    # Case 1: Provider emitted Devanagari (either pure Hindi or code-switched Devanagari+Latin)
    if has_devanagari:
        if has_latin_raw or normalized_lang is Language.HINGLISH:
            return Language.HINGLISH, OutputStyle.HINGLISH
        return Language.HINDI, OutputStyle.HINGLISH

    # Case 2: Text is already Roman script; inspect Hinglish markers
    roman_words = [w.lower() for w in _LATIN_WORD_RE.findall(roman_text)]
    has_hinglish_markers = any(word in hinglish_markers for word in roman_words)

    if normalized_lang is Language.HINGLISH or has_hinglish_markers:
        return Language.HINGLISH, OutputStyle.HINGLISH

    if normalized_lang is Language.HINDI:
        # Provider explicitly detected Hindi (already Romanized by provider)
        return Language.HINDI, OutputStyle.HINGLISH

    if normalized_lang is Language.ENGLISH:
        return Language.ENGLISH, OutputStyle.PURE_ENGLISH

    # Default for Latin-only text with no Hindi markers
    return Language.ENGLISH, OutputStyle.PURE_ENGLISH


class DefaultTranscriptPostprocessor:
    """Default post-processor enforcing Roman Hinglish or pure English output with confidence."""

    def __init__(
        self,
        config: PostprocessingConfig | None = None,
        *,
        romanizer: Romanizer | None = None,
    ) -> None:
        self._config = config or PostprocessingConfig()
        self._romanizer: Romanizer = romanizer or DevanagariRomanizer(
            strip_diacritics=self._config.strip_non_roman_diacritics
        )
        self._hinglish_markers = DEFAULT_HINGLISH_MARKERS | frozenset(
            self._config.extra_hinglish_markers
        )

    @property
    def config(self) -> PostprocessingConfig:
        """Return the active ``PostprocessingConfig``."""
        return self._config

    def _convert_text(self, text: str) -> tuple[str, bool]:
        had_devanagari = contains_devanagari(text)
        output = text
        if self._config.romanize_devanagari and (
            had_devanagari or self._config.strip_non_roman_diacritics
        ):
            output = self._romanizer.romanize(output)
        output = normalize_roman_text(
            output,
            normalize_whitespace=self._config.normalize_whitespace,
            normalize_punctuation=self._config.normalize_punctuation,
        )
        return output, had_devanagari and self._config.romanize_devanagari

    def _romanize_segments(
        self,
        segments: tuple[TranscriptSegment, ...],
    ) -> tuple[TranscriptSegment, ...]:
        if not segments:
            return ()

        converted: list[TranscriptSegment] = []
        for seg in segments:
            seg_text, _ = self._convert_text(seg.text)
            words = tuple(
                WordTiming(
                    word=self._convert_text(w.word)[0],
                    start_seconds=w.start_seconds,
                    end_seconds=w.end_seconds,
                    confidence=w.confidence,
                )
                for w in seg.words
            )
            converted.append(
                TranscriptSegment(
                    text=seg_text,
                    start_seconds=seg.start_seconds,
                    end_seconds=seg.end_seconds,
                    confidence=seg.confidence,
                    avg_logprob=seg.avg_logprob,
                    words=words,
                )
            )
        return tuple(converted)

    def process(
        self,
        transcript: ProviderTranscript,
        *,
        provider_name: str,
        min_confidence: float | None = None,
        audio_duration_seconds: float | None = None,
    ) -> ProcessedTranscript:
        """Romanize, normalize, classify, and score a ``ProviderTranscript``."""
        raw_text = transcript.text
        final_text, was_romanized = self._convert_text(raw_text)

        confidence, confidence_source = resolve_confidence(
            transcript,
            final_text=final_text,
            default_confidence=self._config.default_confidence,
        )

        detected_language, output_style = classify_language_and_style(
            raw_text=raw_text,
            roman_text=final_text,
            provider_language=transcript.language,
            hinglish_markers=self._hinglish_markers,
        )

        romanized_segments = self._romanize_segments(transcript.segments)
        effective_min_conf = (
            min_confidence
            if min_confidence is not None
            else self._config.min_confidence
        )
        duration = (
            transcript.duration_seconds
            if transcript.duration_seconds is not None
            else audio_duration_seconds
        )

        return ProcessedTranscript(
            text=final_text,
            raw_text=raw_text,
            confidence=confidence,
            confidence_source=confidence_source,
            detected_language=detected_language,
            output_style=output_style,
            was_romanized=was_romanized,
            segments=romanized_segments,
            min_confidence=effective_min_conf,
            duration_seconds=duration,
        )


def _clamp_unit(value: float) -> float:
    return max(0.0, min(1.0, float(value)))
