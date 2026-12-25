"""Fast ISO-639-1 language identification for models that omit language metadata."""

from __future__ import annotations

import threading
from functools import lru_cache

from lingua import IsoCode639_1, LanguageDetector, LanguageDetectorBuilder

# Ukrainian-only vs Russian-only Cyrillic letters for instant short-utterance disambiguation.
_UK_UNIQUE_CHARS = frozenset("іїєґІЇЄҐ")
_RU_UNIQUE_CHARS = frozenset("ыэъёЫЭЪЁ")

_SUPPORTED_ISO_CODES = (
    IsoCode639_1.BG,
    IsoCode639_1.CS,
    IsoCode639_1.DA,
    IsoCode639_1.DE,
    IsoCode639_1.EL,
    IsoCode639_1.EN,
    IsoCode639_1.ES,
    IsoCode639_1.ET,
    IsoCode639_1.FI,
    IsoCode639_1.FR,
    IsoCode639_1.HR,
    IsoCode639_1.HU,
    IsoCode639_1.IT,
    IsoCode639_1.LT,
    IsoCode639_1.LV,
    IsoCode639_1.NL,
    IsoCode639_1.PL,
    IsoCode639_1.PT,
    IsoCode639_1.RO,
    IsoCode639_1.RU,
    IsoCode639_1.SK,
    IsoCode639_1.SL,
    IsoCode639_1.SV,
    IsoCode639_1.TR,
    IsoCode639_1.UK,
)

_detector_lock = threading.Lock()


@lru_cache(maxsize=1)
def _get_detector() -> LanguageDetector:
    return LanguageDetectorBuilder.from_iso_codes_639_1(*_SUPPORTED_ISO_CODES).build()


def detect_language_code(text: str) -> str:
    """Return lowercase ISO-639-1 code (e.g. 'uk', 'ru', 'en') for recognized speech text."""
    cleaned = text.strip()
    if not cleaned or not any(ch.isalpha() for ch in cleaned):
        return ""

    has_uk_char = any(ch in _UK_UNIQUE_CHARS for ch in cleaned)
    has_ru_char = any(ch in _RU_UNIQUE_CHARS for ch in cleaned)
    if has_uk_char and not has_ru_char and len(cleaned) < 80:
        return "uk"
    if has_ru_char and not has_uk_char and len(cleaned) < 80:
        return "ru"

    with _detector_lock:
        detector = _get_detector()
    lang = detector.detect_language_of(cleaned)
    if lang is None or lang.iso_code_639_1 is None:
        if has_uk_char:
            return "uk"
        if has_ru_char:
            return "ru"
        return ""
    return lang.iso_code_639_1.name.lower()
