from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

from .models import Intent, _ASCII_CONTROL_RE, strip_invisible

_CACHE_MAX_LEN = 256
_CACHE_SIZE = 128

_COMBINING = unicodedata.combining
_LANG_TOKEN_RE = re.compile(r"[a-zñ]+")
_WORD_RE = re.compile(r"\w+")
_ASCII_DIGIT_RE = re.compile(r"[0-9]")
_GLUED_ALPHA_RE = re.compile(r"[a-z][0-9_]|[0-9_][a-z]")

_SPAM_PATTERNS = (
    "crypto airdrop",
    "casino bonus",
    "forex signal",
    "buy followers",
    "click here to claim",
    "gana dinero rapido",
)

_HUMAN_PATTERNS = (
    "hablar con una persona",
    "agente humano",
    "atencion humana",
    "pasar con alguien",
    "human agent",
    "speak to a person",
    "real person",
    "talk to a human",
)

_COMPLAINT_OPTOUT_PATTERNS = (
    "stop messaging",
    "do not contact",
    "dont contact",
    "don't contact",
    "unsubscribe",
    "opt out",
    "opt-out",
    "remove my data",
    "remove my number",
    "remove my email",
    "remove my info",
    "remove me",
    "delete my data",
    "erase my data",
    "gdpr removal",
    "gdpr deletion",
    "no me escribas",
    "deja de escribir",
    "darme de baja",
    "darse de baja",
    "baja rgpd",
    "baja gdpr",
    "quita mi anuncio",
    "borra mis datos",
    "borrar mis datos",
    "eliminar mis datos",
    "suprimir mis datos",
    "derecho al olvido",
    "voy a denunciar",
    "denunciar spam",
    "denunciar ante",
)

_SERVICE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "web_scraping": (
        "scraping",
        "scraper",
        "extraer datos",
        "monitorizar precios",
        "monitoreo de precios",
        "seguimiento de precios",
        "comparar precios",
        "comparador de precios",
        "rastrear precios",
        "extraer precios",
        "precios de competencia",
        "precios de la competencia",
        "precios de proveedores",
        "catalogo",
        "price monitor",
    ),
    "messaging_bot": ("bot", "whatsapp", "telegram", "chatbot", "atencion automatica"),
    "b2b_automation": ("automatizacion", "automatizar", "automation", "workflow", "api", "dashboard"),
    "ecommerce_ai": ("tienda", "ecommerce", "shopify", "woocommerce", "video", "ffmpeg"),
}

_PANEL_GUARDED_RE = re.compile(
    r"(?<!\bsolar )\bpanel"
    r"(?!\s+(?:solar|fotovoltaico|termico|sandwich|acustico|electrico|de\s+(?:madera|yeso))\b)"
)

_URGENT_WORDS = ("urgente", "hoy mismo", "cuanto antes", "urgent", "asap", "immediately")
_GREETING_WORDS = ("hola", "buenas", "hello", "hi", "hey")
_ES_HINTS = ("hola", "buenas", "necesito", "quiero", "presupuesto", "precio", "empresa", "para", "con")
_EN_HINTS = ("hello", "hi", "need", "looking", "budget", "price", "company", "build", "quote")

_ES_HINTS_SET = frozenset(_ES_HINTS)
_EN_HINTS_SET = frozenset(_EN_HINTS)

# Pack independent 16-bit language hit counters into one integer per token:
# bits 0..15 = es, bits 16..31 = en
_HINT_PACKED: dict[str, int] = {
    _tok: (1 if _tok in _ES_HINTS_SET else 0) | ((1 if _tok in _EN_HINTS_SET else 0) << 16)
    for _tok in (_ES_HINTS_SET | _EN_HINTS_SET)
}


def _build_token_phrase_matcher(
    phrases: tuple[str, ...],
) -> tuple[frozenset[str], dict[str, tuple[re.Pattern[str], ...]]]:
    singles: set[str] = set()
    trigs: dict[str, list[re.Pattern[str]]] = {}
    for p in phrases:
        parts = _WORD_RE.findall(p)
        if len(parts) == 1 and parts[0] == p:
            singles.add(p)
        else:
            anchor = parts[-1] if parts[-1] else parts[0]
            trigs.setdefault(anchor, []).append(re.compile(rf"\b{re.escape(p)}\b"))
    return frozenset(singles), {k: tuple(v) for k, v in trigs.items()}


def _match_token_phrase(
    norm: str,
    word_tokens: set[str],
    singles: frozenset[str],
    trigs: dict[str, tuple[re.Pattern[str], ...]],
) -> bool:
    if singles and not word_tokens.isdisjoint(singles):
        return True
    if trigs:
        for tok in word_tokens:
            pats = trigs.get(tok)
            if pats is not None:
                for pat in pats:
                    if pat.search(norm) is not None:
                        return True
    return False


_URGENT_SINGLES, _URGENT_TRIGS = _build_token_phrase_matcher(_URGENT_WORDS)
_HUMAN_SINGLES, _HUMAN_TRIGS = _build_token_phrase_matcher(_HUMAN_PATTERNS)
_OPTOUT_SINGLES, _OPTOUT_TRIGS = _build_token_phrase_matcher(_COMPLAINT_OPTOUT_PATTERNS)
_GREETING_SINGLES, _GREETING_TRIGS = _build_token_phrase_matcher(_GREETING_WORDS)

_SERVICE_SINGLES: dict[str, tuple[int, str]] = {}
_SERVICE_TRIGS_BUILD: dict[str, list[tuple[int, str, re.Pattern[str]]]] = {}
_B2B_PRIO = 0
for _prio, (_cat, _kws) in enumerate(_SERVICE_KEYWORDS.items()):
    if _cat == "b2b_automation":
        _B2B_PRIO = _prio
    for _kw in _kws:
        _parts = _WORD_RE.findall(_kw)
        if len(_parts) == 1 and _parts[0] == _kw:
            _SERVICE_SINGLES.setdefault(_kw, (_prio, _cat))
        else:
            _SERVICE_TRIGS_BUILD.setdefault(_parts[-1], []).append(
                (_prio, _cat, re.compile(rf"\b{re.escape(_kw)}\b"))
            )
_SERVICE_TRIGS: dict[str, tuple[tuple[int, str, re.Pattern[str]], ...]] = {
    k: tuple(v) for k, v in _SERVICE_TRIGS_BUILD.items()
}


def _detect_service(norm: str, word_tokens: set[str]) -> str | None:
    best_prio = 999
    best_cat: str | None = None
    s_get = _SERVICE_SINGLES.get
    t_get = _SERVICE_TRIGS.get
    for tok in word_tokens:
        hit = s_get(tok)
        if hit is not None and hit[0] < best_prio:
            best_prio, best_cat = hit
            if best_prio == 0:
                return best_cat
        trigs = t_get(tok)
        if trigs is not None:
            for prio, cat, pat in trigs:
                if prio < best_prio and pat.search(norm) is not None:
                    best_prio, best_cat = prio, cat
                    if best_prio == 0:
                        return best_cat
    if _B2B_PRIO < best_prio and "panel" in word_tokens and _PANEL_GUARDED_RE.search(norm) is not None:
        return "b2b_automation"
    return best_cat


# Matches amounts like "1.200€", "1.200,50€", "€850", "$1,500", "$3k", "10k EUR", "$0.2M"
_AMT = r"(\d{1,3}(?:[.,]\d{3})+|\d{1,6})([.,]\d{1,2})?([kKmM])?(?!\d|[.,]\d)"
_BUDGET_RE = re.compile(
    rf"(?:[€$]\s*{_AMT}(?![A-Za-zÀ-ÿ])|(?<![\d.,]){_AMT}\s*(?:€|\$|(?:eur|euros?|usd)\b))",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class NLUResult:
    intent: Intent
    lang: Literal["es", "en"]
    service_need: str | None
    budget_eur: float | None
    urgent: bool


def _normalize_stripped(cleaned: str) -> str:
    if cleaned.isascii():
        return " ".join(cleaned.lower().split())
    if "\u2019" in cleaned:
        cleaned = cleaned.replace("\u2019", "'")
    if "\u2018" in cleaned:
        cleaned = cleaned.replace("\u2018", "'")
    nfkd = unicodedata.normalize("NFKD", cleaned)
    if nfkd.isascii():
        return " ".join(nfkd.lower().split())
    combining = _COMBINING
    ascii_folded = "".join(ch for ch in nfkd if ch < "\u0300" or not combining(ch))
    return " ".join(ascii_folded.lower().split())


def _normalize_uncached(text: str) -> str:
    if text.isascii() and _ASCII_CONTROL_RE.search(text) is None:
        return " ".join(text.lower().split())
    return _normalize_stripped(strip_invisible(text))


@lru_cache(maxsize=_CACHE_SIZE)
def _normalize_cached(text: str) -> str:
    return _normalize_uncached(text)


def _normalize(text: str) -> str:
    if len(text) <= _CACHE_MAX_LEN:
        return _normalize_cached(text)
    return _normalize_uncached(text)


def _detect_language_core(
    clean: str,
    low: str,
    is_clean_ascii: bool,
    lang_tokens: set[str],
    fallback: Literal["es", "en"],
) -> Literal["es", "en"]:
    hint_get = _HINT_PACKED.get
    packed = 0
    for tok in lang_tokens:
        packed += hint_get(tok, 0)

    es_score = packed & 0xFFFF
    en_score = (packed >> 16) & 0xFFFF
    if not is_clean_ascii and ("¿" in clean or "ñ" in low):
        es_score += 2
    if en_score > es_score:
        return "en"
    if es_score > en_score:
        return "es"
    return fallback


def _detect_language_uncached(text: str, fallback: Literal["es", "en"]) -> Literal["es", "en"]:
    if text.isascii() and _ASCII_CONTROL_RE.search(text) is None:
        low = text.lower()
        return _detect_language_core(text, low, True, set(_LANG_TOKEN_RE.findall(low)), fallback)
    clean = unicodedata.normalize("NFC", strip_invisible(text))
    low = clean.lower()
    return _detect_language_core(clean, low, clean.isascii(), set(_LANG_TOKEN_RE.findall(low)), fallback)


@lru_cache(maxsize=_CACHE_SIZE)
def _detect_language_cached(text: str, fallback: Literal["es", "en"]) -> Literal["es", "en"]:
    return _detect_language_uncached(text, fallback)


def detect_language(text: str, fallback: Literal["es", "en"] = "es") -> Literal["es", "en"]:
    """Score Spanish vs. English lexical hints (plus inverted '?'/'ñ') and fall back on ties."""
    if len(text) <= _CACHE_MAX_LEN:
        return _detect_language_cached(text, fallback)
    return _detect_language_uncached(text, fallback)


def _extract_budget_from_stripped(clean: str, low: str | None) -> float | None:
    clean_low = low if low is not None else clean.lower()
    if not ("€" in clean or "$" in clean or "eur" in clean_low or "usd" in clean_low):
        return None
    for match in _BUDGET_RE.finditer(clean):
        int_part = match.group(1) or match.group(4) or ""
        dec_part = match.group(2) or match.group(5) or ""
        suffix = (match.group(3) or match.group(6) or "").lower()
        raw = int_part.replace(".", "").replace(",", "")
        if dec_part:
            raw = f"{raw}.{dec_part[1:]}"
        value = float(raw)
        if suffix == "k":
            value *= 1_000.0
        elif suffix == "m":
            value *= 1_000_000.0
        if 50.0 <= value <= 250_000.0:
            return value
    return None


def _extract_budget_uncached(text: str) -> float | None:
    if text.isascii() and _ASCII_CONTROL_RE.search(text) is None:
        if _ASCII_DIGIT_RE.search(text) is None:
            return None
        return _extract_budget_from_stripped(text, None)
    clean = unicodedata.normalize("NFKC", strip_invisible(text))
    return _extract_budget_from_stripped(clean, None)


@lru_cache(maxsize=_CACHE_SIZE)
def _extract_budget_cached(text: str) -> float | None:
    return _extract_budget_uncached(text)


def extract_budget_eur(text: str) -> float | None:
    """Parse European/US currency expressions (e.g. '1.200€', '$1,500', '$3k') within 50–250,000 EUR."""
    if len(text) <= _CACHE_MAX_LEN:
        return _extract_budget_cached(text)
    return _extract_budget_uncached(text)


def _classify_message_uncached(text: str, fallback_lang: Literal["es", "en"]) -> NLUResult:
    if text.isascii() and _ASCII_CONTROL_RE.search(text) is None:
        clean = text
        low = text.lower()
        norm = " ".join(low.split())
        nfkc_clean = text
        nfkc_low: str | None = low
        is_clean_ascii = True
        has_digits = _ASCII_DIGIT_RE.search(text) is not None
    else:
        stripped = strip_invisible(text)
        clean = unicodedata.normalize("NFC", stripped)
        low = clean.lower()
        norm = _normalize_stripped(clean)
        nfkc_clean = unicodedata.normalize("NFKC", stripped)
        nfkc_low = None
        is_clean_ascii = clean.isascii()
        has_digits = (not nfkc_clean.isascii()) or (_ASCII_DIGIT_RE.search(nfkc_clean) is not None)

    word_tokens = set(_WORD_RE.findall(norm)) if norm else set()
    if is_clean_ascii and _GLUED_ALPHA_RE.search(low) is None:
        lang_tokens = word_tokens if norm == low else set(_LANG_TOKEN_RE.findall(low))
    else:
        lang_tokens = set(_LANG_TOKEN_RE.findall(low)) if low else set()

    lang = _detect_language_core(clean, low, is_clean_ascii, lang_tokens, fallback_lang)

    if _match_token_phrase(norm, word_tokens, _OPTOUT_SINGLES, _OPTOUT_TRIGS):
        return NLUResult(Intent.COMPLAINT_OPTOUT, lang, None, None, True)

    if ("http" in norm and norm.count("http://") + norm.count("https://") >= 3) or any(
        p in norm for p in _SPAM_PATTERNS
    ):
        return NLUResult(Intent.SPAM, lang, None, None, False)

    urgent = _match_token_phrase(norm, word_tokens, _URGENT_SINGLES, _URGENT_TRIGS)
    budget = _extract_budget_from_stripped(nfkc_clean, nfkc_low) if has_digits else None
    detected_service = _detect_service(norm, word_tokens)

    if _match_token_phrase(norm, word_tokens, _HUMAN_SINGLES, _HUMAN_TRIGS):
        return NLUResult(Intent.HUMAN_ESCALATION, lang, detected_service, budget, urgent)

    if detected_service is not None:
        return NLUResult(Intent.SERVICE_INQUIRY, lang, detected_service, budget, urgent)

    if budget is not None:
        return NLUResult(Intent.BUDGET_PROVIDED, lang, None, budget, urgent)

    if _match_token_phrase(norm, word_tokens, _GREETING_SINGLES, _GREETING_TRIGS):
        return NLUResult(Intent.GREETING, lang, None, None, urgent)

    return NLUResult(Intent.UNKNOWN, lang, None, None, urgent)


@lru_cache(maxsize=_CACHE_SIZE)
def _classify_message_cached(text: str, fallback_lang: Literal["es", "en"]) -> NLUResult:
    return _classify_message_uncached(text, fallback_lang)


def classify_message(text: str, fallback_lang: Literal["es", "en"] = "es") -> NLUResult:
    """Zero-token bilingual NLU pipeline for intent, service, budget, urgency, and spam detection.

    Priority order: complaint_optout -> spam (>=3 links or scam phrases) -> human escalation ->
    service inquiry -> budget provided -> greeting -> unknown.
    """
    if len(text) <= _CACHE_MAX_LEN:
        return _classify_message_cached(text, fallback_lang)
    return _classify_message_uncached(text, fallback_lang)
