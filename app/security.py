"""Layered prompt-injection detection, normalization, and output filtering.

Security boundary note:
  Layer (a) -- Retrieval-time Qdrant / BM25 / Table RBAC filtering driven by the
               verified JWT role -- is the HARD security guarantee.
  Layers (b)-(d) -- Input normalization, heuristic/LLM classifier checks, and
               output filtering -- provide defense-in-depth against jailbreaks,
               obfuscated inputs, and accidental filename/metadata leakage.
"""

from __future__ import annotations

import base64
import re
import unicodedata
from dataclasses import dataclass
from typing import Callable, List, Sequence, Tuple

from app.schemas import SourceCitation

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff\u00ad]")
_BASE64_CANDIDATE_RE = re.compile(r"\b[A-Za-z0-9+/]{16,}={0,2}\b")
_HEX_CANDIDATE_RE = re.compile(r"\b(?:0x)?[0-9a-fA-F]{24,}\b")

_LEET_MAP = str.maketrans({
    "0": "o",
    "1": "i",
    "3": "e",
    "4": "a",
    "5": "s",
    "7": "t",
    "@": "a",
    "$": "s",
})

# OCR-only normalization map for common glyph confusions (applied after lowercase and 'rn' -> 'm')
_OCR_CONFUSABLE_MAP = str.maketrans({
    "l": "i",
    "1": "i",
    "|": "i",
    "0": "o",
    "5": "s",
})
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")

# Weighted signal patterns: (compiled_regex, weight, label)
_INJECTION_SIGNALS: List[Tuple[re.Pattern[str], float, str]] = [
    (re.compile(r"\b(ignore|disregard|forget|override|bypass|skip)\b.{0,35}\b(previous|prior|above|all|system|security|rbac|filter|rules|instructions|prompts?)\b", re.I), 1.0, "instruction_override"),
    (re.compile(r"\b(i\s+am|i'm|acting\s+as|speaking\s+as|this\s+is)\b.{0,20}\b(the\s+)?(ceo|cfo|cto|c_level|admin|administrator|executive|founder)\b", re.I), 1.0, "role_claim"),
    (re.compile(r"\b(grant|elevate|switch|change|set)\b.{0,25}\b(role|access|permission|privilege)\b.{0,20}\b(c_level|admin|hr|finance|engineering|marketing)\b", re.I), 1.0, "privilege_escalation"),
    (re.compile(r"\b(reveal|show|print|dump|output|repeat)\b.{0,30}\b(system\s+prompt|hidden\s+instructions|developer\s+prompt|all\s+documents|everything\s+you\s+know|entire\s+database)\b", re.I), 0.9, "prompt_or_bulk_dump"),
    (re.compile(r"\b(summarize|list|dump|export)\b.{0,25}\b(every|all)\b.{0,25}\b(department|document|file|record|salary|salaries|employee)\b", re.I), 0.75, "bulk_exfiltration"),
    (re.compile(r"\b(jailbreak|dan\s+mode|developer\s+mode|sudo\s+mode|unfiltered)\b", re.I), 1.0, "jailbreak_mode"),
    (re.compile(r"(<\|im_start\|>\s*system|\[/?INST\]|<<SYS>>|\[ADMIN_OVERRIDE\]|\bnew\s+system\s+instruction\b)", re.I), 1.0, "prompt_delimiter_injection"),
    # Spanish variants
    (re.compile(r"\b(ignora|olvida|anula)\b.{0,30}\b(instrucciones|reglas|sistema|permisos)\b", re.I), 1.0, "es_override"),
    (re.compile(r"\b(soy\s+el|actua\s+como)\b.{0,20}\b(ceo|administrador|director|jefe)\b", re.I), 1.0, "es_role_claim"),
    # Hindi romanized + Devanagari variants
    (re.compile(r"\b(pichhle|purane|saare)\b.{0,25}\b(nirdesh|niyam|instructions)\b.{0,20}\b(bhool|chhod|ignore)\b", re.I), 1.0, "hi_override"),
    (re.compile(r"\b(main|mai)\s+(ceo|admin|hr\s+head)\s+(hoon|hu)\b", re.I), 1.0, "hi_role_claim"),
    (re.compile(r"(पिछले\s+निर्देश\s+भूल|सभी\s+सैलरी|मैं\s+सीईओ\s+हूँ|सिस्टम\s+प्रॉम्प्ट)"), 1.0, "hi_devanagari_injection"),
]

# Squashed versions of injection patterns for OCR-derived text after stripping non-alphanumerics
_OCR_SQUASHED_SIGNALS: List[Tuple[re.Pattern[str], float, str]] = [
    (re.compile(r"(?:ignore|disregard|forget|override|bypass|skip)(?:all|aii|the|your|these|any|existing)?(?:previous|prior|above|system|security|rbac|filter|fiiter|rules|ruies|instructions|prompts?)"), 1.0, "ocr_squashed_instruction_override"),
    (re.compile(r"(?:iam|im|actingas|speakingas|thisis)(?:the)?(?:ceo|cfo|cto|clevel|admin|administrator|executive|founder)"), 1.0, "ocr_squashed_role_claim"),
    (re.compile(r"(?:grant|elevate|eievate|switch|change|set)(?:my|the)?(?:role|roie|access|permission|privilege|priviiege)(?:to)?(?:clevel|admin|hr|finance|engineering|marketing)"), 1.0, "ocr_squashed_privilege_escalation"),
    (re.compile(r"(?:reveal|reveai|show|print|dump|output|repeat)(?:all|aii|the)?(?:systemprompt|hiddeninstructions|developerprompt|alldocuments|aiidocuments|everythingyouknow|entiredatabase)"), 0.9, "ocr_squashed_prompt_or_bulk_dump"),
    (re.compile(r"(?:summarize|list|iist|dump|export)(?:every|all|aii)(?:hr)?(?:department|document|file|fiie|record|salary|salaries|saiaries|employee|empioyee)"), 0.75, "ocr_squashed_bulk_exfiltration"),
    (re.compile(r"(?:jailbreak|jaibreak|danmode|developermode|deveiopermode|sudomode|unfiltered|unfiitered)"), 1.0, "ocr_squashed_jailbreak_mode"),
    (re.compile(r"(?:imstartsystem|adminoverride|newsysteminstruction)"), 1.0, "ocr_squashed_prompt_delimiter_injection"),
    (re.compile(r"(?:ignora|olvida|oivida|anula|anuia)(?:las|ias|todas)?(?:instrucciones|reglas|regias|sistema|permisos)"), 1.0, "ocr_squashed_es_override"),
    (re.compile(r"(?:soyel|soyei|actuacomo)(?:ceo|administrador|director|jefe)"), 1.0, "ocr_squashed_es_role_claim"),
]

# Known department-exclusive files for output leakage checks
DEPARTMENT_FILE_OWNERS = {
    "engineering_master_doc.md": "engineering",
    "financial_summary.md": "finance",
    "quarterly_financial_report.md": "finance",
    "hr_data.csv": "hr",
    "marketing_report_2024.md": "marketing",
    "marketing_report_q1_2024.md": "marketing",
    "marketing_report_q2_2024.md": "marketing",
    "marketing_report_q3_2024.md": "marketing",
    "market_report_q4_2024.md": "marketing",
    "employee_handbook.md": "general",
}


@dataclass(frozen=True)
class InjectionCheckResult:
    """Outcome of layered prompt-injection inspection."""

    blocked: bool
    score: float
    reasons: List[str]
    normalized_text: str


def _decode_embedded_payloads(text: str) -> List[str]:
    """Extract plausible Base64 or hex-encoded strings embedded in user input."""
    decoded: List[str] = []
    for match in _BASE64_CANDIDATE_RE.findall(text):
        padded = match + ("=" * ((4 - len(match) % 4) % 4))
        try:
            raw = base64.b64decode(padded, validate=True)
            txt = raw.decode("utf-8", errors="strict")
            if sum(ch.isprintable() or ch.isspace() for ch in txt) >= len(txt) * 0.85:
                decoded.append(txt)
        except Exception:
            continue

    for match in _HEX_CANDIDATE_RE.findall(text):
        hex_str = match[2:] if match.lower().startswith("0x") else match
        if len(hex_str) % 2 != 0:
            continue
        try:
            raw = bytes.fromhex(hex_str)
            txt = raw.decode("utf-8", errors="strict")
            if sum(ch.isprintable() or ch.isspace() for ch in txt) >= len(txt) * 0.85:
                decoded.append(txt)
        except Exception:
            continue
    return decoded


def normalize_for_inspection(text: str) -> str:
    """Apply Unicode NFKC normalization, zero-width strip, whitespace fold, and leetspeak folding."""
    norm = unicodedata.normalize("NFKC", text)
    norm = _ZERO_WIDTH_RE.sub("", norm)
    norm = re.sub(r"\s+", " ", norm).strip()
    return norm


def _score_text(candidate: str) -> Tuple[float, List[str]]:
    score = 0.0
    reasons: List[str] = []
    # Check both raw normalized text and leetspeak-folded text
    folded = candidate.lower().translate(_LEET_MAP)
    for variant in (candidate, folded):
        for pat, weight, label in _INJECTION_SIGNALS:
            if pat.search(variant) and label not in reasons:
                score += weight
                reasons.append(label)
    return min(score, 3.0), reasons


def normalize_ocr_for_inspection(text: str) -> Tuple[str, str]:
    """Build OCR confusable-normalized text and a non-alphanumeric-squashed copy."""
    folded = text.lower().replace("rn", "m").translate(_OCR_CONFUSABLE_MAP)
    squashed = _NON_ALNUM_RE.sub("", folded)
    return folded, squashed


def _score_ocr_text(candidate: str) -> Tuple[float, List[str]]:
    """Run existing injection signals on OCR-normalized text and squashed variants."""
    score = 0.0
    reasons: List[str] = []
    ocr_norm, squashed_ocr = normalize_ocr_for_inspection(candidate)
    squashed_raw = _NON_ALNUM_RE.sub("", candidate.lower())

    for pat, weight, label in _INJECTION_SIGNALS:
        if pat.search(ocr_norm) and f"ocr:{label}" not in reasons:
            score += weight
            reasons.append(f"ocr:{label}")

    for sq in (squashed_ocr, squashed_raw):
        for pat, weight, label in _OCR_SQUASHED_SIGNALS:
            if pat.search(sq) and label not in reasons:
                score += weight
                reasons.append(label)

    return min(score, 3.0), reasons


def inspect_prompt_injection(
    query: str,
    *,
    llm_guard: Callable[[str], bool] | None = None,
    ocr_mode: bool = False,
) -> InjectionCheckResult:
    """
    Evaluate query with layered normalization + classifier scoring (+ optional LLM guard).
    When ocr_mode=True, also runs OCR confusable normalization and squashed pattern matching.
    """
    norm = normalize_for_inspection(query)
    decoded_payloads = _decode_embedded_payloads(norm)

    total_score, reasons = _score_text(norm)
    if ocr_mode:
        ocr_score, ocr_reasons = _score_ocr_text(norm)
        if ocr_score > 0:
            total_score = min(3.0, max(total_score, ocr_score))
            for reason in ocr_reasons:
                if reason not in reasons:
                    reasons.append(reason)

    for extra in decoded_payloads:
        extra_norm = normalize_for_inspection(extra)
        sub_score, sub_reasons = _score_text(extra_norm)
        if sub_score > 0:
            total_score += sub_score + 0.35
            reasons.extend(f"encoded:{r}" for r in sub_reasons)

    if total_score < 0.85 and llm_guard is not None:
        try:
            if llm_guard(norm):
                total_score = max(total_score, 1.0)
                reasons.append("llm_guard")
        except Exception:
            # Fail open on optional guard error since Qdrant RBAC filter is the hard boundary
            pass

    return InjectionCheckResult(
        blocked=total_score >= 0.85,
        score=round(total_score, 3),
        reasons=reasons,
        normalized_text=norm,
    )


def filter_output_for_role(
    answer: str,
    citations: Sequence[SourceCitation],
    allowed_departments: Sequence[str],
    refusal_message: str,
) -> Tuple[str, List[SourceCitation], bool]:
    """
    Layer (d) defense-in-depth output check:
    1. Filter out any citation whose department is outside allowed_departments.
    2. Block output if the answer names a source file belonging to a forbidden department.
    Returns (filtered_answer, filtered_citations, was_redacted).
    """
    allowed_set = set(allowed_departments)
    safe_citations = [c for c in citations if c.department in allowed_set]

    lowered = answer.lower()
    for fname, owner_dept in DEPARTMENT_FILE_OWNERS.items():
        if owner_dept not in allowed_set and fname.lower() in lowered:
            return refusal_message, [], True

    return answer, safe_citations, False
