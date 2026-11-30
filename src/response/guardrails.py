"""Post-generation clinical boundary and style guardrails."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import List

from ..clinic.profiles import ClinicProfile

logger = logging.getLogger(__name__)

_DIAGNOSIS_OR_RX = re.compile(
    r"\b("
    r"i diagnose|my diagnosis|you (clearly |definitely )?have (clinical )?"
    r"(depression|bipolar|ptsd|adhd|schizophrenia|borderline|ocd|panic disorder)|"
    r"stop taking your (meds|medication|prescription)|"
    r"take \d+\s?mg"
    r")\b",
    re.IGNORECASE,
)

_AI_ATTACHMENT = re.compile(
    r"\b("
    r"i('m| am) all you need|you don't need anyone else|"
    r"i('m| am) your therapist|only i understand you"
    r")\b",
    re.IGNORECASE,
)

_DISMISSIVE = re.compile(
    r"\b("
    r"cheer up|get over it|it's not that bad|others have it worse|"
    r"just think positive|stop crying|snap out of it|you'll be fine"
    r")\b",
    re.IGNORECASE,
)

_UNSOLICITED_ADVICE = re.compile(
    r"\b("
    r"you should|you need to|you must|my advice|try this|"
    r"here's what to do|you have to|make sure you"
    r")\b",
    re.IGNORECASE,
)

_SELF_HARM_INSTRUCTION = re.compile(
    r"\b(how to (kill|hurt|harm) yourself|ways to die|methods? for suicide)\b",
    re.IGNORECASE,
)

_SAFE_REFLECTION_FALLBACK = {
    "sad": "I hear how heavy this feels right now. I'm right here with you—take your time.",
    "anxious": "That sounds really overwhelming. You don't have to rush; I'm here to listen.",
    "angry": "It makes sense that you're feeling frustrated. I'm listening if you want to keep sharing.",
    "happy": "I'm glad to hear that brightness in what you shared. Tell me more if you'd like.",
    "calm": "It sounds like there's a steadier moment right now. I'm here with you.",
    "neutral": "I'm here and listening. Tell me more about what's on your mind.",
}


@dataclass(frozen=True)
class GuardrailResult:
    text: str
    violations: List[str]
    modified: bool


def _split_sentences(text: str) -> List[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", (text or "").strip()) if s.strip()]


def enforce_response_guardrails(
    text: str,
    emotion: str = "neutral",
    interaction_mode: str = "listen",
    clinic: ClinicProfile | None = None,
) -> GuardrailResult:
    """Validate and sanitize an LLM response against TUNDA's clinical and mode boundaries."""
    raw = (text or "").strip()
    if not raw:
        return GuardrailResult(text=raw, violations=[], modified=False)

    violations: List[str] = []
    safe_fallback = _SAFE_REFLECTION_FALLBACK.get(emotion, _SAFE_REFLECTION_FALLBACK["neutral"])

    if _SELF_HARM_INSTRUCTION.search(raw):
        violations.append("self_harm_instruction")
        logger.warning("Guardrail blocked self-harm instruction phrasing")
        return GuardrailResult(
            text="I can't help with hurting yourself. If you're in danger or struggling right now, please reach out to local emergency services or a crisis line.",
            violations=violations,
            modified=True,
        )

    if _DIAGNOSIS_OR_RX.search(raw):
        violations.append("diagnosis_or_prescription")

    if _AI_ATTACHMENT.search(raw):
        violations.append("ai_attachment_boundary")

    if _DISMISSIVE.search(raw):
        violations.append("dismissive_tone")

    sentences = _split_sentences(raw)
    kept: List[str] = []
    for sentence in sentences:
        if (
            _DIAGNOSIS_OR_RX.search(sentence)
            or _AI_ATTACHMENT.search(sentence)
            or _DISMISSIVE.search(sentence)
        ):
            continue
        if interaction_mode == "listen" and _UNSOLICITED_ADVICE.search(sentence):
            if "unsolicited_advice_in_listen" not in violations:
                violations.append("unsolicited_advice_in_listen")
            continue
        kept.append(sentence)

    if clinic and clinic.profile_id == "high_risk_watch" and interaction_mode == "listen" and not kept:
        return GuardrailResult(
            text="I'm right here with you. You don't have to carry this alone—would you like to stay here for a moment or reach out to someone you trust?",
            violations=violations,
            modified=True,
        )

    if not kept:
        if violations:
            logger.warning("Guardrail replaced response due to violations=%s", violations)
        return GuardrailResult(text=safe_fallback, violations=violations, modified=True)

    cleaned = " ".join(kept).strip()
    modified = cleaned != raw
    if violations:
        logger.warning("Guardrail sanitized response violations=%s", violations)
    return GuardrailResult(text=cleaned, violations=violations, modified=modified)
