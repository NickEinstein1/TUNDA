"""Negation-, phrase-, and intensity-aware local text emotion classifier."""

from __future__ import annotations

import logging
import re
from typing import Dict, List, Optional, Tuple

from .types import EmotionPrediction, compute_valence_arousal_dominance

logger = logging.getLogger(__name__)

_NEGATORS = {"not", "never", "no", "hardly", "barely", "neither", "isn't", "isnt", "aren't", "arent", "don't", "dont", "doesn't", "doesnt", "didn't", "didnt", "can't", "cant", "won't", "wont", "nothing"}
_INTENSIFIERS = {"very", "really", "so", "extremely", "deeply", "super", "incredibly", "completely", "totally", "utterly"}
_DIMINISHERS = {"slightly", "somewhat", "little", "bit", "kind", "kinda", "sort"}

_PHRASES: Dict[str, List[Tuple[str, float]]] = {
    "anxious": [
        ("panic attack", 1.2), ("can't breathe", 1.1), ("cannot breathe", 1.1),
        ("racing heart", 1.0), ("chest tight", 1.0), ("on edge", 0.9),
        ("overwhelmed", 0.9), ("freaking out", 1.0), ("spiraling", 1.0),
        ("can't sleep", 0.7), ("worried sick", 1.0), ("falling apart", 0.9),
    ],
    "sad": [
        ("worn out", 0.8), ("burnt out", 0.85), ("burned out", 0.85),
        ("empty inside", 1.0), ("heartbroken", 1.1), ("feel small", 0.8),
        ("just exhausted", 0.8), ("really tired", 0.7), ("miss him", 0.9),
        ("miss her", 0.9), ("miss them", 0.9), ("passed away", 1.1),
        ("feel alone", 0.9), ("no energy", 0.75),
    ],
    "angry": [
        ("fed up", 0.95), ("sick of", 0.9), ("had enough", 0.9),
        ("pissed off", 1.0), ("losing my patience", 0.9), ("drives me crazy", 0.85),
        ("unfair", 0.7), ("betrayed", 0.95),
    ],
    "happy": [
        ("so grateful", 1.0), ("really proud", 0.95), ("looking forward", 0.85),
        ("feel great", 0.95), ("good news", 0.9), ("best day", 1.0),
        ("so relieved", 0.9),
    ],
    "calm": [
        ("at peace", 1.0), ("feeling grounded", 0.95), ("slowing down", 0.8),
        ("breathing easier", 0.9), ("steady right now", 0.85), ("quiet mind", 0.9),
    ],
}

_LEXICON: Dict[str, Dict[str, float]] = {
    "happy": {
        "happy": 0.9, "joy": 0.95, "joyful": 0.95, "excited": 0.9, "great": 0.75,
        "wonderful": 0.9, "amazing": 0.9, "fantastic": 0.9, "love": 0.8,
        "grateful": 0.85, "thankful": 0.85, "relieved": 0.8, "proud": 0.8,
        "hopeful": 0.75, "delighted": 0.9, "glad": 0.7, "good": 0.55, "fine": 0.4,
    },
    "sad": {
        "sad": 0.95, "depressed": 1.0, "down": 0.75, "upset": 0.8, "crying": 0.95,
        "cry": 0.85, "hurt": 0.8, "disappointed": 0.8, "grief": 1.0, "grieving": 1.0,
        "lonely": 0.9, "alone": 0.75, "hopeless": 0.95, "empty": 0.85,
        "exhausted": 0.75, "tired": 0.55, "drained": 0.75, "heartbreak": 1.0,
        "miserable": 0.95, "low": 0.7, "heavy": 0.65,
    },
    "angry": {
        "angry": 0.95, "mad": 0.85, "furious": 1.0, "annoyed": 0.75,
        "frustrated": 0.85, "hate": 0.9, "rage": 1.0, "irritated": 0.8,
        "resentful": 0.85, "livid": 1.0, "outraged": 0.95, "hostile": 0.9,
    },
    "anxious": {
        "anxious": 0.95, "anxiety": 0.95, "worried": 0.85, "worry": 0.8,
        "nervous": 0.85, "scared": 0.9, "afraid": 0.9, "stress": 0.8,
        "stressed": 0.85, "panic": 1.0, "panicking": 1.0, "overwhelmed": 0.9,
        "terrified": 1.0, "tense": 0.75, "uneasy": 0.75, "dread": 0.9,
        "restless": 0.7, "spiraling": 0.95,
    },
    "calm": {
        "calm": 0.9, "peaceful": 0.95, "relaxed": 0.9, "serene": 0.95,
        "tranquil": 0.95, "grounded": 0.85, "centered": 0.85, "steady": 0.75,
        "settled": 0.8, "content": 0.8,
    },
}

_NEGATED_FLIP: Dict[str, str] = {
    "happy": "sad",
    "calm": "anxious",
    "sad": "neutral",
    "angry": "neutral",
    "anxious": "calm",
}

_SUPPORTED = ("happy", "sad", "angry", "anxious", "calm", "neutral")


class TextEmotionClassifier:
    """Negation- and phrase-aware affect classifier with optional local HF model."""

    def __init__(self, local_model_name: Optional[str] = None):
        self._hf_pipeline = None
        if local_model_name:
            self._try_load_local_hf(local_model_name)

    def _try_load_local_hf(self, model_name: str) -> None:
        try:
            from transformers import pipeline

            self._hf_pipeline = pipeline(
                "text-classification",
                model=model_name,
                local_files_only=True,
                top_k=None,
            )
            logger.info("Loaded local text emotion model: %s", model_name)
        except Exception as exc:
            logger.debug("Local text emotion HF model unavailable (%s); using lexical/phrase classifier", exc)
            self._hf_pipeline = None

    def predict(self, text: str) -> EmotionPrediction:
        cleaned = (text or "").strip()
        if not cleaned:
            return EmotionPrediction(
                emotion="neutral",
                confidence=0.5,
                probabilities={e: (1.0 if e == "neutral" else 0.0) for e in _SUPPORTED},
                features_used=0,
            )

        scores: Dict[str, float] = {e: 0.0 for e in _SUPPORTED}
        lowered = cleaned.lower()

        # 1. Phrase matching
        for emotion, phrases in _PHRASES.items():
            for phrase, weight in phrases:
                idx = lowered.find(phrase)
                if idx != -1:
                    prefix = lowered[max(0, idx - 18):idx].split()
                    negated = any(tok.strip(".,!?;:") in _NEGATORS for tok in prefix[-3:])
                    if negated:
                        target = _NEGATED_FLIP.get(emotion, "neutral")
                        scores[target] += weight * 0.65
                    else:
                        scores[emotion] += weight

        # 2. Masked/hedged distress (e.g., "I'm fine, just exhausted" / "okay I guess")
        if re.search(r"\b(i'?m|i am)\s+(fine|okay|ok)\b.*\b(exhausted|tired|overwhelmed|numb|empty|barely)\b", lowered):
            scores["sad"] += 0.65
            scores["happy"] = max(0.0, scores["happy"] - 0.5)

        # 3. Token-level scoring with negation & intensifier windows
        raw_tokens = re.findall(r"[a-z']+", lowered)
        for i, tok in enumerate(raw_tokens):
            window = raw_tokens[max(0, i - 3):i]
            negated = any(w in _NEGATORS for w in window)
            mult = 1.0
            if any(w in _INTENSIFIERS for w in window):
                mult = 1.28
            elif any(w in _DIMINISHERS for w in window):
                mult = 0.7

            for emotion, words in _LEXICON.items():
                if tok in words:
                    w = words[tok] * mult
                    if negated:
                        target = _NEGATED_FLIP.get(emotion, "neutral")
                        scores[target] += w * 0.7
                    else:
                        scores[emotion] += w

        non_neutral_total = sum(v for k, v in scores.items() if k != "neutral")
        if non_neutral_total <= 0.15:
            probs = {e: (0.8 if e == "neutral" else 0.04) for e in _SUPPORTED}
            v, a, d = compute_valence_arousal_dominance(probs, "neutral")
            return EmotionPrediction(
                emotion="neutral",
                confidence=0.55,
                probabilities=probs,
                features_used=len(raw_tokens),
                valence=v,
                arousal=a,
                dominance=d,
            )

        best_emotion = max((k for k in _SUPPORTED if k != "neutral"), key=lambda k: scores[k])
        best_score = scores[best_emotion]
        total = sum(scores.values()) or 1.0
        probs = {e: round(scores[e] / total, 4) for e in _SUPPORTED}
        confidence = min(0.92, max(0.35, 0.35 + best_score * 0.38))
        v, a, d = compute_valence_arousal_dominance(probs, best_emotion)
        return EmotionPrediction(
            emotion=best_emotion,
            confidence=round(float(confidence), 4),
            probabilities=probs,
            features_used=len(raw_tokens),
            valence=v,
            arousal=a,
            dominance=d,
        )
