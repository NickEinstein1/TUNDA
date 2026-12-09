"""Fuse audio emotion with negation- and phrase-aware text affect."""

from dataclasses import dataclass
from typing import Optional

from .text_classifier import TextEmotionClassifier
from .types import EmotionPrediction, compute_valence_arousal_dominance


@dataclass
class TextSentiment:
    label: str
    score: float
    emotion: str = "neutral"


class EmotionFusion:
    def __init__(self, text_classifier: Optional[TextEmotionClassifier] = None):
        self.text_classifier = text_classifier or TextEmotionClassifier()

    def analyze_text(self, text: str) -> TextSentiment:
        pred = self.text_classifier.predict(text)
        if pred.emotion in {"happy", "calm"}:
            return TextSentiment(label="positive", score=pred.confidence, emotion=pred.emotion)
        if pred.emotion in {"sad", "angry", "anxious"}:
            return TextSentiment(label="negative", score=pred.confidence, emotion=pred.emotion)
        return TextSentiment(label="neutral", score=0.0, emotion="neutral")

    def fuse(
        self,
        audio_pred: EmotionPrediction,
        text: str,
        asr_confidence: float,
        text_boost: float = 0.0,
    ) -> EmotionPrediction:
        """Fuse audio-based emotion with text; text_boost (0–~0.45) trusts words more (user calibration)."""
        sentiment = self.analyze_text(text)
        text_emotion = self._map_sentiment_to_emotion(sentiment, text)
        audio_weight = 1.0 - min(0.8, max(0.0, asr_confidence))
        text_weight = 1.0 - audio_weight
        if sentiment.label == "neutral":
            text_weight *= 0.4
            audio_weight = 1.0 - text_weight

        # Calibration from user feedback: shift weight toward lexical/text path
        boost = max(0.0, min(0.45, float(text_boost)))
        audio_weight *= 1.0 - boost
        text_weight = max(0.0, min(1.0, 1.0 - audio_weight))

        fused_emotion = audio_pred.emotion
        fused_confidence = audio_pred.confidence * audio_weight
        if text_emotion:
            fused_emotion = text_emotion
            fused_confidence += sentiment.score * text_weight

        fused_confidence = min(1.0, max(0.0, fused_confidence))
        probabilities = {k: round(float(v) * audio_weight, 4) for k, v in (audio_pred.probabilities or {}).items()}
        if text_emotion:
            probabilities[text_emotion] = round(
                max(probabilities.get(text_emotion, 0.0), float(sentiment.score) * text_weight, fused_confidence * 0.8),
                4,
            )

        valence, arousal, dominance = compute_valence_arousal_dominance(probabilities, fused_emotion)
        if getattr(audio_pred, "cues", None) and audio_pred.arousal is not None:
            arousal = round(max(0.0, min(1.0, 0.7 * arousal + 0.3 * float(audio_pred.arousal))), 4)

        return EmotionPrediction(
            emotion=fused_emotion,
            confidence=fused_confidence,
            probabilities=probabilities,
            features_used=audio_pred.features_used,
            valence=valence,
            arousal=arousal,
            dominance=dominance,
            cues=getattr(audio_pred, "cues", None),
        )

    def _map_sentiment_to_emotion(self, sentiment: TextSentiment, text: str) -> Optional[str]:
        if sentiment.emotion and sentiment.emotion != "neutral":
            return sentiment.emotion
        if sentiment.label == "positive":
            return "happy"
        if sentiment.label == "negative":
            return "sad"
        return None
