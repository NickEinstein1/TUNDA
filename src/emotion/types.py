from dataclasses import dataclass
from typing import Dict, Optional


# Circumplex / VAD prototypes per discrete emotion
_AFFECT_PROTOTYPES: Dict[str, tuple[float, float, float]] = {
    "happy": (0.85, 0.65, 0.72),
    "calm": (0.55, 0.22, 0.68),
    "neutral": (0.0, 0.35, 0.50),
    "sad": (-0.75, 0.25, 0.28),
    "anxious": (-0.65, 0.85, 0.25),
    "angry": (-0.70, 0.88, 0.62),
}


def compute_valence_arousal_dominance(
    probabilities: Dict[str, float],
    fallback_emotion: str = "neutral",
) -> tuple[float, float, float]:
    """Compute continuous valence [-1, 1], arousal [0, 1], dominance [0, 1]."""
    total = 0.0
    v_sum = 0.0
    a_sum = 0.0
    d_sum = 0.0
    for label, weight in (probabilities or {}).items():
        w = max(0.0, float(weight or 0.0))
        if w <= 0.0:
            continue
        proto = _AFFECT_PROTOTYPES.get(label, _AFFECT_PROTOTYPES["neutral"])
        v_sum += w * proto[0]
        a_sum += w * proto[1]
        d_sum += w * proto[2]
        total += w

    if total <= 0.0:
        return _AFFECT_PROTOTYPES.get(fallback_emotion, _AFFECT_PROTOTYPES["neutral"])
    return (
        round(max(-1.0, min(1.0, v_sum / total)), 4),
        round(max(0.0, min(1.0, a_sum / total)), 4),
        round(max(0.0, min(1.0, d_sum / total)), 4),
    )


@dataclass
class EmotionPrediction:
    """Result of emotion prediction with optional continuous VAD dimensions."""
    emotion: str
    confidence: float
    probabilities: Dict[str, float]
    features_used: int
    valence: float = 0.0
    arousal: float = 0.35
    dominance: float = 0.50
    cues: Optional[Dict[str, float]] = None
