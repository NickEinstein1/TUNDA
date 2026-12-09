"""Deep Learning based emotion detection using Wav2Vec2."""

import logging
import numpy as np
import torch
from typing import Dict, Optional, Union
import time
from transformers import pipeline

from .types import EmotionPrediction, compute_valence_arousal_dominance
from ..utils.config import config

logger = logging.getLogger(__name__)


def extract_paralinguistic_cues(audio: np.ndarray, sample_rate: int = 16000) -> Dict[str, float]:
    """Lightweight prosodic/paralinguistic cues (energy, pause ratio, zero-crossing)."""
    arr = np.asarray(audio, dtype=np.float32).flatten()
    if arr.size == 0:
        return {"rms": 0.0, "pause_ratio": 1.0, "quiet_voice": 0.0, "zcr": 0.0}
    rms = float(np.sqrt(np.mean(np.square(arr)) + 1e-12))
    frame_len = max(160, int(0.02 * max(8000, sample_rate)))
    n_frames = max(1, arr.size // frame_len)
    if n_frames > 1:
        framed = arr[: n_frames * frame_len].reshape(n_frames, frame_len)
        frame_rms = np.sqrt(np.mean(np.square(framed), axis=1) + 1e-12)
        pause_ratio = float(np.mean(frame_rms < 0.012))
    else:
        pause_ratio = 1.0 if rms < 0.012 else 0.0
    signs = np.signbit(arr)
    zcr = float(np.mean(signs[1:] != signs[:-1])) if arr.size > 1 else 0.0
    return {
        "rms": round(rms, 5),
        "pause_ratio": round(pause_ratio, 4),
        "quiet_voice": 1.0 if 0.004 <= rms <= 0.028 else 0.0,
        "zcr": round(zcr, 4),
    }

class DeepLearningEmotionDetector:
    """Emotion detector using HuggingFace Transformers (Wav2Vec2)."""
    
    def __init__(self):
        self.config = config.emotion_detection
        self.model_name = getattr(self.config, "dl_model_name", "superb/wav2vec2-base-superb-er")
        self.device = self.config.device
        self.pipeline = None
        self.emotion_map = {
            "neu": "neutral",
            "hap": "happy",
            "sad": "sad",
            "ang": "angry",
            "fear": "anxious", # Mapping fear to anxious
        }
        self._load_model()

    def _load_model(self):
        """Load the Wav2Vec2 model pipeline without blocking offline runs."""
        try:
            logger.info(f"Loading emotion model: {self.model_name}")
            device = self.device
            if device is None:
                device = "cuda" if torch.cuda.is_available() else "cpu"
            local_only = bool(getattr(self.config, "local_files_only", False))
            self.pipeline = pipeline(
                "audio-classification",
                model=self.model_name,
                device=0 if device == "cuda" else -1,
                model_kwargs={"local_files_only": local_only} if local_only else {},
            )
            logger.info("Deep Learning emotion model loaded successfully")
        except Exception as e:
            logger.warning(f"DL emotion model unavailable ({e}); using acoustic paralinguistic affect fallback")
            self.pipeline = None

    def _acoustic_fallback(self, audio: np.ndarray) -> EmotionPrediction:
        """Estimate soft emotion + continuous VAD from prosody when neural model isn't loaded."""
        sample_rate = int(getattr(config.audio, "sample_rate", 16000) or 16000)
        cues = extract_paralinguistic_cues(audio, sample_rate=sample_rate)
        rms = cues["rms"]
        pause_ratio = cues["pause_ratio"]
        zcr = cues["zcr"]

        if rms < 0.003:
            return self._default_prediction(cues=cues)

        # High pause ratio + soft energy points gently toward sad/low arousal;
        # brisk high energy + sharp zero crossings toward anxious/angry arousal
        if cues["quiet_voice"] and pause_ratio > 0.35:
            probs = {"sad": 0.45, "calm": 0.25, "neutral": 0.30}
            emotion = "sad"
            conf = 0.42
        elif rms > 0.14 and zcr > 0.16:
            probs = {"anxious": 0.40, "angry": 0.32, "neutral": 0.28}
            emotion = "anxious"
            conf = 0.45
        elif rms > 0.08 and pause_ratio < 0.2:
            probs = {"happy": 0.38, "calm": 0.27, "neutral": 0.35}
            emotion = "happy"
            conf = 0.38
        else:
            probs = {"neutral": 0.65, "calm": 0.35}
            emotion = "neutral"
            conf = 0.50

        valence, arousal, dominance = compute_valence_arousal_dominance(probs, emotion)
        # Blend empirical acoustic energy into arousal
        arousal = round(float(np.clip(0.65 * arousal + 0.35 * min(1.0, rms / 0.16), 0.0, 1.0)), 4)
        return EmotionPrediction(
            emotion=emotion,
            confidence=conf,
            probabilities=probs,
            features_used=4,
            valence=valence,
            arousal=arousal,
            dominance=dominance,
            cues=cues,
        )

    def predict_emotion(self, audio: np.ndarray) -> EmotionPrediction:
        """Predict emotion and continuous VAD coordinates from raw audio waveform."""
        if audio is None or len(audio) == 0:
            return self._default_prediction()
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)

        sample_rate = int(getattr(config.audio, "sample_rate", 16000) or 16000)
        cues = extract_paralinguistic_cues(audio, sample_rate=sample_rate)

        if self.pipeline is None:
            return self._acoustic_fallback(audio)

        try:
            predictions = self.pipeline({"array": audio, "sampling_rate": sample_rate})
            if not predictions:
                return self._acoustic_fallback(audio)

            top_pred = predictions[0]
            label = top_pred["label"]
            score = top_pred["score"]
            mapped_emotion = self.emotion_map.get(label, "neutral")

            probabilities = {}
            for pred in predictions:
                mapped_label = self.emotion_map.get(pred["label"], "other")
                if mapped_label != "other":
                    probabilities[mapped_label] = max(probabilities.get(mapped_label, 0.0), float(pred["score"]))

            valence, arousal, dominance = compute_valence_arousal_dominance(probabilities, mapped_emotion)
            arousal = round(float(np.clip(0.8 * arousal + 0.2 * min(1.0, cues["rms"] / 0.16), 0.0, 1.0)), 4)

            return EmotionPrediction(
                emotion=mapped_emotion,
                confidence=float(score),
                probabilities=probabilities,
                features_used=0,
                valence=valence,
                arousal=arousal,
                dominance=dominance,
                cues=cues,
            )

        except Exception as e:
            logger.error(f"DL Emotion prediction failed: {e}")
            return self._acoustic_fallback(audio)

    def _default_prediction(self, cues: Optional[Dict[str, float]] = None) -> EmotionPrediction:
        """Return neutral fallback."""
        return EmotionPrediction(
            emotion="neutral",
            confidence=0.0,
            probabilities={"neutral": 1.0},
            features_used=0,
            valence=0.0,
            arousal=0.35,
            dominance=0.50,
            cues=cues,
        )
