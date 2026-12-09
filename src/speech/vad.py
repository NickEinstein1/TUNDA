"""Silero ONNX and semantic turn-taking VAD for empathic conversation.

Combines three layers so TUNDA responds naturally without cutting people off
mid-thought or triggering false barge-ins on background room noise:
1. ``SileroOnnxDetector``: runs Silero VAD directly via ``onnxruntime`` when
   ``models/vad/silero_vad.onnx`` is present, falling back to an adaptive
   noise-floor + speech-band energy + zero-crossing detector offline.
2. ``SemanticEndpointAnalyzer``: detects incomplete syntactic cues and
   trailing rising/hesitant prosody to extend pause tolerance dynamically.
3. ``TurnTakingVAD``: manages pre-roll buffering, speech onset hysteresis,
   adaptive endpointing, and echo-aware barge-in gating.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import logging
from pathlib import Path
import re
from typing import Deque, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

_HESITANT_TAILS = (
    "um",
    "uh",
    "er",
    "hmm",
    "like",
    "well",
    "and",
    "but",
    "so",
    "because",
    "or",
    "if",
    "though",
    "i mean",
    "you know",
    "kind of",
    "sort of",
    "maybe",
)


@dataclass
class VADDecision:
    """Per-chunk decision emitted by ``TurnTakingVAD``."""

    is_speech: bool
    speech_prob: float
    barge_in: bool = False
    utterance_ended: bool = False
    audio: Optional[np.ndarray] = None
    silence_target_s: float = 1.1


class SileroOnnxDetector:
    """Speech probability detector backed by Silero ONNX or adaptive DSP fallback."""

    def __init__(
        self,
        sample_rate: int = 16000,
        model_path: Optional[Path] = None,
        base_noise_rms: float = 0.008,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.base_noise_rms = float(base_noise_rms)
        self._noise_floor = float(base_noise_rms)
        self._session = None
        self._state = None
        self._context = np.zeros((1, 64), dtype=np.float32)
        self._using_silero = False

        candidate = Path(model_path) if model_path is not None else Path("models/vad/silero_vad.onnx")
        if candidate.exists():
            self._init_onnx(candidate)

    def _init_onnx(self, model_path: Path) -> None:
        try:
            import onnxruntime as ort  # type: ignore

            opts = ort.SessionOptions()
            opts.inter_op_num_threads = 1
            opts.intra_op_num_threads = 1
            self._session = ort.InferenceSession(
                str(model_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            self._state = np.zeros((2, 1, 128), dtype=np.float32)
            self._using_silero = True
            logger.info("Loaded Silero VAD ONNX model from %s", model_path)
        except Exception as exc:
            logger.debug("Silero ONNX unavailable (%s); using adaptive acoustic VAD", exc)
            self._session = None
            self._using_silero = False

    @property
    def backend_name(self) -> str:
        return "silero_onnx" if self._using_silero else "adaptive_dsp"

    @property
    def noise_floor(self) -> float:
        return self._noise_floor

    def reset_states(self) -> None:
        if self._state is not None:
            self._state.fill(0.0)
        self._context.fill(0.0)

    def _run_silero_window(self, window: np.ndarray) -> float:
        x = window.reshape(1, -1).astype(np.float32)
        if self.sample_rate == 16000:
            x_ctx = np.concatenate([self._context, x], axis=1)
            self._context = x_ctx[:, -64:]
        else:
            x_ctx = x
        inputs = {
            "input": x_ctx,
            "state": self._state,
            "sr": np.array(self.sample_rate, dtype=np.int64),
        }
        out, new_state = self._session.run(None, inputs)
        self._state = new_state
        return float(np.asarray(out).squeeze())

    def _acoustic_speech_prob(self, audio: np.ndarray) -> float:
        if audio.size == 0:
            return 0.0

        rms = float(np.sqrt(np.mean(np.square(audio)) + 1e-12))
        snr_threshold = max(self.base_noise_rms, self._noise_floor * 2.1)

        # Track stationary noise floor slowly when frames stay low-energy
        if rms <= snr_threshold * 1.15:
            self._noise_floor = float(np.clip(0.95 * self._noise_floor + 0.05 * rms, 0.002, 0.08))

        # Speech zero-crossing rate check rejects DC hum and ultra-high static
        signs = np.signbit(audio)
        zcr = float(np.mean(signs[1:] != signs[:-1])) if audio.size > 1 else 0.0
        zcr_score = 1.0 if 0.015 <= zcr <= 0.45 else 0.35

        # Speech-band energy ratio (300Hz - 3400Hz) via lightweight FFT
        band_score = 1.0
        if audio.size >= 128:
            spec = np.abs(np.fft.rfft(audio * np.hanning(audio.size)))
            freqs = np.fft.rfftfreq(audio.size, d=1.0 / max(1, self.sample_rate))
            total_power = float(np.sum(spec ** 2) + 1e-12)
            speech_mask = (freqs >= 250.0) & (freqs <= 3800.0)
            band_ratio = float(np.sum(spec[speech_mask] ** 2) / total_power)
            band_score = float(np.clip((band_ratio - 0.15) / 0.45, 0.15, 1.0))

        energy_ratio = rms / max(snr_threshold, 1e-6)
        energy_score = float(np.clip((energy_ratio - 0.55) / 1.45, 0.0, 1.0))
        prob = energy_score * (0.55 + 0.45 * zcr_score * band_score)
        return float(np.clip(prob, 0.0, 1.0))

    def speech_probability(self, chunk: np.ndarray) -> float:
        """Return probability in [0.0, 1.0] that ``chunk`` contains human speech."""
        audio = np.asarray(chunk, dtype=np.float32).flatten()
        if audio.size == 0:
            return 0.0

        rms = float(np.sqrt(np.mean(np.square(audio)) + 1e-12))
        if rms <= max(self.base_noise_rms, self._noise_floor * 1.4):
            self._noise_floor = float(np.clip(0.95 * self._noise_floor + 0.05 * rms, 0.002, 0.08))

        if self._using_silero and self._session is not None:
            win_size = 512 if self.sample_rate == 16000 else 256
            if audio.size >= win_size:
                try:
                    probs = []
                    for offset in range(0, audio.size - win_size + 1, win_size):
                        probs.append(self._run_silero_window(audio[offset : offset + win_size]))
                    if probs:
                        return float(np.clip(max(probs), 0.0, 1.0))
                except Exception as exc:
                    logger.debug("Silero inference error (%s); reverting to DSP fallback", exc)
                    self._using_silero = False

        return self._acoustic_speech_prob(audio)


class SemanticEndpointAnalyzer:
    """Estimates how long to wait before finalizing the speaker's turn."""

    def __init__(
        self,
        min_silence_s: float = 0.85,
        default_silence_s: float = 1.15,
        max_silence_s: float = 2.25,
    ) -> None:
        self.min_silence_s = float(min_silence_s)
        self.default_silence_s = float(default_silence_s)
        self.max_silence_s = float(max_silence_s)

    def recommend_silence_seconds(
        self,
        speech_frames: Sequence[np.ndarray],
        sample_rate: int,
        partial_text: Optional[str] = None,
    ) -> float:
        """Return target trailing silence duration based on text & tail prosody."""
        if partial_text:
            cleaned = re.sub(r"\s+", " ", partial_text.strip().lower())
            if cleaned.endswith(("...", ",", "-", "—")):
                return self.max_silence_s
            tokens = re.findall(r"[a-z']+", cleaned)
            if tokens:
                tail_two = " ".join(tokens[-2:]) if len(tokens) >= 2 else tokens[-1]
                if tokens[-1] in _HESITANT_TAILS or tail_two in _HESITANT_TAILS:
                    return self.max_silence_s
            if cleaned.endswith((".", "!", "?")) and len(cleaned) >= 12:
                return self.min_silence_s

        # Acoustic tail check: if speaker ended quickly (< 1.2s total) or tail energy stayed flat/sustained
        total_samples = sum(len(f) for f in speech_frames)
        if total_samples <= 0 or sample_rate <= 0:
            return self.default_silence_s

        duration_s = total_samples / float(sample_rate)
        if duration_s < 1.1:
            # Very short fragment (often "I...", "Well...") — allow a bit more pause before cutting off
            return min(self.max_silence_s, self.default_silence_s + 0.45)

        return self.default_silence_s


class TurnTakingVAD:
    """Stateful turn-taking manager wrapping Silero/adaptive VAD + pre-roll + semantic pauses."""

    def __init__(
        self,
        sample_rate: int = 16000,
        speech_threshold: float = 0.48,
        min_speech_seconds: float = 0.4,
        max_speech_seconds: float = 30.0,
        pre_roll_seconds: float = 0.30,
        min_silence_s: float = 0.85,
        default_silence_s: float = 1.15,
        max_silence_s: float = 2.25,
        base_noise_rms: float = 0.01,
        barge_in_multiplier: float = 2.4,
        model_path: Optional[Path] = None,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.speech_threshold = float(speech_threshold)
        self.min_speech_seconds = float(min_speech_seconds)
        self.max_speech_seconds = float(max_speech_seconds)
        self.pre_roll_samples = max(0, int(round(pre_roll_seconds * self.sample_rate)))
        self.barge_in_multiplier = float(barge_in_multiplier)

        self.detector = SileroOnnxDetector(
            sample_rate=self.sample_rate,
            model_path=model_path,
            base_noise_rms=base_noise_rms,
        )
        self.endpoint = SemanticEndpointAnalyzer(
            min_silence_s=min_silence_s,
            default_silence_s=default_silence_s,
            max_silence_s=max_silence_s,
        )

        self._pre_roll: Deque[np.ndarray] = deque()
        self._pre_roll_len = 0
        self._speech_frames: list[np.ndarray] = []
        self._speech_samples = 0
        self._silence_samples = 0
        self._onset_streak = 0
        self.is_speaking = False

    def reset(self) -> None:
        self._speech_frames.clear()
        self._speech_samples = 0
        self._silence_samples = 0
        self._onset_streak = 0
        self.is_speaking = False
        self.detector.reset_states()

    def _push_pre_roll(self, chunk: np.ndarray) -> None:
        if self.pre_roll_samples <= 0:
            return
        self._pre_roll.append(chunk)
        self._pre_roll_len += chunk.size
        while self._pre_roll and (self._pre_roll_len - self._pre_roll[0].size) >= self.pre_roll_samples:
            dropped = self._pre_roll.popleft()
            self._pre_roll_len -= dropped.size

    def process_chunk(
        self,
        chunk: np.ndarray,
        *,
        is_assistant_speaking: bool = False,
        partial_text: Optional[str] = None,
    ) -> VADDecision:
        """Process one incoming audio frame and return turn-taking state."""
        arr = np.asarray(chunk, dtype=np.float32).flatten()
        if arr.size == 0:
            return VADDecision(is_speech=False, speech_prob=0.0)

        prob = self.detector.speech_probability(arr)
        rms = float(np.sqrt(np.mean(np.square(arr)) + 1e-12))

        barge_in = False
        if is_assistant_speaking:
            barge_gate = max(self.detector.base_noise_rms * 2.0, self.detector.noise_floor * self.barge_in_multiplier)
            if prob >= max(self.speech_threshold, 0.58) and rms >= barge_gate:
                barge_in = True

        is_speech = prob >= self.speech_threshold
        silence_target_s = self.endpoint.default_silence_s

        if is_speech:
            self._onset_streak += 1
            if not self.is_speaking:
                # Require 1 strong chunk or 2 consecutive frames to suppress isolated clicks
                if prob >= max(self.speech_threshold + 0.12, 0.62) or self._onset_streak >= 2:
                    self.is_speaking = True
                    if self._pre_roll:
                        for pre in self._pre_roll:
                            self._speech_frames.append(pre)
                            self._speech_samples += pre.size
                        self._pre_roll.clear()
                        self._pre_roll_len = 0
                    self._speech_frames.append(arr)
                    self._speech_samples += arr.size
                    self._silence_samples = 0
                else:
                    self._push_pre_roll(arr)
            else:
                self._speech_frames.append(arr)
                self._speech_samples += arr.size
                self._silence_samples = 0
        else:
            self._onset_streak = 0
            if not self.is_speaking:
                self._push_pre_roll(arr)
                return VADDecision(
                    is_speech=False,
                    speech_prob=prob,
                    barge_in=barge_in,
                    silence_target_s=silence_target_s,
                )

            self._speech_frames.append(arr)
            self._speech_samples += arr.size
            self._silence_samples += arr.size

            silence_target_s = self.endpoint.recommend_silence_seconds(
                self._speech_frames,
                self.sample_rate,
                partial_text=partial_text,
            )
            silence_s = self._silence_samples / float(max(1, self.sample_rate))
            total_s = self._speech_samples / float(max(1, self.sample_rate))

            if silence_s >= silence_target_s or total_s >= self.max_speech_seconds:
                full_audio = np.concatenate(self._speech_frames) if self._speech_frames else np.array([], dtype=np.float32)
                voiced_s = (self._speech_samples - self._silence_samples) / float(max(1, self.sample_rate))
                self.reset()
                if voiced_s >= self.min_speech_seconds and full_audio.size > 0:
                    return VADDecision(
                        is_speech=False,
                        speech_prob=prob,
                        barge_in=barge_in,
                        utterance_ended=True,
                        audio=full_audio,
                        silence_target_s=silence_target_s,
                    )

        # Guard against unbounded buffering during continuous speech
        if self.is_speaking and (self._speech_samples / float(max(1, self.sample_rate))) >= self.max_speech_seconds:
            full_audio = np.concatenate(self._speech_frames)
            self.reset()
            return VADDecision(
                is_speech=True,
                speech_prob=prob,
                barge_in=barge_in,
                utterance_ended=True,
                audio=full_audio,
                silence_target_s=silence_target_s,
            )

        return VADDecision(
            is_speech=is_speech,
            speech_prob=prob,
            barge_in=barge_in,
            utterance_ended=False,
            silence_target_s=silence_target_s,
        )
