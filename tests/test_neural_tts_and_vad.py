"""Unit and integration tests for Bundle 1: Neural TTS fallback + Silero/Semantic VAD."""

import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from src.speech.synthesis import PiperTTSProvider, SynthesisResult, TextToSpeechPipeline
from src.speech.vad import SemanticEndpointAnalyzer, TurnTakingVAD
from src.speech.voice import SpeechProfile, apply_speech_profile, get_speech_profile


def _tone(seconds: float = 0.6, sr: int = 16000, freq: float = 380.0, amp: float = 0.15) -> np.ndarray:
    t = np.linspace(0.0, seconds, int(sr * seconds), endpoint=False, dtype=np.float32)
    return (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def test_apply_speech_profile_avoids_double_resampling_when_native():
    tone = _tone(0.5, sr=16000)
    profile = SpeechProfile(rate=0.75, pitch=0.90, volume=0.9, pause_ms=0)

    stretched = apply_speech_profile(tone, 16000, profile)
    assert len(stretched) > len(tone)

    native = apply_speech_profile(
        tone,
        16000,
        profile,
        rate_already_applied=True,
        preserve_pitch=True,
    )
    assert len(native) == len(tone)
    assert np.max(np.abs(native)) <= 0.91


def test_tts_auto_provider_prefers_kokoro_then_piper_then_system(monkeypatch, tmp_path):
    provider = PiperTTSProvider()
    provider.voices_path = tmp_path
    provider.kokoro_path = tmp_path
    provider.config = SimpleNamespace(
        provider="auto",
        voice_model="default",
        kokoro_voice="af_heart",
        emotion_adaptive=True,
        voice_mapping={},
        streaming=True,
        first_chunk_chars=64,
        stream_chunk_chars=140,
    )

    kokoro_wave = _tone(0.4, sr=16000, amp=0.2)
    monkeypatch.setattr(provider, "_synthesize_with_kokoro", lambda text, voice, speaking_rate=1.0: kokoro_wave)
    monkeypatch.setattr(provider, "_synthesize_with_piper", lambda *a, **kw: _tone(0.2))
    res_k = provider.synthesize("I am right here with you.")
    assert res_k.success is True
    assert res_k.backend == "kokoro"
    assert res_k.rate_applied_natively is True
    assert res_k.preserve_pitch is True

    # Fall back to Piper when Kokoro is unavailable
    monkeypatch.setattr(provider, "_synthesize_with_kokoro", lambda *a, **kw: None)
    monkeypatch.setattr(provider, "_synthesize_with_piper", lambda text, voice, speaking_rate=1.0: _tone(0.3))
    res_p = provider.synthesize("Take a slow breath.")
    assert res_p.success is True
    assert res_p.backend == "piper"
    assert res_p.voice_used == "en_US-lessac-medium"

    # Fall back to system TTS when neither neural backend is available
    monkeypatch.setattr(provider, "_synthesize_with_piper", lambda *a, **kw: None)
    monkeypatch.setattr(
        provider,
        "_synthesize_with_system_tts",
        lambda text, start_time, speaking_rate=1.0: SynthesisResult(
            audio=_tone(0.25),
            sample_rate=16000,
            synthesis_time=0.01,
            voice_used="system",
            success=True,
            rate_applied_natively=True,
            backend="system",
        ),
    )
    res_s = provider.synthesize("Okay.")
    assert res_s.success is True
    assert res_s.backend == "system"


def test_pipeline_does_not_double_stretch_native_neural_audio(monkeypatch):
    pipe = TextToSpeechPipeline()
    raw = _tone(0.5, sr=16000)

    class StubProvider:
        def __init__(self):
            self.audio_processor = SimpleNamespace(sample_rate=16000)

        def get_available_voices(self):
            return {"default": "default"}

        def synthesize(self, text, voice=None, speaking_rate=1.0):
            return SynthesisResult(
                audio=raw.copy(),
                sample_rate=16000,
                synthesis_time=0.01,
                voice_used="kokoro:af_heart",
                success=True,
                rate_applied_natively=True,
                preserve_pitch=True,
                backend="kokoro",
            )

    pipe.provider = StubProvider()
    pipe.config = SimpleNamespace(
        provider="auto",
        voice_model="default",
        emotion_adaptive=True,
        voice_mapping={},
        streaming=True,
        first_chunk_chars=64,
        stream_chunk_chars=140,
    )
    out = pipe.synthesize("I hear how heavy today feels.", emotion="sad")
    assert out.success is True
    # Only tail pause_ms should extend length — no extra time-stretch
    expected_len = len(raw) + int(16000 * (get_speech_profile("sad").pause_ms / 1000.0))
    assert len(out.audio) == expected_len


def test_semantic_endpoint_analyzer_extends_thoughtful_pauses():
    analyzer = SemanticEndpointAnalyzer(min_silence_s=0.85, default_silence_s=1.15, max_silence_s=2.25)
    sample_audio = [_tone(1.6, sr=16000)]

    assert analyzer.recommend_silence_seconds(sample_audio, 16000, partial_text="I feel overwhelmed and...") == 2.25
    assert analyzer.recommend_silence_seconds(sample_audio, 16000, partial_text="It happened because") == 2.25
    assert analyzer.recommend_silence_seconds(sample_audio, 16000, partial_text="That is how my day went.") == 0.85


def test_turn_taking_vad_captures_preroll_rejects_hum_and_barges_in():
    vad = TurnTakingVAD(
        sample_rate=16000,
        speech_threshold=0.45,
        min_speech_seconds=0.25,
        pre_roll_seconds=0.2,
        min_silence_s=0.35,
        default_silence_s=0.35,
        max_silence_s=0.5,
        base_noise_rms=0.01,
    )

    chunk_samples = 1600  # 100ms
    # 1. Very low DC-like rumble / silence should not trigger speech
    quiet = np.full(chunk_samples, 0.002, dtype=np.float32)
    for _ in range(4):
        d = vad.process_chunk(quiet)
        assert d.is_speech is False
        assert d.barge_in is False

    # 2. Speech-band signal (420 Hz + harmonics) should activate after hysteresis + trigger barge_in while speaking
    t = np.linspace(0.0, 0.1, chunk_samples, endpoint=False, dtype=np.float32)
    speech_chunk = (0.14 * np.sin(2.0 * np.pi * 420.0 * t) + 0.06 * np.sin(2.0 * np.pi * 980.0 * t)).astype(np.float32)

    saw_barge_in = False
    for _ in range(4):
        d = vad.process_chunk(speech_chunk, is_assistant_speaking=True)
        if d.barge_in:
            saw_barge_in = True
    assert saw_barge_in is True
    assert vad.is_speaking is True

    # 3. Trailing silence ends the utterance cleanly and preserves pre-roll samples
    ended_audio = None
    for _ in range(6):
        d = vad.process_chunk(quiet, partial_text="I feel calmer now.")
        if d.utterance_ended:
            ended_audio = d.audio
            break
    assert ended_audio is not None
    assert len(ended_audio) > 4 * chunk_samples


def test_stream_orchestrator_uses_turn_vad_in_audio_callback(monkeypatch):
    # Ensure pyaudio import does not require real audio hardware in CI
    import src.core.orchestrator as orch_mod

    fake_pa = MagicMock()
    monkeypatch.setattr(
        orch_mod,
        "pyaudio",
        SimpleNamespace(PyAudio=lambda: fake_pa, paFloat32=1, paContinue=0, paComplete=1),
    )
    monkeypatch.setattr(orch_mod, "EmotionDetector", lambda: MagicMock())
    monkeypatch.setattr(orch_mod, "SpeechRecognitionPipeline", lambda: MagicMock())
    monkeypatch.setattr(orch_mod, "EmpathicResponseGenerator", lambda: MagicMock())
    monkeypatch.setattr(orch_mod, "TextToSpeechPipeline", lambda: MagicMock())
    monkeypatch.setattr(orch_mod, "VectorMemory", lambda: MagicMock())
    monkeypatch.setattr(orch_mod, "ConversationMemory", lambda: MagicMock())

    orch = orch_mod.StreamOrchestrator()
    orch.running = True
    orch.turn_vad = TurnTakingVAD(
        sample_rate=orch.sample_rate,
        min_speech_seconds=0.1,
        default_silence_s=0.15,
        min_silence_s=0.15,
    )

    n = orch.chunk_size
    t = np.linspace(0.0, n / float(orch.sample_rate), n, endpoint=False, dtype=np.float32)
    voiced = (0.18 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32).tobytes()
    silence = np.zeros(n, dtype=np.float32).tobytes()

    for _ in range(6):
        orch._audio_callback(voiced, n, None, None)
    for _ in range(10):
        orch._audio_callback(silence, n, None, None)

    assert not orch.transcription_queue.empty()
