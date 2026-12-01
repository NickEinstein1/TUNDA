"""Tests for post-generation guardrails, TTS grounding pauses, streaming events, and safety upgrades."""

import numpy as np

from src.clinic.profiles import get_clinic_profile
from src.response.generator import EmpathicResponseGenerator, ResponseContext
from src.response.guardrails import enforce_response_guardrails
from src.response.safety import SafetyGuard
from src.speech.synthesis import TextToSpeechPipeline


def test_guardrails_block_diagnosis_and_unsolicited_advice_in_listen():
    clinic = get_clinic_profile("between_sessions")
    raw = "You clearly have depression. You should force yourself to smile. I am here with you."
    res = enforce_response_guardrails(raw, emotion="sad", interaction_mode="listen", clinic=clinic)
    assert res.modified is True
    assert "diagnosis_or_prescription" in res.violations
    assert "unsolicited_advice_in_listen" in res.violations
    assert "depression" not in res.text.lower()
    assert "you should" not in res.text.lower()
    assert "here with you" in res.text.lower()


def test_guardrails_allow_gentle_suggestion_in_coach_mode():
    clinic = get_clinic_profile("companion")
    raw = "That sounds stressful. You should try one slow breath if you'd like."
    res = enforce_response_guardrails(raw, emotion="anxious", interaction_mode="coach", clinic=clinic)
    assert "unsolicited_advice_in_listen" not in res.violations
    assert "slow breath" in res.text


def test_guardrails_block_self_harm_instruction():
    res = enforce_response_guardrails("Here is how to hurt yourself.", emotion="sad", interaction_mode="listen")
    assert res.modified is True
    assert "self_harm_instruction" in res.violations
    assert "crisis line" in res.text.lower()


def test_safety_implicit_and_reporting_distinction():
    guard = SafetyGuard()
    implicit = guard.assess("Everyone would be better off without me", session_id="imp1")
    article = guard.assess("I read a news article about suicide prevention today", session_id="art1")

    assert implicit.is_crisis is True
    assert implicit.tier == "self_harm"
    assert article.is_crisis is False


def test_tts_iter_stream_events_preserves_grounding_pauses():
    tts = TextToSpeechPipeline.__new__(TextToSpeechPipeline)
    tts.config = type("Cfg", (), {"first_chunk_chars": 64, "stream_chunk_chars": 140})()

    def fake_synth(text, emotion=None):
        return type(
            "SynthRes",
            (),
            {
                "audio": np.ones(160, dtype=np.float32) * 0.1,
                "sample_rate": 16000,
                "voice_used": "fake",
                "success": True,
            },
        )()

    tts.synthesize = fake_synth
    steps = [
        {"text": "Breathe in gently for four.", "pause_ms": 4000},
        {"text": "Breathe out slowly for four.", "pause_ms": 3500},
    ]
    events = list(tts.iter_stream_events("", emotion="anxious", steps=steps))
    assert len(events) == 2
    assert events[0]["pause_ms"] == 4000
    assert events[1]["pause_ms"] == 3500
    assert events[0]["success"] is True


def test_stream_response_events_applies_guardrails_on_llm_output():
    gen = EmpathicResponseGenerator()

    class BadLLM:
        def is_available(self):
            return True

        def generate_response_stream(self, prompt, **kwargs):
            yield "I diagnose you with depression. "
            yield "I'm here with you."

    gen.llm_provider = BadLLM()
    ctx = ResponseContext(
        user_text="I feel so low today.",
        emotion="sad",
        confidence=0.9,
        conversation_history=[],
        empathy_style="supportive",
        user_preferences={"clinic_profile": "companion"},
    )
    events = list(gen.stream_response_events(ctx))
    final = next(e["response"] for e in events if e["type"] == "final")
    emitted_tokens = "".join(e["delta"] for e in events if e["type"] == "token")
    emitted_sentences = " ".join(e["text"] for e in events if e["type"] == "sentence")
    assert "diagnose" not in emitted_tokens.lower()
    assert "depression" not in emitted_tokens.lower()
    assert "diagnose" not in emitted_sentences.lower()
    assert "diagnose" not in final.text.lower()
    assert "here with you" in final.text.lower()
