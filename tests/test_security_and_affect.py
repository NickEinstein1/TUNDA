"""Tests for TextEmotionClassifier, trajectory SafetyGuard, rate limiting, payload guards, and server barge-in."""

import asyncio
import threading
import time

from cryptography.fernet import Fernet

from src.emotion.fusion import EmotionFusion
from src.emotion.text_classifier import TextEmotionClassifier
from src.emotion.types import EmotionPrediction
from src.response.safety import SafetyGuard
from src.server.security import (
    SlidingWindowRateLimiter,
    validate_audio_b64_payload,
    validate_text_payload,
)
from src.server.session_store import TurnControlRegistry


def test_text_emotion_classifier_handles_negation_phrases_and_masked_distress():
    clf = TextEmotionClassifier()

    neg_happy = clf.predict("I am not happy at all today")
    assert neg_happy.emotion != "happy"

    masked = clf.predict("I'm fine, just exhausted and barely holding on")
    assert masked.emotion == "sad"

    anx = clf.predict("My heart is racing and I feel completely overwhelmed")
    assert anx.emotion == "anxious"

    calm = clf.predict("I am feeling grounded and at peace right now")
    assert calm.emotion == "calm"


def test_emotion_fusion_uses_negation_aware_text_classifier():
    fusion = EmotionFusion()
    neutral_audio = EmotionPrediction(
        emotion="neutral",
        confidence=0.4,
        probabilities={"neutral": 0.4},
        features_used=0,
    )
    fused = fusion.fuse(neutral_audio, "I am not happy and feel overwhelmed", asr_confidence=0.9)
    assert fused.emotion in {"anxious", "sad"}
    assert fused.emotion != "happy"


def test_safety_guard_tracks_escalating_distress_trajectory():
    guard = SafetyGuard()
    r1 = guard.assess("I feel hopeless", session_id="traj1")
    r2 = guard.assess("Everything feels hopeless", session_id="traj1")
    r3 = guard.assess("Nothing matters and I feel hopeless", session_id="traj1")

    assert r1.repeated is False and r1.escalating_trajectory is False
    assert r2.repeated is True and r2.escalating_trajectory is False
    assert r3.repeated is True and r3.escalating_trajectory is True
    assert "several messages" in (r3.support_note or "").lower()
    assert guard.get_session_trajectory("traj1")["distress"] == 3


def test_rate_limiter_and_payload_validation():
    limiter = SlidingWindowRateLimiter(max_per_minute=2, enabled=True, window_seconds=60.0)
    assert limiter.allow("u1", now=100.0) is True
    assert limiter.allow("u1", now=101.0) is True
    assert limiter.allow("u1", now=102.0) is False
    assert limiter.allow("u2", now=102.0) is True
    assert limiter.allow("u1", now=161.0) is True

    assert validate_text_payload("hello")[0] is True
    assert validate_text_payload("   ")[0] is False
    assert validate_text_payload("x" * 5000)[0] is False

    assert validate_audio_b64_payload("abc")[0] is True
    assert validate_audio_b64_payload("a" * 9_000_000)[0] is False


def test_turn_control_registry_and_ws_barge_in_cancels_in_flight_turn(monkeypatch, tmp_path):
    from tests.test_fixes_regression import _load_web_app

    web_app = _load_web_app(monkeypatch, tmp_path)
    sent = []

    class SlowStreamingGen:
        def stream_response_events(self, ctx):
            yield {"type": "token", "delta": "First part."}
            yield {"type": "sentence", "text": "First part.", "pause_ms": 0}
            yield {"type": "token", "delta": "Second part that should be cancelled."}
            yield {"type": "sentence", "text": "Second part that should be cancelled.", "pause_ms": 0}
            yield {
                "type": "final",
                "response": type(
                    "Resp",
                    (),
                    {
                        "text": "First part. Second part that should be cancelled.",
                        "empathy_style": "supportive",
                        "confidence": 0.9,
                        "interaction_mode": "listen",
                        "grounding": None,
                        "safety_tier": "none",
                        "crisis_resources": None,
                        "clinic_profile": "companion",
                        "care_mode": False,
                        "llm_online": False,
                    },
                )(),
            }

    async def fake_send(client_id, msg):
        sent.append(msg)
        if msg.get("type") == "response_chunk":
            await asyncio.sleep(0.08)

    monkeypatch.setattr(web_app, "response_generator", SlowStreamingGen())
    monkeypatch.setattr(web_app.manager, "send_message", fake_send)

    async def run_barge_in_flow():
        turn_task = asyncio.create_task(
            web_app.handle_text_input("c_barge", {"text": "Talk to me", "stream": True})
        )
        await asyncio.sleep(0.02)
        await web_app.handle_barge_in("c_barge")
        await turn_task

    asyncio.run(run_barge_in_flow())

    assert any(m.get("type") == "barge_in_ack" and m.get("cancelled") is True for m in sent)
    assert not any(m.get("type") == "response" for m in sent)
    assert not any("Second part" in (m.get("delta") or "") for m in sent)


def test_turn_control_registry_unit():
    reg = TurnControlRegistry()
    ev1 = reg.begin_turn("c1")
    assert ev1.is_set() is False
    ev2 = reg.begin_turn("c1")
    assert ev1.is_set() is True
    assert ev2.is_set() is False
    assert reg.cancel_turn("c1") is True
    assert ev2.is_set() is True


def test_security_redacts_logs_blocks_traversal_and_enforces_headers(monkeypatch, tmp_path):
    import logging
    from fastapi.testclient import TestClient
    import app as web_app
    from src.memory.conversation import ConversationMemory
    from src.memory.vector import VectorMemory
    from src.speech.synthesis import PiperTTSProvider
    from src.utils.tracing import log_event

    # 1. Structured event logs never leak raw transcript text
    captured = []

    class CapHandler(logging.Handler):
        def emit(self, record):
            captured.append(record.getMessage())

    test_logger = logging.getLogger("tunda.security.audit")
    test_logger.setLevel(logging.INFO)
    h = CapHandler()
    test_logger.addHandler(h)
    try:
        log_event(test_logger, "web_text_received", "trace123", client_id="c1", text="super-private-secret-771")
    finally:
        test_logger.removeHandler(h)

    assert len(captured) == 1
    assert "super-private-secret-771" not in captured[0]
    assert "text_chars" in captured[0]

    # 2. Piper voice resolution blocks path traversal outside models/piper_voices
    tts = PiperTTSProvider()
    tts.voices_path = tmp_path / "piper_voices"
    tts.voices_path.mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "outside.onnx"
    outside.write_bytes(b"fake")
    assert tts._resolve_piper_model_path(str(outside)) is None
    assert tts._resolve_piper_model_path("../outside.onnx") is None

    # 3. VectorMemory.lock() clears pending items and returns nothing while locked
    vm = VectorMemory.__new__(VectorMemory)
    vm.enabled = True
    vm.collection = object()
    vm.pending = [("secret", {}, "id1")]
    vm.pending_lock = threading.Lock()
    vm.encrypt_enabled = True
    vm._fernet = Fernet(Fernet.generate_key())
    vm._locked = False
    vm.lock()
    assert vm.is_locked() is True
    assert vm.pending == []
    assert vm.retrieve_relevant("secret") == []

    # 4. Security headers, clinician opt-in gate, and vault rate-limiting on HTTP endpoints
    mem = ConversationMemory(conversation_file=str(tmp_path / "sec_conv.json"))
    mem.start_new_session("s_sec")
    mem.set_persist_consent(True)
    mem.add_remembered_fact("Private note", category="note")
    monkeypatch.setattr(web_app, "conversation_memory", mem)
    monkeypatch.setattr(web_app, "client_memories", {})
    monkeypatch.setattr(web_app, "init_components", lambda *a, **kw: None)
    web_app.vault_rate_limiter._hits.clear()

    with TestClient(web_app.app) as client:
        r_health = client.get("/health")
        assert r_health.headers.get("X-Content-Type-Options") == "nosniff"
        assert r_health.headers.get("X-Frame-Options") == "DENY"
        assert r_health.headers.get("Referrer-Policy") == "no-referrer"

        # Clinician export must return empty/disabled unless user opted in
        r_exp = client.get("/api/clinician/export")
        assert r_exp.status_code == 200
        assert r_exp.json()["enabled"] is False
        assert r_exp.json()["approved_facts"] == []

        # Lock vault and hit brute-force rate limit (> 8 attempts/min)
        mem.unlock_with_passphrase("initial-secret")
        mem.lock_vault()
        statuses = [
            client.post("/api/memory/vault/unlock", json={"passphrase": f"guess-{i}"}).status_code
            for i in range(10)
        ]
        assert 429 in statuses
