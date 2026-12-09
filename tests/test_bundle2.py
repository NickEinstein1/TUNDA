"""Tests for Bundle 2: Passphrase Vault, Closed-Loop Grounding, Clinician Export & VAD Affect."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
from fastapi.testclient import TestClient

import app as web_app
from src.emotion.dl_detector import DeepLearningEmotionDetector
from src.emotion.fusion import EmotionFusion
from src.emotion.text_classifier import TextEmotionClassifier
from src.memory.conversation import ConversationMemory
from src.memory.crypto import is_encrypted_envelope
from src.response.grounding import select_grounding


def test_passphrase_vault_lock_unlock_and_wrong_passphrase_rejected(tmp_path):
    convo_file = tmp_path / "conversations.json"
    mem = ConversationMemory(conversation_file=str(convo_file))
    mem.start_new_session("s_vault")
    mem.set_persist_consent(True)
    mem.add_remembered_fact("Prefer quiet mornings", category="preference")

    # Re-key vault with user passphrase in memory
    unlocked = mem.unlock_with_passphrase("warm-tea-quiet-room")
    assert unlocked["unlocked"] is True
    assert unlocked["passphrase_protected"] is True
    assert is_encrypted_envelope(convo_file)

    # Locking clears decrypted in-memory state and cipher while preserving ciphertext on disk
    locked = mem.lock_vault()
    assert locked["locked"] is True
    assert mem.get_all_sessions() == []
    assert convo_file.exists()

    # Wrong passphrase fails cleanly without wiping ciphertext
    bad = mem.unlock_with_passphrase("wrong-guess")
    assert bad["unlocked"] is False
    assert bad["error"] == "invalid_passphrase"
    assert mem.lock_vault()["locked"] is True

    # Correct passphrase restores encrypted memory
    ok = mem.unlock_with_passphrase("warm-tea-quiet-room")
    assert ok["unlocked"] is True
    sessions = mem.get_all_sessions()
    assert len(sessions) == 1
    assert any("Prefer quiet mornings" in f["text"] for f in sessions[0].remembered_facts)


def test_closed_loop_grounding_feedback_adapts_future_selection(tmp_path):
    convo_file = tmp_path / "conv_grounding.json"
    mem = ConversationMemory(conversation_file=str(convo_file))
    mem.start_new_session("s_ground")

    # Mark box breathing unhelpful, 54321 helpful
    mem.record_grounding_feedback("box", helpful=False, title="Box breathing")
    res = mem.record_grounding_feedback("54321", helpful=True, title="5-4-3-2-1 senses")
    assert res["saved"] is True
    assert res["preferred_grounding_tool"] == "54321"
    assert any("5-4-3-2-1 senses" in f["text"] for f in res["facts"])

    prefs = mem.get_user_preferences()
    script = select_grounding(
        "My heart is racing and I feel panicked",
        emotion="anxious",
        interaction_mode="coach",
        preferred_tool=prefs.get("preferred_grounding_tool"),
        avoid_tools=prefs.get("avoid_grounding_tools"),
    )
    assert script is not None
    assert script.script_id == "54321"


def test_clinician_export_never_contains_raw_transcripts(tmp_path):
    secret_phrase = "verbatim secret transcript zebra-9182"
    convo_file = tmp_path / "conv_export.json"
    mem = ConversationMemory(conversation_file=str(convo_file))
    mem.start_new_session("s_exp")
    mem.set_persist_consent(True)
    mem.set_clinician_share(True)
    mem.add_conversation_turn(
        user_text=f"Work panic attack made me say {secret_phrase}",
        user_emotion="anxious",
        user_confidence=0.88,
        assistant_response="Let's slow down together.",
        empathy_style="supportive",
        response_confidence=0.9,
    )
    mem.record_safety_flag("elevated")
    mem.record_grounding_feedback("box", helpful=True, title="Box breathing")
    mem.add_remembered_fact("Wants gentle evening check-ins", category="preference")

    export = mem.clinician_export()
    assert export["includes_transcripts"] is False
    assert export["enabled"] is True
    assert export["session_count"] >= 1
    assert export["helpful_tools"][0]["tool_id"] == "box"
    assert any(f["text"] == "Wants gentle evening check-ins" for f in export["approved_facts"])

    serialized = json.dumps(export)
    assert secret_phrase not in serialized


def test_vault_and_clinician_export_http_endpoints(tmp_path, monkeypatch):
    mem = ConversationMemory(conversation_file=str(tmp_path / "web_vault.json"))
    mem.start_new_session("s_http")
    mem.set_persist_consent(True)
    mem.set_clinician_share(True)
    mem.add_remembered_fact("Box breathing works fast", category="tool")

    monkeypatch.setattr(web_app, "conversation_memory", mem)
    monkeypatch.setattr(web_app, "client_memories", {})
    monkeypatch.setattr(web_app, "init_components", lambda *a, **kw: None)

    with TestClient(web_app.app) as client:
        st = client.get("/api/memory/vault/status")
        assert st.status_code == 200
        assert st.json()["locked"] is False

        u = client.post("/api/memory/vault/unlock", json={"passphrase": "calm-horizon-key"})
        assert u.status_code == 200
        assert u.json()["passphrase_protected"] is True

        lck = client.post("/api/memory/vault/lock")
        assert lck.status_code == 200
        assert lck.json()["locked"] is True

        bad = client.post("/api/memory/vault/unlock", json={"passphrase": "bad-guess"})
        assert bad.status_code == 401

        good = client.post("/api/memory/vault/unlock", json={"passphrase": "calm-horizon-key"})
        assert good.status_code == 200
        assert good.json()["locked"] is False

        exp = client.get("/api/clinician/export")
        assert exp.status_code == 200
        body = exp.json()
        assert body["includes_transcripts"] is False
        assert len(body["approved_facts"]) >= 1


def test_continuous_vad_and_paralinguistic_affect_offline(monkeypatch):
    clf = TextEmotionClassifier()
    anxious = clf.predict("I am having a panic attack and cannot breathe")
    calm = clf.predict("I feel grounded and peaceful right now")
    assert anxious.valence < -0.3
    assert anxious.arousal > calm.arousal
    assert calm.valence > 0.3

    # Test acoustic prosody fallback without network download
    monkeypatch.setattr(DeepLearningEmotionDetector, "_load_model", lambda self: None)
    dl = DeepLearningEmotionDetector()
    t = np.linspace(0.0, 0.8, 12800, endpoint=False, dtype=np.float32)
    quiet_paused = np.concatenate([
        0.015 * np.sin(2.0 * np.pi * 220.0 * t[:4000]),
        np.zeros(8800, dtype=np.float32),
    ])
    pred_audio = dl.predict_emotion(quiet_paused)
    assert pred_audio.cues is not None
    assert pred_audio.cues["quiet_voice"] == 1.0
    assert pred_audio.emotion == "sad"

    fusion = EmotionFusion()
    fused = fusion.fuse(pred_audio, "I feel calm and safe now", asr_confidence=0.9)
    assert fused.valence > 0.1
    assert fused.cues is not None
