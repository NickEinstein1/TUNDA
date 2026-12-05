"""End-to-end synchronous HTTP + WebSocket correlated pipeline smoke test."""

import base64
import json
import numpy as np
from fastapi.testclient import TestClient

from src.emotion.types import EmotionPrediction
from src.response.generator import EmpathicResponseGenerator
from src.speech.stream import float_to_wav_bytes
from tests.test_fixes_regression import _load_web_app


def test_e2e_http_and_ws_correlated_flow(monkeypatch, tmp_path):
    web_app = _load_web_app(monkeypatch, tmp_path)

    class StubSTT:
        def transcribe(self, audio):
            return type(
                "STTRes",
                (),
                {"text": "I feel anxious about tomorrow", "confidence": 0.92, "language": "en", "processing_time": 0.02},
            )()

        def health_check(self):
            return {"available": True, "engine": "StubSTT"}

    class StubEmotion:
        def predict_emotion(self, audio):
            return EmotionPrediction(
                emotion="anxious",
                confidence=0.84,
                probabilities={"anxious": 0.84, "neutral": 0.16},
                features_used=4,
            )

    class StubTTS:
        def is_available(self):
            return True

        def health_check(self):
            return {"available": True, "provider": "StubTTS"}

        def synthesize(self, text, emotion=None):
            return type(
                "TTSRes",
                (),
                {
                    "audio": np.ones(320, dtype=np.float32) * 0.1,
                    "sample_rate": 16000,
                    "voice_used": "stub",
                    "success": True,
                },
            )()

        def iter_stream_events(self, text, emotion=None, steps=None):
            items = steps or [{"text": text, "pause_ms": 0}]
            for i, item in enumerate(items):
                yield {
                    "index": i,
                    "first": i == 0,
                    "text": item["text"],
                    "pause_ms": int(item.get("pause_ms") or 0),
                    "elapsed_ms": 5.0,
                    "success": True,
                    "sample_rate": 16000,
                    "voice": "stub",
                    "audio_b64": base64.b64encode(float_to_wav_bytes(np.ones(160, dtype=np.float32) * 0.1, 16000)).decode("ascii"),
                }

    real_gen = EmpathicResponseGenerator()
    real_gen.llm_provider = None

    monkeypatch.setattr(web_app, "speech_recognizer", StubSTT())
    monkeypatch.setattr(web_app, "emotion_detector", StubEmotion())
    monkeypatch.setattr(web_app, "tts_pipeline", StubTTS())
    monkeypatch.setattr(web_app, "response_generator", real_gen)

    # Prevent TestClient lifespan from overwriting our monkeypatched globals
    monkeypatch.setattr(web_app, "init_components", lambda: None)

    with TestClient(web_app.app) as client:
        # 1. HTTP Health, Landing, App HTML, Clinic, Regions, Performance
        assert client.get("/health").json()["status"] == "healthy"
        assert client.get("/").status_code == 200
        assert client.get("/app").status_code == 200
        assert client.get("/api/status").json()["components"]["speech_recognition"] is True
        assert client.get("/api/clinic/status").json()["profile"] == "companion"
        assert len(client.get("/api/crisis-regions").json()["regions"]) >= 7
        assert "latency" in client.get("/api/performance").json()

        # 2. HTTP /api/stt & /api/tts/stream with grounding steps
        tone = (0.2 * np.sin(np.linspace(0, 16 * np.pi, 1600))).astype(np.float32)
        wav_b64 = base64.b64encode(float_to_wav_bytes(tone, 16000)).decode("ascii")
        stt_res = client.post("/api/stt", json={"audio_b64": wav_b64})
        assert stt_res.status_code == 200
        assert "anxious" in stt_res.json()["text"]

        tts_res = client.post(
            "/api/tts/stream",
            json={"text": "", "emotion": "anxious", "steps": [{"text": "Breathe in.", "pause_ms": 2500}]},
        )
        assert tts_res.status_code == 200
        ndjson_lines = [json.loads(line) for line in tts_res.text.strip().splitlines()]
        assert ndjson_lines[0]["pause_ms"] == 2500

        # 3. Correlated WebSocket flow: session -> fact -> text_input -> audio_input -> consent -> recap -> clinician -> wipe
        with client.websocket_connect("/ws/e2e_client") as ws:
            started = ws.receive_json()
            assert started["type"] == "session_started"

            ws.send_json({"type": "add_memory_fact", "text": "Box breathing helps", "category": "tool"})
            facts_msg = ws.receive_json()
            assert facts_msg["type"] == "memory_facts"
            assert len(facts_msg["facts"]) == 1

            # Correlated text_input turn
            ws.send_json({"type": "text_input", "text": "I feel sad today", "stream": True, "stream_tts": True, "trace_id": "trace-text-1"})
            turn_events = []
            while True:
                ev = ws.receive_json()
                turn_events.append(ev)
                if ev["type"] == "response":
                    break
            assert all(e.get("trace_id") == "trace-text-1" for e in turn_events)
            types = [e["type"] for e in turn_events]
            assert "processing" in types
            assert "response_chunk" in types
            assert "tts_chunk" in types
            assert turn_events[-1]["tts_streamed"] is True

            # Correlated audio_input turn (grounding request)
            ws.send_json({
                "type": "audio_input",
                "audio_b64": wav_b64,
                "transcript": "Guide me through a box breath",
                "stream": True,
                "stream_tts": True,
                "trace_id": "trace-audio-2",
            })
            audio_events = []
            while True:
                ev = ws.receive_json()
                audio_events.append(ev)
                if ev["type"] == "response":
                    break
            assert all(e.get("trace_id") == "trace-audio-2" for e in audio_events)
            assert audio_events[-1]["grounding"]["id"] == "box"
            assert any(e["type"] == "tts_chunk" and e["pause_ms"] >= 500 for e in audio_events)

            # Consent -> encrypted store + recap + clinician trends -> wipe
            ws.send_json({"type": "memory_consent", "persist": True})
            consent_ack = ws.receive_json()
            assert consent_ack["persist_consent"] is True
            assert consent_ack["encrypted"] is True

            ws.send_json({"type": "clinician_share", "enabled": True})
            share_ack = ws.receive_json()
            assert share_ack["clinician_share"] is True
            trends = ws.receive_json() if False else None
            ws.send_json({"type": "get_clinician_trends"})
            trends_msg = ws.receive_json()
            assert trends_msg["type"] == "clinician_trends"
            assert trends_msg["includes_transcripts"] is False
            assert trends_msg["session_count"] >= 1

            ws.send_json({"type": "barge_in"})
            barge_ack = ws.receive_json()
            assert barge_ack["type"] == "barge_in_ack"

            ws.send_json({"type": "memory_wipe"})
            wiped = ws.receive_json()
            assert wiped["type"] == "memory_wiped"
