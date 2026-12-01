"""Regression tests for critical bug fixes across memory, safety, TTS, templates, and web session isolation."""

import base64
import asyncio
import numpy as np
from cryptography.fernet import Fernet

from src.emotion.types import EmotionPrediction
from src.memory.conversation import ConversationMemory
from src.memory.vector import VectorMemory
from src.response.empathy import EmpathyPatterns
from src.response.generator import EmpathicResponseGenerator, ResponseContext
from src.response.safety import SafetyGuard
from src.speech.stream import float_to_wav_bytes
from src.speech.synthesis import TextToSpeechPipeline


class _FakeCollection:
    def __init__(self):
        self.items = []

    def add(self, documents, metadatas, ids):
        for doc, meta, mid in zip(documents, metadatas, ids):
            self.items.append((mid, doc, meta))

    def count(self):
        return len(self.items)

    def get(self, include=None):
        return {
            "ids": [item[0] for item in self.items],
            "documents": [item[1] for item in self.items],
            "metadatas": [item[2] for item in self.items],
        }

    def delete(self, ids):
        drop = set(ids)
        self.items = [item for item in self.items if item[0] not in drop]

    def query(self, query_texts, n_results=3):
        matches = self.items[:n_results]
        return {
            "documents": [[item[1] for item in matches]],
            "metadatas": [[item[2] for item in matches]],
            "distances": [[0.1 for _ in matches]],
        }


def test_vector_memory_retrieve_and_prune():
    vm = VectorMemory.__new__(VectorMemory)
    vm.enabled = True
    vm.client = None
    vm.embedding_fn = None
    vm._fernet = None
    vm.collection = _FakeCollection()
    vm.pending = []
    vm.pending_lock = __import__("threading").Lock()
    vm.batch_embeddings = False
    vm.batch_size = 8
    vm.batch_flush_seconds = 1.5
    vm.max_items = 2
    vm.prune_to = 1
    vm.prune_strategy = "global"
    vm.importance_threshold = 0.0

    vm.add_memory("First short note", {"emotion": "neutral"})
    vm.add_memory("My name is Sam and I feel anxious about tomorrow", {"emotion": "anxious"})
    vm.add_memory("Third memory to trigger pruning cleanly", {"emotion": "sad"})

    assert vm.collection.count() == 1
    results = vm.retrieve_relevant("anxious", limit=2)
    assert isinstance(results, list)
    assert len(results) == 1
    assert "text" in results[0]


def test_vector_memory_encrypts_and_wipes(tmp_path):
    vm = VectorMemory.__new__(VectorMemory)
    vm.enabled = True
    vm.client = None
    vm.embedding_fn = None
    vm.collection = _FakeCollection()
    vm.pending = []
    vm.pending_lock = __import__("threading").Lock()
    vm.batch_embeddings = False
    vm.batch_size = 8
    vm.batch_flush_seconds = 1.5
    vm.max_items = 100
    vm.prune_to = 80
    vm.prune_strategy = "global"
    vm.importance_threshold = 0.0
    vm._fernet = Fernet(Fernet.generate_key())

    vm.add_memory("My secret worry about next week", {"emotion": "anxious"})
    raw_doc = vm.collection.items[0][1]
    assert raw_doc == "[encrypted]"
    assert "enc_text" in vm.collection.items[0][2]

    results = vm.retrieve_relevant("worry", limit=1)
    assert results[0]["text"] == "My secret worry about next week"
    assert "enc_text" not in results[0]["metadata"]

    vm.clear()
    assert vm.collection.count() == 0


def test_client_memory_views_isolate_sessions_with_shared_store(tmp_path):
    key = Fernet.generate_key()
    root = ConversationMemory(
        conversation_file=str(tmp_path / "conversations.json"),
        memory_key=key,
    )
    client_a = root.new_client_view()
    client_b = root.new_client_view()

    client_a.start_new_session("web_a")
    client_b.start_new_session("web_b")

    client_a.add_conversation_turn(
        user_text="Hi, my name is Alice",
        user_emotion="happy",
        user_confidence=0.9,
        assistant_response="Hi Alice!",
        empathy_style="supportive",
        response_confidence=0.8,
    )
    client_b.add_conversation_turn(
        user_text="Hi, my name is Bob",
        user_emotion="sad",
        user_confidence=0.9,
        assistant_response="Hi Bob.",
        empathy_style="supportive",
        response_confidence=0.8,
    )

    assert client_a.get_user_name() == "Alice"
    assert client_b.get_user_name() == "Bob"
    assert len(client_a.current_session.turns) == 1
    assert len(client_b.current_session.turns) == 1

    client_a.set_persist_consent(True)
    client_b.set_persist_consent(True)

    stored_ids = {s.session_id for s in root.get_all_sessions()}
    assert stored_ids == {"web_a", "web_b"}


def test_safety_guard_region_does_not_mutate_shared_instance():
    guard = SafetyGuard()
    guard.region = "US"

    uk_res = guard.assess("I want to kill myself", session_id="uk_req", region="UK")
    us_res = guard.assess("I want to kill myself", session_id="us_req")

    assert guard.region == "US"
    assert uk_res.resources["emergency"] == "999"
    assert us_res.resources["emergency"] == "911"


def test_safety_guard_negated_suicidal_not_flagged_but_want_to_die_is():
    guard = SafetyGuard()
    safe_res = guard.assess("I'm not suicidal, I'm just stressed about exams.", session_id="neg1")
    crisis_res = guard.assess("I'm not suicidal, I just want to die.", session_id="neg2")

    assert safe_res.is_crisis is False
    assert crisis_res.is_crisis is True
    assert crisis_res.tier == "self_harm"


def test_empathy_templates_have_no_unformatted_placeholders_or_easter_eggs():
    patterns = EmpathyPatterns()
    for emotion, styles in patterns.patterns.items():
        for style, pattern in styles.items():
            for tmpl in pattern.templates:
                assert "{content}" not in tmpl, f"{emotion}/{style} has unformatted {{content}}"

    gen = EmpathicResponseGenerator()
    for text in [
        "My name is Sam",
        "I am hungry",
        "I am tired after working on tunda",
    ]:
        ctx = ResponseContext(
            user_text=text,
            emotion="neutral",
            confidence=0.8,
            conversation_history=[],
            empathy_style="supportive",
            user_preferences={"user_name": "Sam"},
        )
        reply = gen._generate_template_response(ctx, patterns.get_pattern("neutral", "supportive"))
        assert "apple a day" not in reply.lower()
        assert "syncronised" not in reply.lower()
        assert "taken any meal" not in reply.lower()


def test_tts_prepare_text_preserves_contractions():
    tts = TextToSpeechPipeline.__new__(TextToSpeechPipeline)
    cleaned = tts._prepare_text_for_synthesis('"I\'m here and I don\'t want to rush you."')
    assert "I'm" in cleaned
    assert "don't" in cleaned


def _load_web_app(monkeypatch, tmp_path):
    import importlib
    import sys
    import src.speech.recognition as rec_mod
    import src.emotion.detector as det_mod
    import src.response.generator as gen_mod
    import src.speech.synthesis as syn_mod
    import src.memory.conversation as mem_mod
    import src.memory.vector as vec_mod
    from src.utils.config import config

    class _NoopComponent:
        def __init__(self, *args, **kwargs):
            pass

        def warm_up(self):
            pass

        def is_available(self):
            return False

        def is_llm_available(self):
            return False

        def retrieve_relevant(self, *args, **kwargs):
            return []

        def add_memory(self, *args, **kwargs):
            pass

        def clear(self):
            pass

    monkeypatch.setattr(config.performance, "prewarm_models", False)
    monkeypatch.setattr(rec_mod, "SpeechRecognitionPipeline", _NoopComponent)
    monkeypatch.setattr(det_mod, "EmotionDetector", _NoopComponent)
    monkeypatch.setattr(gen_mod, "EmpathicResponseGenerator", _NoopComponent)
    monkeypatch.setattr(syn_mod, "TextToSpeechPipeline", _NoopComponent)
    monkeypatch.setattr(vec_mod, "VectorMemory", _NoopComponent)
    orig_cm = mem_mod.ConversationMemory
    monkeypatch.setattr(
        mem_mod,
        "ConversationMemory",
        lambda *a, **kw: orig_cm(
            conversation_file=str(tmp_path / "web_conversations.json"),
            memory_key=Fernet.generate_key(),
        ),
    )
    sys.modules.pop("app", None)
    mod = importlib.import_module("app")
    mod.init_components()
    return mod


def test_web_audio_input_forwards_clinic_profile_and_uses_audio_emotion(monkeypatch, tmp_path):
    web_app = _load_web_app(monkeypatch, tmp_path)

    captured = {}

    class FakeSTT:
        def transcribe(self, audio):
            return type(
                "Res",
                (),
                {"text": "I feel okay", "confidence": 0.9, "language": "en", "processing_time": 0.01},
            )()

    class FakeEmotionDetector:
        def predict_emotion(self, audio):
            return EmotionPrediction(
                emotion="sad",
                confidence=0.88,
                probabilities={"sad": 0.88},
                features_used=1,
            )

    async def fake_send(client_id, msg):
        pass

    async def fake_handle_text(client_id, msg):
        captured["client_id"] = client_id
        captured["msg"] = msg

    monkeypatch.setattr(web_app, "speech_recognizer", FakeSTT())
    monkeypatch.setattr(web_app, "emotion_detector", FakeEmotionDetector())
    monkeypatch.setattr(web_app.manager, "send_message", fake_send)
    monkeypatch.setattr(web_app, "handle_text_input", fake_handle_text)

    tone = (0.2 * np.sin(np.linspace(0, 16 * np.pi, 1600))).astype(np.float32)
    b64 = base64.b64encode(float_to_wav_bytes(tone, 16000)).decode("ascii")

    asyncio.run(
        web_app.handle_audio_input(
            "c123",
            {
                "type": "audio_input",
                "audio_b64": b64,
                "clinic_profile": "between_sessions",
                "response_mode": "listen",
                "region": "UK",
            },
        )
    )

    assert captured["msg"]["clinic_profile"] == "between_sessions"
    assert captured["msg"]["response_mode"] == "listen"
    assert captured["msg"]["region"] == "UK"
    assert isinstance(captured["msg"]["audio_prediction"], EmotionPrediction)
    assert captured["msg"]["audio_prediction"].emotion == "sad"


def test_web_concurrent_clients_do_not_mix_sessions(monkeypatch, tmp_path):
    web_app = _load_web_app(monkeypatch, tmp_path)
    sent = []

    class FakeGenerator:
        def generate_response(self, ctx):
            return type(
                "Resp",
                (),
                {
                    "text": f"Hi {ctx.user_preferences.get('user_name', 'friend')}",
                    "empathy_style": "supportive",
                    "confidence": 0.8,
                    "interaction_mode": "listen",
                    "grounding": None,
                    "safety_tier": "none",
                    "crisis_resources": None,
                    "clinic_profile": "companion",
                    "care_mode": False,
                    "llm_online": False,
                },
            )()

    async def fake_send(client_id, msg):
        sent.append((client_id, msg))

    monkeypatch.setattr(web_app, "response_generator", FakeGenerator())
    monkeypatch.setattr(web_app.manager, "send_message", fake_send)

    asyncio.run(web_app.handle_text_input("client_1", {"text": "Hi, my name is Alice"}))
    asyncio.run(web_app.handle_text_input("client_2", {"text": "Hello, my name is Bob"}))

    responses = {cid: msg for cid, msg in sent if msg.get("type") == "response"}
    assert responses["client_1"]["user_name"] == "Alice"
    assert responses["client_2"]["user_name"] == "Bob"
    assert web_app.get_client_memory("client_1").get_user_name() == "Alice"
    assert web_app.get_client_memory("client_2").get_user_name() == "Bob"


def test_web_vector_memory_respects_consent_and_wipe(monkeypatch, tmp_path):
    web_app = _load_web_app(monkeypatch, tmp_path)
    added = []
    cleared = []

    class FakeVector:
        def retrieve_relevant(self, query, limit=3, where=None):
            return [{"text": "User mentioned feeling calm on walks", "metadata": where or {}}]

        def add_memory(self, text, metadata=None):
            added.append((text, metadata))

        def clear(self):
            cleared.append(True)

    seen_memories = []

    class FakeGen:
        def generate_response(self, ctx):
            seen_memories.append(ctx.relevant_memories)
            return type(
                "Resp",
                (),
                {
                    "text": "I'm glad you shared that.",
                    "empathy_style": "supportive",
                    "confidence": 0.8,
                    "interaction_mode": "listen",
                    "grounding": None,
                    "safety_tier": "none",
                    "crisis_resources": None,
                    "clinic_profile": "companion",
                    "care_mode": False,
                    "llm_online": False,
                },
            )()

    async def fake_send(client_id, msg):
        pass

    monkeypatch.setattr(web_app, "vector_memory", FakeVector())
    monkeypatch.setattr(web_app, "response_generator", FakeGen())
    monkeypatch.setattr(web_app.manager, "send_message", fake_send)

    # Without consent: should not retrieve or add to vector memory
    asyncio.run(web_app.handle_text_input("c_priv", {"text": "Hello"}))
    assert seen_memories[-1] == []
    assert added == []

    # Grant consent: should retrieve and add
    asyncio.run(web_app.handle_memory_consent("c_priv", {"persist": True}))
    asyncio.run(web_app.handle_text_input("c_priv", {"text": "Going for a walk"}))
    assert len(seen_memories[-1]) == 1
    assert seen_memories[-1][0]["metadata"]["session_id"] == "c_priv"
    assert len(added) == 1

    # Wipe should clear vector memory too
    asyncio.run(web_app.handle_memory_wipe("c_priv"))
    assert cleared == [True]


def test_vector_memory_scopes_by_where_filter():
    vm = VectorMemory.__new__(VectorMemory)
    vm.enabled = True
    vm.client = None
    vm.embedding_fn = None
    vm._fernet = None
    vm.collection = _FakeCollection()
    vm.pending = []
    vm.pending_lock = __import__("threading").Lock()
    vm.batch_embeddings = False
    vm.batch_size = 8
    vm.batch_flush_seconds = 1.5
    vm.max_items = 100
    vm.prune_to = 80
    vm.prune_strategy = "global"
    vm.importance_threshold = 0.0

    vm.add_memory("Session one quiet walk memory", {"emotion": "calm", "session_id": "s1"})
    vm.add_memory("Session two work stress memory", {"emotion": "anxious", "session_id": "s2"})

    s1_hits = vm.retrieve_relevant("memory", limit=5, where={"session_id": "s1"})
    assert len(s1_hits) == 1
    assert s1_hits[0]["metadata"]["session_id"] == "s1"


def test_structured_memory_facts_and_rolling_summary(tmp_path):
    key = Fernet.generate_key()
    mem = ConversationMemory(
        conversation_file=str(tmp_path / "conversations.json"),
        memory_key=key,
    )
    mem.start_new_session("s_facts")
    mem.set_persist_consent(True)

    fact = mem.add_remembered_fact("Prefer gentle, brief replies", category="preference")
    assert fact is not None
    assert len(mem.list_remembered_facts()) == 1
    assert "remembered_facts" in mem.get_user_preferences()

    for i in range(6):
        mem.add_conversation_turn(
            user_text=f"Turn {i}: work has been tiring lately",
            user_emotion="sad",
            user_confidence=0.8,
            assistant_response="I hear you.",
            empathy_style="supportive",
            response_confidence=0.8,
        )

    ctx = mem.get_conversation_context(window_size=3)
    assert ctx[0]["user"] == "(earlier in this visit)"
    assert "work" in ctx[0]["assistant"]

    reloaded = ConversationMemory(
        conversation_file=str(tmp_path / "conversations.json"),
        memory_key=key,
    )
    assert len(reloaded.get_all_sessions()[0].remembered_facts) == 1
    assert mem.remove_remembered_fact(fact["id"]) is True
    assert mem.list_remembered_facts() == []


def test_web_ws_streams_tts_chunks_and_memory_facts(monkeypatch, tmp_path):
    web_app = _load_web_app(monkeypatch, tmp_path)
    sent = []

    class FakeGen:
        def stream_response_events(self, ctx):
            yield {"type": "token", "delta": "I hear you."}
            yield {"type": "sentence", "text": "I hear you.", "pause_ms": 0}
            yield {
                "type": "final",
                "response": type(
                    "Resp",
                    (),
                    {
                        "text": "I hear you.",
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

    class FakeTTS:
        def synthesize(self, text, emotion=None):
            return type(
                "Synth",
                (),
                {
                    "audio": np.ones(160, dtype=np.float32) * 0.1,
                    "sample_rate": 16000,
                    "voice_used": "fake",
                    "success": True,
                },
            )()

    async def fake_send(client_id, msg):
        sent.append(msg)

    monkeypatch.setattr(web_app, "response_generator", FakeGen())
    monkeypatch.setattr(web_app, "tts_pipeline", FakeTTS())
    monkeypatch.setattr(web_app.manager, "send_message", fake_send)

    asyncio.run(web_app.handle_add_memory_fact("c_ws", {"text": "Box breathing helps", "category": "tool"}))
    asyncio.run(web_app.handle_text_input("c_ws", {"text": "Hi", "stream": True, "stream_tts": True}))

    types = [m["type"] for m in sent]
    assert "memory_facts" in types
    assert "response_chunk" in types
    assert "tts_chunk" in types
    final_msg = next(m for m in sent if m["type"] == "response")
    assert final_msg["streamed"] is True
    assert final_msg["tts_streamed"] is True
    assert isinstance(final_msg["latency_ms"], float)
    assert len(final_msg["facts"]) == 1
