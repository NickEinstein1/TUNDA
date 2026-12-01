#!/usr/bin/env python3
"""
Web interface for the Empathic Voice Companion.
"""

import sys
import logging
import time
from pathlib import Path
import json
import asyncio
import threading
from contextlib import asynccontextmanager
from typing import Dict, Any, Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
import uvicorn
import base64
import io

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.utils.config import config
from src.utils.performance import latency_manager, get_gpu_stats
from src.utils.tracing import new_trace_id, log_event
from src.emotion.fusion import EmotionFusion
from src.emotion.types import EmotionPrediction
from src.speech.recognition import SpeechRecognitionPipeline
from src.emotion.detector import EmotionDetector
from src.response.generator import EmpathicResponseGenerator, ResponseContext
from src.speech.synthesis import TextToSpeechPipeline
from src.speech.voice import speech_settings_for
from src.speech.stream import float_to_wav_bytes, wav_bytes_to_float
from src.memory.conversation import ConversationMemory
from src.memory.vector import VectorMemory

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

speech_recognizer = None
emotion_detector = None
response_generator = None
tts_pipeline = None
conversation_memory = None
emotion_fusion = None
vector_memory = None


def init_components() -> None:
    """Initialize speech, emotion, response, TTS, and memory pipelines."""
    global speech_recognizer, emotion_detector, response_generator
    global tts_pipeline, conversation_memory, emotion_fusion, vector_memory
    try:
        if speech_recognizer is None:
            speech_recognizer = SpeechRecognitionPipeline()
        if emotion_detector is None:
            emotion_detector = EmotionDetector()
        if response_generator is None:
            response_generator = EmpathicResponseGenerator()
        if tts_pipeline is None:
            tts_pipeline = TextToSpeechPipeline()
        if conversation_memory is None:
            conversation_memory = ConversationMemory()
        if emotion_fusion is None:
            emotion_fusion = EmotionFusion()
        if vector_memory is None:
            vector_memory = VectorMemory()
        if config.performance.prewarm_models:
            speech_recognizer.warm_up()
            emotion_detector.warm_up()
            response_generator.warm_up()
            tts_pipeline.warm_up()
        logger.info("All components initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize components: {e}")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_components()
    yield


# Create FastAPI app
app = FastAPI(title="Empathic Voice Companion", version="1.0.0", lifespan=lifespan)

# Health check endpoint for Render
@app.post("/api/tts/stream")
async def tts_stream(request: Request):
    """Stream WAV chunks; preserves grounding step pauses when provided."""
    if not tts_pipeline:
        return JSONResponse({"error": "tts_unavailable"}, status_code=503)
    body = await request.json()
    text = (body.get("text") or "").strip()
    emotion = body.get("emotion")
    steps = body.get("steps")
    if not text and not steps:
        return JSONResponse({"error": "empty_text"}, status_code=400)

    def generate():
        for event in tts_pipeline.iter_stream_events(text, emotion=emotion, steps=steps):
            yield json.dumps(event) + "\n"

    return StreamingResponse(generate(), media_type="application/x-ndjson")


@app.post("/api/stt")
async def stt_from_wav(request: Request):
    """Transcribe a 16-bit WAV body (base64) with denoise + distress prompt."""
    if not speech_recognizer:
        return JSONResponse({"error": "stt_unavailable"}, status_code=503)
    body = await request.json()
    b64 = body.get("audio_b64") or ""
    try:
        wav = base64.b64decode(b64)
        audio = wav_bytes_to_float(wav, target_rate=16000)
    except Exception as exc:
        return JSONResponse({"error": f"bad_wav: {exc}"}, status_code=400)
    result = speech_recognizer.transcribe(audio)
    return {
        "text": result.text,
        "confidence": result.confidence,
        "language": result.language,
        "processing_time": result.processing_time,
    }


@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "Tunda Voice Companion"}

# Setup templates and static files
import os

# Create directories if they don't exist
templates_dir = "web/templates"
static_dir = "web/static"

if not os.path.exists(templates_dir):
    os.makedirs(templates_dir, exist_ok=True)
    logger.info(f"Created templates directory: {templates_dir}")

if not os.path.exists(static_dir):
    os.makedirs(static_dir, exist_ok=True)
    logger.info(f"Created static directory: {static_dir}")

templates = Jinja2Templates(directory=templates_dir)
app.mount("/static", StaticFiles(directory=static_dir), name="static")


class ConnectionManager:
    """Manage WebSocket connections."""
    
    def __init__(self):
        self.active_connections: Dict[str, WebSocket] = {}
    
    async def connect(self, websocket: WebSocket, client_id: str):
        await websocket.accept()
        self.active_connections[client_id] = websocket
        logger.info(f"Client {client_id} connected")
    
    def disconnect(self, client_id: str):
        if client_id in self.active_connections:
            del self.active_connections[client_id]
            logger.info(f"Client {client_id} disconnected")
    
    async def send_message(self, client_id: str, message: dict):
        if client_id in self.active_connections:
            await self.active_connections[client_id].send_text(json.dumps(message))


manager = ConnectionManager()
client_memories: Dict[str, ConversationMemory] = {}
client_memories_lock = threading.Lock()


def get_client_memory(client_id: str, create_session: bool = True) -> Optional[ConversationMemory]:
    """Return an isolated ConversationMemory view bound to client_id."""
    if not conversation_memory:
        return None
    with client_memories_lock:
        mem = client_memories.get(client_id)
        if mem is None:
            mem = conversation_memory.new_client_view()
            client_memories[client_id] = mem
            if create_session:
                mem.start_new_session(f"web_{client_id}")
        elif create_session and mem.current_session is None:
            mem.start_new_session(f"web_{client_id}")
        return mem


def release_client_memory(client_id: str) -> None:
    with client_memories_lock:
        client_memories.pop(client_id, None)


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Landing page."""
    return templates.TemplateResponse("landing.html", {"request": request})


@app.get("/app", response_class=HTMLResponse)
async def app_home(request: Request):
    """Main chat application."""
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/api/status")
async def get_status():
    """Get system status."""
    return {
        "status": "running",
        "components": {
            "speech_recognition": speech_recognizer is not None,
            "emotion_detection": emotion_detector is not None,
            "response_generation": response_generator is not None,
            "text_to_speech": tts_pipeline is not None and tts_pipeline.is_available(),
            "conversation_memory": conversation_memory is not None
        },
        "llm_available": response_generator.is_llm_available() if response_generator else False
    }


@app.get("/api/health")
async def get_health_details():
    """Get component health details."""
    return {
        "status": "running",
        "components": {
            "speech_recognition": speech_recognizer.health_check() if speech_recognizer else {"available": False},
            "emotion_detection": {"available": emotion_detector is not None},
            "response_generation": response_generator.health_check() if response_generator else {"available": False},
            "text_to_speech": tts_pipeline.health_check() if tts_pipeline else {"available": False},
            "conversation_memory": conversation_memory is not None
        },
        "llm_available": response_generator.is_llm_available() if response_generator else False
    }


@app.get("/api/clinic/status")
async def get_clinic_status():
    from src.clinic.profiles import get_clinic_profile, list_clinic_profiles

    profile = get_clinic_profile(getattr(getattr(config, "clinic", None), "profile", "companion"))
    llm_online = response_generator.is_llm_available() if response_generator else False
    return {
        "profile": profile.profile_id,
        "label": profile.label,
        "care_mode": profile.care_mode,
        "allow_template_fallback": profile.allow_template_fallback,
        "allow_web_profile_switch": getattr(getattr(config, "clinic", None), "allow_web_profile_switch", True),
        "llm_online": llm_online,
        "care_ready": (not profile.care_mode) or llm_online,
        "profiles": list_clinic_profiles(),
        "offline_message": None if ((not profile.care_mode) or llm_online) else "Ollama is offline. Not in care mode.",
    }


@app.get("/api/recap")
async def get_recap():
    if not conversation_memory:
        return {"recap": ""}
    return {"recap": conversation_memory.shareable_recap(), "includes_transcripts": False}


@app.get("/api/clinician/trends")
async def get_clinician_trends():
    if not conversation_memory:
        return {"enabled": False, "days": [], "includes_transcripts": False}
    return conversation_memory.clinician_trend_view()


@app.post("/api/memory/wipe")
async def wipe_memory():
    if not conversation_memory:
        return {"wiped": False}
    conversation_memory.clear_all_conversations()
    if vector_memory:
        vector_memory.clear()
    return {"wiped": True, "includes_transcripts": False}


@app.get("/api/memory/status")
async def get_memory_status():
    """Consent and encryption status for stored conversations."""
    if not conversation_memory:
        return {"available": False}
    status = conversation_memory.consent_status()
    status["available"] = True
    return status


@app.get("/api/memory/facts")
async def get_memory_facts(client_id: Optional[str] = None):
    mem = client_memories.get(client_id) if client_id else conversation_memory
    if not mem:
        return {"facts": []}
    return {"facts": mem.list_remembered_facts()}


@app.post("/api/memory/facts")
async def add_memory_fact(request: Request, client_id: Optional[str] = None):
    body = await request.json()
    mem = get_client_memory(client_id) if client_id else conversation_memory
    if not mem:
        return JSONResponse({"error": "memory_unavailable"}, status_code=503)
    fact = mem.add_remembered_fact(body.get("text", ""), category=body.get("category", "note"))
    if not fact:
        return JSONResponse({"error": "empty_fact"}, status_code=400)
    return {"fact": fact, "facts": mem.list_remembered_facts()}


@app.delete("/api/memory/facts/{fact_id}")
async def delete_memory_fact(fact_id: str, client_id: Optional[str] = None):
    mem = client_memories.get(client_id) if client_id else conversation_memory
    if not mem:
        return {"deleted": False, "facts": []}
    deleted = mem.remove_remembered_fact(fact_id)
    return {"deleted": deleted, "facts": mem.list_remembered_facts()}


@app.get("/api/crisis-regions")
async def get_crisis_regions():
    """Local emergency and crisis numbers by region."""
    from src.response.safety import list_crisis_regions

    default_region = getattr(config.response_generation, "safety_region", "US")
    return {
        "default": default_region,
        "regions": list_crisis_regions(),
    }


@app.get("/api/performance")
async def get_performance():
    """Get live performance stats."""
    return {
        "latency": latency_manager.snapshot(),
        "gpu": get_gpu_stats()
    }


@app.get("/api/conversations")
async def get_conversations():
    """Get conversation history."""
    if not conversation_memory:
        return {"error": "Conversation memory not available"}
    
    sessions = conversation_memory.get_all_sessions()
    return {
        "sessions": [
            {
                "session_id": session.session_id,
                "start_time": session.start_time,
                "end_time": session.end_time,
                "turns": len(session.turns),
                "summary": session.session_summary
            }
            for session in sessions
        ]
    }


@app.get("/api/statistics")
async def get_statistics():
    """Get conversation statistics."""
    if not conversation_memory:
        return {"error": "Conversation memory not available"}
    
    stats = conversation_memory.get_session_statistics()
    return stats


@app.websocket("/ws/{client_id}")
async def websocket_endpoint(websocket: WebSocket, client_id: str):
    """WebSocket endpoint for real-time communication."""
    await manager.connect(websocket, client_id)

    client_mem = get_client_memory(client_id, create_session=False)
    if client_mem:
        session_id = client_mem.start_new_session(f"web_{client_id}")
        await manager.send_message(client_id, {
            "type": "session_started",
            "session_id": session_id,
            "memory": client_mem.consent_status(),
            "resume": client_mem.last_persisted_preview(),
            "facts": client_mem.list_remembered_facts(),
        })

    try:
        while True:
            data = await websocket.receive_text()
            message = json.loads(data)
            await handle_websocket_message(client_id, message)
    except WebSocketDisconnect:
        pass
    finally:
        manager.disconnect(client_id)
        if client_mem:
            client_mem.end_current_session()
        release_client_memory(client_id)


async def handle_websocket_message(client_id: str, message: dict):
    """Handle incoming WebSocket message."""
    message_type = message.get("type")
    
    if message_type == "text_input":
        await handle_text_input(client_id, message)
    elif message_type == "audio_input":
        await handle_audio_input(client_id, message)
    elif message_type == "get_emotion_patterns":
        await handle_get_emotion_patterns(client_id)
    elif message_type == "emotion_feedback":
        await handle_emotion_feedback(client_id, message)
    elif message_type == "response_feedback":
        await handle_response_feedback(client_id, message)
    elif message_type == "memory_consent":
        await handle_memory_consent(client_id, message)
    elif message_type == "resume_session":
        await handle_resume_session(client_id, message)
    elif message_type == "clinician_share":
        await handle_clinician_share(client_id, message)
    elif message_type == "get_recap":
        await handle_get_recap(client_id)
    elif message_type == "get_clinician_trends":
        await handle_get_clinician_trends(client_id)
    elif message_type == "memory_wipe":
        await handle_memory_wipe(client_id)
    elif message_type == "get_memory_facts":
        await handle_get_memory_facts(client_id)
    elif message_type == "add_memory_fact":
        await handle_add_memory_fact(client_id, message)
    elif message_type == "delete_memory_fact":
        await handle_delete_memory_fact(client_id, message)
    else:
        await manager.send_message(client_id, {
            "type": "error",
            "message": f"Unknown message type: {message_type}"
        })


async def handle_text_input(client_id: str, message: dict):
    """Handle text input from user."""
    try:
        user_text = message.get("text", "").strip()
        if not user_text:
            return
        trace_id = new_trace_id()
        log_event(logger, "web_text_received", trace_id, client_id=client_id, text=user_text)

        client_mem = get_client_memory(client_id)
        rm = message.get("response_mode")
        if rm in {"listen", "coach"} and client_mem:
            client_mem.set_response_mode_preference(rm)

        # Send processing status
        await manager.send_message(client_id, {
            "type": "processing",
            "stage": "emotion_detection"
        })

        audio_prediction = message.get("audio_prediction")
        asr_confidence = float(message.get("asr_confidence", 1.0))
        if isinstance(audio_prediction, EmotionPrediction):
            emotion_result = {
                "emotion": audio_prediction.emotion,
                "confidence": audio_prediction.confidence,
            }
            if emotion_fusion:
                boost = client_mem.get_fusion_text_boost() if client_mem else 0.0
                fused = emotion_fusion.fuse(
                    audio_prediction, user_text, asr_confidence, text_boost=boost
                )
                emotion_result = {"emotion": fused.emotion, "confidence": fused.confidence}
        else:
            emotion_result = detect_emotion_from_text(user_text)
            if emotion_fusion:
                text_pred = EmotionPrediction(
                    emotion=emotion_result["emotion"],
                    confidence=emotion_result["confidence"],
                    probabilities={emotion_result["emotion"]: emotion_result["confidence"]},
                    features_used=0
                )
                boost = client_mem.get_fusion_text_boost() if client_mem else 0.0
                fused = emotion_fusion.fuse(
                    text_pred, user_text, 1.0, text_boost=boost
                )
                emotion_result = {"emotion": fused.emotion, "confidence": fused.confidence}

        # Save to conversation memory first to extract name
        if client_mem:
            client_mem.add_conversation_turn(
                user_text=user_text,
                user_emotion=emotion_result["emotion"],
                user_confidence=emotion_result["confidence"],
                assistant_response="",  # Will be updated after generation
                empathy_style=config.response_generation.default_style,
                response_confidence=0.0  # Will be updated after generation
            )

        # Generate empathic response
        await manager.send_message(client_id, {
            "type": "processing",
            "stage": "response_generation"
        })

        # Get user name after potential extraction
        user_name = client_mem.get_user_name() if client_mem else None
        user_preferences = client_mem.get_user_preferences() if client_mem else {}

        # Add user name to preferences if known
        if user_name:
            user_preferences['user_name'] = user_name
        user_preferences['session_id'] = client_id
        region = (message.get("region") or "").strip().upper()
        if region:
            user_preferences["region"] = region
            if client_mem:
                client_mem.update_user_preferences({"region": region})
        clinic_profile = (message.get("clinic_profile") or "").strip()
        if clinic_profile:
            user_preferences["clinic_profile"] = clinic_profile
            if client_mem:
                client_mem.update_user_preferences({"clinic_profile": clinic_profile})

        turn_started = time.perf_counter()
        relevant_memories = []
        if vector_memory and client_mem and client_mem.may_persist():
            limit = int(getattr(config.memory, "retrieval_limit", 3))
            relevant_memories = (
                vector_memory.retrieve_relevant(
                    user_text, limit=limit, where={"session_id": client_id}
                )
                or []
            )

        response_context = ResponseContext(
            user_text=user_text,
            emotion=emotion_result["emotion"],
            confidence=emotion_result["confidence"],
            conversation_history=client_mem.get_conversation_context() if client_mem else [],
            empathy_style=config.response_generation.default_style,
            user_preferences=user_preferences,
            relevant_memories=relevant_memories,
        )

        wants_stream = bool(message.get("stream", False)) and hasattr(
            response_generator, "stream_response_events"
        )
        wants_tts_stream = (
            wants_stream
            and bool(message.get("stream_tts", False))
            and tts_pipeline is not None
        )
        empathic_response = None
        tts_idx = 0
        tts_started = time.perf_counter()
        if wants_stream:
            for event in response_generator.stream_response_events(response_context):
                ev_type = event.get("type")
                if ev_type == "token":
                    await manager.send_message(client_id, {
                        "type": "response_chunk",
                        "trace_id": trace_id,
                        "delta": event.get("delta", ""),
                        "user_text": user_text,
                        "emotion": emotion_result["emotion"],
                        "emotion_confidence": emotion_result["confidence"],
                    })
                elif ev_type == "sentence" and wants_tts_stream:
                    sentence_text = (event.get("text") or "").strip()
                    if sentence_text:
                        try:
                            synth = await asyncio.to_thread(
                                tts_pipeline.synthesize,
                                sentence_text,
                                emotion_result["emotion"],
                            )
                            if synth.success and len(synth.audio) > 0:
                                wav = float_to_wav_bytes(synth.audio, synth.sample_rate)
                                await manager.send_message(client_id, {
                                    "type": "tts_chunk",
                                    "trace_id": trace_id,
                                    "index": tts_idx,
                                    "first": tts_idx == 0,
                                    "text": sentence_text,
                                    "pause_ms": int(event.get("pause_ms") or 0),
                                    "sample_rate": synth.sample_rate,
                                    "audio_b64": base64.b64encode(wav).decode("ascii"),
                                })
                                if tts_idx == 0:
                                    latency_manager.observe(
                                        "tts_ttfa",
                                        (time.perf_counter() - tts_started) * 1000.0,
                                    )
                                tts_idx += 1
                        except Exception as exc:
                            logger.warning(f"WS TTS chunk failed: {exc}")
                elif ev_type == "final":
                    empathic_response = event["response"]
        if empathic_response is None:
            empathic_response = response_generator.generate_response(response_context)
        log_event(logger, "web_response", trace_id, response=empathic_response.text[:200])
        total_ms = round((time.perf_counter() - turn_started) * 1000.0, 1)

        # Update the last conversation turn with the response
        if client_mem:
            client_mem.update_last_turn_response(
                assistant_response=empathic_response.text,
                empathy_style=empathic_response.empathy_style,
                response_confidence=empathic_response.confidence,
            )
            client_mem.record_safety_flag(empathic_response.safety_tier)
            if empathic_response.grounding:
                client_mem.record_tool("grounding")
            if vector_memory and client_mem.may_persist():
                vector_memory.add_memory(
                    text=f"User: {user_text}\nAssistant: {empathic_response.text}",
                    metadata={"emotion": emotion_result["emotion"], "session_id": client_id},
                )

        # Send response
        await manager.send_message(client_id, {
            "type": "response",
            "streamed": wants_stream,
            "tts_streamed": tts_idx > 0,
            "user_text": user_text,
            "emotion": emotion_result["emotion"],
            "emotion_confidence": emotion_result["confidence"],
            "response_text": empathic_response.text,
            "empathy_style": empathic_response.empathy_style,
            "response_confidence": empathic_response.confidence,
            "user_name": user_name,
            "interaction_mode": empathic_response.interaction_mode,
            "fusion_text_boost": client_mem.get_fusion_text_boost() if client_mem else 0.0,
            "speech": speech_settings_for(
                emotion_result["emotion"],
                "grounding" if empathic_response.grounding else empathic_response.interaction_mode,
            ),
            "grounding": empathic_response.grounding,
            "safety_tier": empathic_response.safety_tier,
            "crisis_resources": empathic_response.crisis_resources,
            "memory": client_mem.consent_status() if client_mem else None,
            "facts": client_mem.list_remembered_facts() if client_mem else [],
            "recap": client_mem.shareable_recap() if client_mem else "",
            "clinic_profile": empathic_response.clinic_profile,
            "care_mode": empathic_response.care_mode,
            "llm_online": empathic_response.llm_online,
            "latency_ms": total_ms,
        })
        
    except Exception as e:
        logger.error(f"Error handling text input: {e}")
        await manager.send_message(client_id, {
            "type": "error",
            "message": f"Error processing text: {str(e)}"
        })


async def handle_audio_input(client_id: str, message: dict):
    """Handle audio input from user."""
    try:
        await manager.send_message(client_id, {
            "type": "processing",
            "stage": "audio_processing"
        })

        user_text = (message.get("transcript") or "").strip()
        b64 = message.get("audio_b64") or message.get("audio")
        audio = None
        asr_confidence = 1.0
        audio_prediction = None

        if b64:
            wav = base64.b64decode(b64)
            audio = wav_bytes_to_float(wav, target_rate=16000)
            if (not user_text) and speech_recognizer:
                result = await asyncio.to_thread(speech_recognizer.transcribe, audio)
                user_text = (result.text or "").strip()
                asr_confidence = float(getattr(result, "confidence", 1.0) or 1.0)
            if (
                len(audio) > 0
                and emotion_detector is not None
                and config.emotion_detection.enabled
            ):
                try:
                    audio_prediction = await asyncio.to_thread(
                        emotion_detector.predict_emotion, audio
                    )
                except Exception as exc:
                    logger.warning(f"Web audio emotion detection failed: {exc}")

        if not user_text:
            await manager.send_message(client_id, {
                "type": "error",
                "message": "I couldn't catch that. Try speaking a little closer, or type instead.",
            })
            return

        extra = {
            k: message.get(k)
            for k in ("response_mode", "region", "clinic_profile")
            if message.get(k)
        }
        extra["text"] = user_text
        extra["asr_confidence"] = asr_confidence
        extra["stream"] = bool(message.get("stream", False))
        extra["stream_tts"] = bool(message.get("stream_tts", False))
        if audio_prediction is not None:
            extra["audio_prediction"] = audio_prediction
        await handle_text_input(client_id, extra)

    except Exception as e:
        logger.error(f"Error handling audio input: {e}")
        await manager.send_message(client_id, {
            "type": "error",
            "message": f"Error processing audio: {str(e)}"
        })


async def handle_emotion_feedback(client_id: str, message: dict):
    """Calibration: user confirms or corrects detected emotion."""
    client_mem = get_client_memory(client_id)
    if not client_mem:
        await manager.send_message(client_id, {
            "type": "error",
            "message": "Conversation memory not available"
        })
        return
    match = message.get("match", True)
    felt = message.get("felt_emotion")
    client_mem.record_emotion_feedback(bool(match), felt)
    await manager.send_message(client_id, {
        "type": "emotion_feedback_ack",
        "fusion_text_boost": client_mem.get_fusion_text_boost(),
    })


async def handle_response_feedback(client_id: str, message: dict):
    """Calibration: whether the last reply felt helpful."""
    client_mem = get_client_memory(client_id)
    if not client_mem:
        await manager.send_message(client_id, {
            "type": "error",
            "message": "Conversation memory not available"
        })
        return
    helpful = message.get("helpful", True)
    client_mem.record_response_feedback(bool(helpful))
    await manager.send_message(client_id, {
        "type": "response_feedback_ack",
        "fusion_text_boost": client_mem.get_fusion_text_boost(),
    })


async def handle_memory_wipe(client_id: str):
    """Erase encrypted saved visits and start a clean session."""
    client_mem = get_client_memory(client_id)
    if not client_mem:
        await manager.send_message(client_id, {
            "type": "error",
            "message": "Conversation memory not available",
        })
        return
    client_mem.clear_all_conversations()
    if vector_memory:
        vector_memory.clear()
    session_id = client_mem.start_new_session(f"web_{client_id}")
    await manager.send_message(client_id, {
        "type": "memory_wiped",
        "session_id": session_id,
        "memory": client_mem.consent_status(),
        "recap": "",
    })


async def handle_memory_consent(client_id: str, message: dict):
    """Remember or discard the current session."""
    client_mem = get_client_memory(client_id)
    if not client_mem:
        await manager.send_message(client_id, {
            "type": "error",
            "message": "Conversation memory not available",
        })
        return
    persist = bool(message.get("persist"))
    status = client_mem.set_persist_consent(persist)
    if persist:
        status["recap"] = client_mem.shareable_recap()
    await manager.send_message(client_id, {
        "type": "memory_consent_ack",
        **status,
    })


async def handle_resume_session(client_id: str, message: dict):
    client_mem = get_client_memory(client_id)
    if not client_mem:
        return
    if message.get("fresh"):
        with client_mem.lock:
            if client_mem.current_session:
                client_mem.current_session.user_preferences.pop("resume_recap", None)
        await manager.send_message(client_id, {"type": "resume_ack", "resumed": False, "fresh": True})
        return
    result = client_mem.resume_last_session()
    await manager.send_message(client_id, {"type": "resume_ack", **result})


async def handle_clinician_share(client_id: str, message: dict):
    client_mem = get_client_memory(client_id)
    if not client_mem:
        return
    status = client_mem.set_clinician_share(bool(message.get("enabled")))
    await manager.send_message(client_id, {"type": "clinician_share_ack", **status})


async def handle_get_recap(client_id: str):
    client_mem = get_client_memory(client_id)
    if not client_mem:
        await manager.send_message(client_id, {"type": "recap", "recap": ""})
        return
    await manager.send_message(client_id, {
        "type": "recap",
        "recap": client_mem.shareable_recap(),
    })


async def handle_get_clinician_trends(client_id: str):
    client_mem = get_client_memory(client_id)
    if not client_mem:
        await manager.send_message(client_id, {"type": "clinician_trends", "enabled": False, "days": []})
        return
    await manager.send_message(client_id, {
        "type": "clinician_trends",
        **client_mem.clinician_trend_view(),
    })


async def handle_get_emotion_patterns(client_id: str):
    """Send emotion patterns to client."""
    client_mem = get_client_memory(client_id)
    if not client_mem:
        await manager.send_message(client_id, {
            "type": "emotion_patterns",
            "patterns": {}
        })
        return
    
    patterns = client_mem.get_emotion_patterns()
    await manager.send_message(client_id, {
        "type": "emotion_patterns",
        "patterns": patterns
    })


async def handle_get_memory_facts(client_id: str):
    client_mem = get_client_memory(client_id)
    facts = client_mem.list_remembered_facts() if client_mem else []
    await manager.send_message(client_id, {"type": "memory_facts", "facts": facts})


async def handle_add_memory_fact(client_id: str, message: dict):
    client_mem = get_client_memory(client_id)
    if not client_mem:
        return
    fact = client_mem.add_remembered_fact(
        message.get("text", ""), category=message.get("category", "note")
    )
    await manager.send_message(client_id, {
        "type": "memory_facts",
        "added": fact,
        "facts": client_mem.list_remembered_facts(),
    })


async def handle_delete_memory_fact(client_id: str, message: dict):
    client_mem = get_client_memory(client_id)
    if not client_mem:
        return
    removed = client_mem.remove_remembered_fact(message.get("fact_id", ""))
    await manager.send_message(client_id, {
        "type": "memory_facts",
        "deleted": removed,
        "facts": client_mem.list_remembered_facts(),
    })


def detect_emotion_from_text(text: str) -> dict:
    """Simple text-based emotion detection for web interface."""
    text_lower = text.lower()
    
    # Simple keyword-based emotion detection
    emotion_keywords = {
        'happy': ['happy', 'joy', 'excited', 'great', 'wonderful', 'amazing', 'fantastic', 'love'],
        'sad': ['sad', 'depressed', 'down', 'upset', 'crying', 'hurt', 'disappointed'],
        'angry': ['angry', 'mad', 'furious', 'annoyed', 'frustrated', 'hate'],
        'anxious': ['anxious', 'worried', 'nervous', 'scared', 'afraid', 'stress'],
        'calm': ['calm', 'peaceful', 'relaxed', 'serene', 'tranquil']
    }
    
    emotion_scores = {}
    
    for emotion, keywords in emotion_keywords.items():
        score = sum(1 for keyword in keywords if keyword in text_lower)
        if score > 0:
            emotion_scores[emotion] = score
    
    if emotion_scores:
        detected_emotion = max(emotion_scores, key=emotion_scores.get)
        confidence = min(0.8, emotion_scores[detected_emotion] * 0.3)  # Simple confidence calculation
    else:
        detected_emotion = 'neutral'
        confidence = 0.5
    
    return {
        "emotion": detected_emotion,
        "confidence": confidence
    }


# Create web directory structure
def create_web_files():
    """Ensure web directories exist and verify templates are present."""
    web_dir = Path("web")
    templates_dir = web_dir / "templates"
    static_dir = web_dir / "static"
    templates_dir.mkdir(parents=True, exist_ok=True)
    static_dir.mkdir(parents=True, exist_ok=True)
    index_path = templates_dir / "index.html"
    if not index_path.exists():
        logger.warning("Missing web template at %s", index_path)

def main():
    """Run the web application."""
    # Create web files
    create_web_files()
    
    # Run the server
    import os

    # Use Render's environment variables if available
    host = os.getenv('HOST', config.get('web.host', '0.0.0.0'))
    port = int(os.getenv('PORT', config.get('web.port', 8000)))

    print(f"🌐 Starting Empathic Voice Companion web interface...")
    print(f"📍 Server running on: http://{host}:{port}")

    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
