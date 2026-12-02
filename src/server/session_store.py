"""WebSocket connection, per-client memory isolation, and server barge-in registry."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from typing import Dict, Optional

from fastapi import WebSocket

logger = logging.getLogger(__name__)


class ConnectionManager:
    """Manage active WebSocket connections."""

    def __init__(self):
        self.active_connections: Dict[str, WebSocket] = {}

    async def connect(self, websocket: WebSocket, client_id: str) -> None:
        await websocket.accept()
        self.active_connections[client_id] = websocket
        logger.info("Client %s connected", client_id)

    def disconnect(self, client_id: str) -> None:
        if client_id in self.active_connections:
            del self.active_connections[client_id]
            logger.info("Client %s disconnected", client_id)

    async def send_message(self, client_id: str, message: dict) -> None:
        ws = self.active_connections.get(client_id)
        if ws is not None:
            await ws.send_text(json.dumps(message))


class TurnControlRegistry:
    """Tracks per-client active turn cancellation flags and asyncio tasks for server barge-in."""

    def __init__(self):
        self._lock = threading.Lock()
        self._cancel_events: Dict[str, threading.Event] = {}
        self._active_tasks: Dict[str, asyncio.Task] = {}

    def begin_turn(self, client_id: str, task: Optional[asyncio.Task] = None) -> threading.Event:
        """Cancel any prior turn for client_id and return a fresh cancel Event."""
        with self._lock:
            prev_ev = self._cancel_events.get(client_id)
            if prev_ev is not None:
                prev_ev.set()
            prev_task = self._active_tasks.get(client_id)
            if prev_task is not None and prev_task is not task and not prev_task.done():
                prev_task.cancel()
            ev = threading.Event()
            self._cancel_events[client_id] = ev
            if task is not None:
                self._active_tasks[client_id] = task
            return ev

    def cancel_turn(self, client_id: str) -> bool:
        """Trigger server-side barge-in cancellation for client_id."""
        with self._lock:
            ev = self._cancel_events.get(client_id)
            task = self._active_tasks.get(client_id)
            cancelled = False
            if ev is not None and not ev.is_set():
                ev.set()
                cancelled = True
            if task is not None and not task.done():
                task.cancel()
                cancelled = True
            return cancelled

    def finish_turn(self, client_id: str, ev: threading.Event) -> None:
        with self._lock:
            if self._cancel_events.get(client_id) is ev:
                self._cancel_events.pop(client_id, None)
                self._active_tasks.pop(client_id, None)
