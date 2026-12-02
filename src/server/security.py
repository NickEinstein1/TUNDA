"""Rate limiting and payload size guards for web & WebSocket endpoints."""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from typing import Deque, Dict, Optional, Tuple

MAX_TEXT_CHARS = 4000
MAX_AUDIO_B64_CHARS = 8_000_000  # ~6 MB decoded WAV (~3 min at 16 kHz mono 16-bit)


class SlidingWindowRateLimiter:
    """Thread-safe per-client sliding 60-second request rate limiter."""

    def __init__(self, max_per_minute: int = 60, enabled: bool = True, window_seconds: float = 60.0):
        self.max_per_minute = max(1, int(max_per_minute))
        self.enabled = bool(enabled)
        self.window_seconds = float(window_seconds)
        self._hits: Dict[str, Deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str, now: Optional[float] = None) -> bool:
        if not self.enabled:
            return True
        ts = time.monotonic() if now is None else float(now)
        cutoff = ts - self.window_seconds
        with self._lock:
            q = self._hits[key or "global"]
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= self.max_per_minute:
                return False
            q.append(ts)
            return True


def validate_text_payload(text: str, max_chars: int = MAX_TEXT_CHARS) -> Tuple[bool, Optional[str]]:
    if not text or not text.strip():
        return False, "empty_text"
    if len(text) > max_chars:
        return False, f"Message exceeds {max_chars} character limit."
    return True, None


def validate_audio_b64_payload(b64: str, max_chars: int = MAX_AUDIO_B64_CHARS) -> Tuple[bool, Optional[str]]:
    if not b64:
        return True, None
    if len(b64) > max_chars:
        return False, "Audio clip is too large; please keep voice clips under ~3 minutes."
    return True, None
