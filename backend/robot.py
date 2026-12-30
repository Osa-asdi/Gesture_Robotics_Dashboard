"""Thread-safe simulated robot state with a camera-frame watchdog."""
from __future__ import annotations

import threading
import time
import uuid


class RobotSimulator:
    def __init__(self, watchdog_seconds: float = 2.0):
        self._lock = threading.RLock()
        self.watchdog_seconds = watchdog_seconds
        self._command = "STOP"
        self._gesture = "no_hand"
        self._confidence = 0.0
        self._hand_detected = False
        self._camera_active = False
        self._camera_session_id = None
        self._emergency_stop = False
        self._last_frame_at = 0.0
        self._reason = "System initialized in safe state"
        self._updated_at = time.time()

    def camera_started(self):
        with self._lock:
            session_id = uuid.uuid4().hex
            self._camera_active = True
            self._camera_session_id = session_id
            self._command = "STOP"
            self._gesture = "no_hand"
            self._hand_detected = False
            self._last_frame_at = time.monotonic()
            self._reason = "Camera started; waiting for a stable gesture"
            self._updated_at = time.time()
            return session_id

    def camera_stopped(self, reason: str = "Camera stopped", session_id: str | None = None):
        with self._lock:
            if session_id is not None and session_id != self._camera_session_id:
                return False
            self._camera_active = False
            self._camera_session_id = None
            self._command = "STOP"
            self._gesture = "no_hand"
            self._confidence = 0.0
            self._hand_detected = False
            self._reason = reason
            self._updated_at = time.time()
            return True

    def _expire_camera_session(self):
        if self._camera_active and time.monotonic() - self._last_frame_at > self.watchdog_seconds:
            self._camera_active = False
            self._camera_session_id = None
            self._command = "STOP"
            self._gesture = "no_hand"
            self._confidence = 0.0
            self._hand_detected = False
            self._reason = "Camera session expired; safety watchdog stopped the robot"
            self._updated_at = time.time()

    def camera_session_active(self, session_id: str | None) -> bool:
        with self._lock:
            self._expire_camera_session()
            return bool(session_id and self._camera_active and session_id == self._camera_session_id)

    def inference_result(self, result: dict, session_id: str | None = None):
        with self._lock:
            if session_id is not None and (
                not self._camera_active or session_id != self._camera_session_id
            ):
                return False
            self._last_frame_at = time.monotonic()
            if self._emergency_stop:
                self._command = "STOP"
                self._reason = "Emergency stop is engaged"
            elif not result.get("hand_detected", False):
                self._command = "STOP"
                self._gesture = "no_hand"
                self._confidence = float(result.get("confidence", 1.0))
                self._hand_detected = False
                self._reason = "No hand detected — robot stopped"
            else:
                self._gesture = str(result.get("gesture", "no_hand"))
                self._confidence = float(result.get("confidence", 0.0))
                self._hand_detected = True
                self._command = str(result.get("command", "STOP"))
                self._reason = "Gesture command active" if self._command != "STOP" else "Stop command active"
            self._updated_at = time.time()
            return True

    def inference_failed(self, reason: str, session_id: str | None = None):
        with self._lock:
            if session_id is not None and (
                not self._camera_active or session_id != self._camera_session_id
            ):
                return False
            self._command = "STOP"
            self._gesture = "no_hand"
            self._confidence = 0.0
            self._hand_detected = False
            self._reason = f"Inference unavailable: {reason}"
            self._updated_at = time.time()
            return True

    def emergency(self, active: bool):
        with self._lock:
            self._emergency_stop = bool(active)
            if active:
                self._command = "STOP"
                self._reason = "Emergency stop engaged by operator"
            else:
                self._command = "STOP"
                self._reason = "Emergency stop released; waiting for a new gesture"
            self._updated_at = time.time()

    def state(self) -> dict:
        with self._lock:
            self._expire_camera_session()
            if self._command != "STOP":
                stale = (time.monotonic() - self._last_frame_at) > self.watchdog_seconds
                if not self._camera_active or stale or self._emergency_stop:
                    self._command = "STOP"
                    self._gesture = "no_hand"
                    self._confidence = 0.0
                    self._hand_detected = False
                    self._reason = "Safety watchdog stopped the robot"
                    self._updated_at = time.time()
            return {
                "command": self._command,
                "gesture": self._gesture,
                "confidence": round(self._confidence, 4),
                "hand_detected": self._hand_detected,
                "camera_active": self._camera_active,
                "emergency_stop": self._emergency_stop,
                "reason": self._reason,
                "updated_at": self._updated_at,
            }
