"""Central configuration for the self-contained Gesture Robot Dashboard."""
from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

ROOT_DIR = Path(__file__).resolve().parent


def _path_env(name: str, default: Path) -> Path:
    raw = os.getenv(name)
    return Path(raw).expanduser().resolve() if raw else default.resolve()


class Config:
    SECRET_KEY = os.getenv("FLASK_SECRET_KEY", "local-gesture-dashboard-change-me")
    HOST = os.getenv("GESTURE_APP_HOST", "127.0.0.1")
    PORT = int(os.getenv("GESTURE_APP_PORT", "5000"))
    DEBUG = os.getenv("GESTURE_APP_DEBUG", "0").lower() in {"1", "true", "yes"}

    DATASET_DIR = _path_env("GESTURE_DATASET_DIR", ROOT_DIR / "gesture_dataset")
    OUTPUT_DIR = _path_env("GESTURE_OUTPUT_DIR", ROOT_DIR / "training_output")
    HAND_LANDMARKER_PATH = _path_env(
        "HAND_LANDMARKER_PATH", ROOT_DIR / "hand_landmarker.task"
    )
    JOBS_DIR = _path_env("GESTURE_JOBS_DIR", ROOT_DIR / "instance" / "jobs")
    RUNS_DIR = OUTPUT_DIR / "runs"
    STAGING_DIR = OUTPUT_DIR / ".staging"

    CLASS_NAMES = ["backward", "forward", "left", "right", "stop"]
    CLASS_TO_COMMAND = {
        "backward": "BACKWARD",
        "forward": "FORWARD",
        "left": "TURN LEFT",
        "right": "TURN RIGHT",
        "stop": "STOP",
    }
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024
    MAX_IMAGE_BYTES = 12 * 1024 * 1024
    MAX_UPLOAD_FILES = 100
    ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    FRAME_WATCHDOG_SECONDS = 2.0
    INFERENCE_FPS_LIMIT = 12
    SMOOTHING_WINDOW = 5
    SWITCH_CONFIRMATIONS = 3
    MIN_CONFIDENCE = 0.0  # Keep parity with the supplied inference script.
    DEFAULT_IMAGE_SIZE = 224
    DEFAULT_MEAN = [0.485, 0.456, 0.406]
    DEFAULT_STD = [0.229, 0.224, 0.225]
