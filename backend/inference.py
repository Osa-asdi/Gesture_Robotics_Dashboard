"""Webcam-frame inference service using the supplied project's model contract."""
from __future__ import annotations

import json
import math
import threading
from collections import deque
from pathlib import Path


def _box_from_mirrored_to_source_frame(
    x1: int, y1: int, x2: int, y2: int, frame_width: int, frame_height: int
) -> dict[str, float]:
    """Convert an exclusive-edge box in the mirrored inference frame back to
    the original uploaded-frame coordinates.

    The web preview mirrors BOTH the video and its overlay canvas with the same
    CSS transform. Returning source-frame coordinates here gives the canvas
    exactly the same pixel coordinate space as the unmodified uploaded frame.
    """
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("Frame dimensions must be positive")
    left = max(0, min(frame_width, frame_width - x2))
    right = max(left, min(frame_width, frame_width - x1))
    top = max(0, min(frame_height, y1))
    bottom = max(top, min(frame_height, y2))
    return {
        "x": left / frame_width,
        "y": top / frame_height,
        "width": (right - left) / frame_width,
        "height": (bottom - top) / frame_height,
        "coordinate_space": "source_frame",
    }


def _landmarks_from_mirrored_to_source_frame(landmarks) -> list[dict[str, float]]:
    """Return MediaPipe points in the unmirrored uploaded-frame coordinates.

    The browser mirrors its video and overlay canvas together. Converting x
    back here means the CSS mirror puts every point back at the location where
    the standalone OpenCV preview draws it on the mirrored frame.
    """
    points = []
    for point in landmarks:
        x = max(0.0, min(1.0, 1.0 - float(point.x)))
        y = max(0.0, min(1.0, float(point.y)))
        points.append({"x": x, "y": y})
    return points


def _prepare_classifier_and_detector_frames(frame, cv2):
    classifier_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    detector_rgb = cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB)
    return classifier_rgb, detector_rgb


class InferenceService:
    def __init__(self, output_dir: Path, hand_model_path: Path, classes: list[str],
                 default_commands: dict, smoothing_window: int = 5, confirmations: int = 3):
        self.output_dir = Path(output_dir).resolve()
        self.hand_model_path = Path(hand_model_path).resolve()
        self.classes = list(classes)
        self.default_commands = dict(default_commands)
        self.smoothing_window = smoothing_window
        self.confirmations = confirmations
        self._lock = threading.RLock()
        self._torch = self._cv2 = self._np = self._mp = self._Image = self._transforms = None
        self._model = None
        self._detector = None
        self._loaded_directory = None
        self._camera_session_id = None
        self._config = {}
        self._checkpoint_classes = list(self.classes)
        self._active_model = "mobilenet"
        self._history = deque(maxlen=smoothing_window)
        self._active_class = "no_hand"
        self._pending_class = None
        self._pending_count = 0
        self._error = None
        self._initialized = False

    def _active_directory(self) -> Path:
        pointer = self.output_dir / "active_model.json"
        if pointer.is_symlink():
            return self.output_dir
        if pointer.exists():
            try:
                data = json.loads(pointer.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    return self.output_dir
                run_dir = (self.output_dir / data.get("run_dir", "")).resolve()
                if self.output_dir in run_dir.parents and run_dir.is_dir():
                    return run_dir
            except (OSError, ValueError, TypeError):
                pass
        return self.output_dir

    def _model_path(self, model_type: str) -> Path:
        filename = "custom_cnn_best.pth" if model_type == "custom_cnn" else "mobilenetv2_best.pth"
        return self._active_directory() / filename

    def _read_model_config(self):
        directory = self._active_directory().resolve()
        config_path = directory / "model_config.json"
        resolved_path = config_path.resolve()
        if config_path.is_symlink() or directory not in resolved_path.parents:
            raise ValueError("Model config path is outside the active model directory")
        config = json.loads(resolved_path.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise ValueError("Model config must contain a JSON object")
        classes = config.get("classes", self.classes)
        if not isinstance(classes, list) or not all(isinstance(name, str) for name in classes):
            raise ValueError("Model config gesture classes must be a list of names")
        if len(classes) != len(set(classes)):
            raise ValueError("Model config gesture classes must be unique")
        model_classes = set(classes)
        configured_classes = set(self.classes)
        if model_classes != configured_classes and not (
            len(classes) == len(self.classes) + 1
            and model_classes - configured_classes == {"no_hand"}
            and configured_classes.issubset(model_classes)
        ):
            raise ValueError(
                "Model config gesture classes must match configured gestures, "
                "with optional legacy no_hand output"
            )
        class_to_idx = config.get("class_to_idx")
        if class_to_idx is not None and (
            not isinstance(class_to_idx, dict)
            or class_to_idx != {name: index for index, name in enumerate(classes)}
        ):
            raise ValueError("Model config class_to_idx does not match its gesture class order")
        config_commands = config.get("class_to_command", self.default_commands)
        if not isinstance(config_commands, dict):
            raise ValueError("Model class_to_command must contain a JSON object")
        self._checkpoint_classes = list(classes)
        image_size = config.get("image_size", 224)
        if isinstance(image_size, bool) or not isinstance(image_size, int) or not 32 <= image_size <= 1024:
            raise ValueError("Model image_size must be an integer from 32 to 1024")
        for key, default, positive in (
            ("normalization_mean", [0.485, 0.456, 0.406], False),
            ("normalization_std", [0.229, 0.224, 0.225], True),
        ):
            values = config.get(key, default)
            if (not isinstance(values, list) or len(values) != 3
                    or any(isinstance(value, bool) or not isinstance(value, (int, float))
                           for value in values)):
                raise ValueError(f"Model {key} must contain three valid numbers")
            try:
                values = [float(value) for value in values]
            except (OverflowError, ValueError) as exc:
                raise ValueError(f"Model {key} must contain three valid numbers") from exc
            if any(not math.isfinite(value) or (positive and value <= 0) for value in values):
                raise ValueError(f"Model {key} must contain three valid numbers")
            config[key] = values
        return config

    def _ensure_runtime(self):
        if self._torch is not None:
            return
        import cv2
        import mediapipe as mp
        import numpy as np
        import torch
        import torch.nn as nn
        import torchvision.transforms as transforms
        from PIL import Image
        from .model_factory import adapt_checkpoint_classes, create_model

        self._cv2, self._mp, self._np = cv2, mp, np
        self._torch, self._Image, self._transforms = torch, Image, transforms
        self._nn = nn
        self._create_model = create_model
        self._adapt_checkpoint_classes = adapt_checkpoint_classes
        self._device = torch.device("cpu")

    def initialize(self):
        with self._lock:
            try:
                self._ensure_runtime()
                self._config = self._read_model_config()
                # Prefer MobileNetV2 when present (the original test script
                # default), but fall back to a valid Custom CNN checkpoint.
                if not self._model_path(self._active_model).exists() and self._model_path("custom_cnn").exists():
                    self._active_model = "custom_cnn"
                self._load_model(self._active_model)
                if not self.hand_model_path.exists():
                    raise FileNotFoundError(
                        f"MediaPipe task file is missing: {self.hand_model_path}. Copy a local hand_landmarker.task file into this path and run scripts/download_hand_landmarker.py to verify it."
                    )
                mp = self._mp
                options = mp.tasks.vision.HandLandmarkerOptions(
                    base_options=mp.tasks.BaseOptions(model_asset_path=str(self.hand_model_path)),
                    running_mode=mp.tasks.vision.RunningMode.IMAGE,
                    num_hands=1,
                    min_hand_detection_confidence=0.5,
                    min_hand_presence_confidence=0.5,
                    min_tracking_confidence=0.5,
                )
                if self._detector is not None:
                    self._detector.close()
                self._detector = mp.tasks.vision.HandLandmarker.create_from_options(options)
                self._error = None
                self._initialized = True
            except Exception as exc:
                self._error = str(exc)
                self._initialized = False
            return self.status()

    def _load_model(self, model_type: str):
        if model_type not in {"custom_cnn", "mobilenet"}:
            raise ValueError("Model must be custom_cnn or mobilenet")
        candidate_path = self._model_path(model_type)
        if not candidate_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {candidate_path}")
        directory = self._active_directory().resolve()
        path = candidate_path.resolve()
        if candidate_path.is_symlink() or directory not in path.parents:
            raise ValueError("Checkpoint path is outside the active model directory")
        model = self._create_model(model_type, len(self.classes), pretrained=False)
        try:
            state = self._torch.load(path, map_location=self._device, weights_only=True)
        except TypeError:  # Older PyTorch compatibility.
            state = self._torch.load(path, map_location=self._device)
        state = self._adapt_checkpoint_classes(
            state, model_type, self._checkpoint_classes, self.classes,
        )
        model.load_state_dict(state)
        model.to(self._device)
        model.eval()
        self._model = model
        self._active_model = model_type
        self._loaded_directory = self._active_directory()
        image_size = int(self._config.get("image_size", 224))
        mean = self._config.get("normalization_mean", [0.485, 0.456, 0.406])
        std = self._config.get("normalization_std", [0.229, 0.224, 0.225])
        self._transform = self._transforms.Compose([
            self._transforms.Resize((image_size, image_size)),
            self._transforms.ToTensor(),
            self._transforms.Normalize(mean=mean, std=std),
        ])
        self._reset_smoothing()

    def select_model(self, model_type: str):
        with self._lock:
            try:
                self._ensure_runtime()
                if not self._config:
                    self._config = self._read_model_config()
                self._load_model(model_type)
                self._error = None
                self._initialized = self._detector is not None
                return self.status()
            except Exception as exc:
                self._error = str(exc)
                self._initialized = False
                return self.status()

    def refresh_active(self):
        """Reload the newly published model version after a successful train."""
        with self._lock:
            try:
                self._ensure_runtime()
                self._config = self._read_model_config()
                selected = self._active_model
                if not self._model_path(selected).exists():
                    selected = "custom_cnn" if self._model_path("custom_cnn").exists() else "mobilenet"
                self._load_model(selected)
                if self._detector is None:
                    if not self.hand_model_path.exists():
                        raise FileNotFoundError(f"MediaPipe task file is missing: {self.hand_model_path}")
                    options = self._mp.tasks.vision.HandLandmarkerOptions(
                        base_options=self._mp.tasks.BaseOptions(model_asset_path=str(self.hand_model_path)),
                        running_mode=self._mp.tasks.vision.RunningMode.IMAGE,
                        num_hands=1,
                        min_hand_detection_confidence=0.5,
                        min_hand_presence_confidence=0.5,
                        min_tracking_confidence=0.5,
                    )
                    self._detector = self._mp.tasks.vision.HandLandmarker.create_from_options(options)
                self._initialized = True
                self._error = None
            except Exception as exc:
                self._initialized = False
                self._error = str(exc)
            return self.status()

    def loaded_directory(self):
        with self._lock:
            return self._loaded_directory

    def _reset_smoothing(self):
        self._history.clear()
        self._active_class = "no_hand"
        self._pending_class = None
        self._pending_count = 0

    def reset(self):
        with self._lock:
            if self._history is not None:
                self._reset_smoothing()

    def set_camera_session(self, session_id: str | None):
        with self._lock:
            self._camera_session_id = session_id
            self._reset_smoothing()

    def _command_for(self, gesture: str) -> str:
        commands = self._config.get("class_to_command", self.default_commands)
        command = str(commands.get(gesture, self.default_commands.get(gesture, "STOP"))).upper()
        if command == "LEFT":
            return "TURN LEFT"
        if command == "RIGHT":
            return "TURN RIGHT"
        return command if command in {"STOP", "FORWARD", "BACKWARD", "TURN LEFT", "TURN RIGHT"} else "STOP"

    def _active_class_confidence(self, probabilities) -> float:
        if self._active_class not in self.classes:
            return 0.0
        return float(probabilities[self.classes.index(self._active_class)])

    def process_jpeg(self, jpeg: bytes, camera_session_id: str | None = None) -> dict:
        with self._lock:
            if camera_session_id != self._camera_session_id:
                raise RuntimeError("Camera session is no longer active")
            if not self._initialized:
                raise RuntimeError(self._error or "Inference service is not initialized")
            np, cv2, mp, torch = self._np, self._cv2, self._mp, self._torch
            encoded = np.frombuffer(jpeg, dtype=np.uint8)
            frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError("Could not decode camera frame")
            height, width = frame.shape[:2]
            if width > 4096 or height > 4096 or width * height > 16_000_000:
                raise ValueError("Camera frame dimensions exceed the inference limit")
            # The classifier was trained on source-orientation dataset images;
            # keep that orientation for class prediction. MediaPipe still
            # analyzes the mirrored frame to match the live preview convention.
            classifier_rgb, detector_rgb = _prepare_classifier_and_detector_frames(frame, cv2)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=detector_rgb)
            detection = self._detector.detect(mp_image)
            hand_detected = len(detection.hand_landmarks) > 0
            box = None
            if not hand_detected:
                self._reset_smoothing()
                return {
                    "hand_detected": False, "gesture": "no_hand", "candidate": "no_hand",
                    "command": "STOP", "confidence": 1.0, "candidate_confidence": 1.0,
                    "confirming": 0, "confirmations_required": self.confirmations,
                    "probabilities": {}, "box": None, "landmarks": [],
                    "model": self._active_model,
                }

            landmarks = detection.hand_landmarks[0]
            display_landmarks = _landmarks_from_mirrored_to_source_frame(landmarks)
            xs = [int(point.x * width) for point in landmarks]
            ys = [int(point.y * height) for point in landmarks]
            xmin, xmax = max(0, min(xs)), min(width - 1, max(xs))
            ymin, ymax = max(0, min(ys)), min(height - 1, max(ys))
            half = max(xmax - xmin, ymax - ymin) // 2 + 20
            cx, cy = (xmin + xmax) // 2, (ymin + ymax) // 2

            # Use exclusive right/bottom edges. The detector coordinates are
            # measured on the horizontally mirrored inference frame, while the
            # browser overlay canvas receives the original uploaded frame.
            x1, y1 = max(0, cx - half), max(0, cy - half)
            x2, y2 = min(width, cx + half + 1), min(height, cy + half + 1)
            box = _box_from_mirrored_to_source_frame(
                x1, y1, x2, y2, width, height
            )

            image = self._Image.fromarray(classifier_rgb)
            tensor = self._transform(image).unsqueeze(0).to(self._device)
            with torch.inference_mode():
                logits = self._model(tensor)
                probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
            self._history.append(probs)
            average = np.mean(np.stack(self._history, axis=0), axis=0)
            candidate_index = int(np.argmax(average))
            candidate = self.classes[candidate_index]
            candidate_confidence = float(average[candidate_index])

            if candidate == self._active_class:
                self._pending_class = None
                self._pending_count = 0
            else:
                if candidate == self._pending_class:
                    self._pending_count += 1
                else:
                    self._pending_class = candidate
                    self._pending_count = 1
                if self._pending_count >= self.confirmations:
                    self._active_class = candidate
                    self._pending_class = None
                    self._pending_count = 0

            confidence = self._active_class_confidence(average)
            return {
                "hand_detected": True,
                "gesture": self._active_class,
                "candidate": candidate,
                "command": self._command_for(self._active_class),
                "confidence": confidence,
                "candidate_confidence": candidate_confidence,
                "confirming": self._pending_count,
                "confirmations_required": self.confirmations,
                "probabilities": {name: round(float(average[i]), 5) for i, name in enumerate(self.classes)},
                "box": box,
                "landmarks": display_landmarks,
                "model": self._active_model,
            }

    def status(self):
        return {
            "initialized": self._initialized,
            "error": self._error,
            "model": self._active_model,
            "available_models": {
                "custom_cnn": self._model_path("custom_cnn").exists(),
                "mobilenet": self._model_path("mobilenet").exists(),
            },
            "device": "CPU",
        }

    def close(self):
        with self._lock:
            if self._detector is not None:
                try:
                    self._detector.close()
                except Exception:
                    pass
                self._detector = None
