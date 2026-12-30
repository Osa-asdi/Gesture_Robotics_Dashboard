"""Validated training-job launcher. Training runs in a separate Python process."""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import threading
import uuid
from datetime import datetime
from pathlib import Path


class TrainingManager:
    def __init__(self, dataset_dir: Path, output_dir: Path, jobs_dir: Path,
                 classes: list[str], class_to_command: dict):
        self.dataset_dir = Path(dataset_dir).resolve()
        self.output_dir = Path(output_dir).resolve()
        self.jobs_dir = Path(jobs_dir).resolve()
        self.classes = list(classes)
        self.class_to_command = dict(class_to_command)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / ".staging").mkdir(parents=True, exist_ok=True)
        (self.output_dir / "runs").mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._process: subprocess.Popen | None = None
        self._job_id: str | None = None

    def active_model_dir(self) -> Path:
        pointer = self.output_dir / "active_model.json"
        if pointer.is_symlink():
            return self.output_dir
        if pointer.exists():
            try:
                payload = json.loads(pointer.read_text(encoding="utf-8"))
                if not isinstance(payload, dict):
                    return self.output_dir
                candidate = (self.output_dir / payload.get("run_dir", "")).resolve()
                if self.output_dir in candidate.parents and candidate.is_dir():
                    return candidate
            except (OSError, ValueError, TypeError):
                pass
        return self.output_dir

    @staticmethod
    def _validate(payload: dict) -> dict:
        if not isinstance(payload, dict):
            raise ValueError("Training settings must be a JSON object")
        choice = payload.get("model_choice", "both")
        if not isinstance(choice, str) or choice not in {"custom_cnn", "mobilenet", "both"}:
            raise ValueError("Choose Custom CNN, MobileNetV2, or both")

        def number(name, default, low, high, cast=float):
            raw = payload.get(name, default)
            if isinstance(raw, bool):
                raise ValueError(f"Invalid value for {name}")
            try:
                value = cast(raw)
            except (OverflowError, TypeError, ValueError):
                raise ValueError(f"Invalid value for {name}")
            if cast is int:
                try:
                    numeric = float(raw)
                except (OverflowError, TypeError, ValueError):
                    raise ValueError(f"Invalid value for {name}")
                if not math.isfinite(numeric) or not numeric.is_integer():
                    raise ValueError(f"Invalid value for {name}")
            if value < low or value > high or not math.isfinite(float(value)):
                raise ValueError(f"{name} must be between {low} and {high}")
            return value

        image_size = number("image_size", 224, 128, 256, int)
        if image_size not in {128, 160, 192, 224, 256}:
            raise ValueError("Image size must be 128, 160, 192, 224, or 256")
        batch_size = number("batch_size", 8, 2, 32, int)
        if batch_size not in {4, 8, 16, 32}:
            raise ValueError("Batch size must be 4, 8, 16, or 32")
        epochs = number("epochs", 30, 2, 100, int)
        patience = number("patience", 6, 2, 20, int)
        train_ratio = number("train_ratio", 0.70, 0.50, 0.85)
        val_ratio = number("val_ratio", 0.15, 0.05, 0.30)
        if train_ratio + val_ratio >= 0.95:
            raise ValueError("Training and validation splits must leave at least 5% for testing")
        split_mode = payload.get("split_mode", "random")
        if not isinstance(split_mode, str) or split_mode not in {"random", "session"}:
            raise ValueError("Split mode must be random or session")
        return {
            "model_choice": choice,
            "image_size": image_size,
            "batch_size": batch_size,
            "epochs": epochs,
            "mobilenet_head_epochs": number("mobilenet_head_epochs", 10, 2, 100, int),
            "mobilenet_finetune_epochs": number("mobilenet_finetune_epochs", 15, 2, 100, int),
            "mobilenet_patience": number("mobilenet_patience", 5, 2, 20, int),
            "patience": patience,
            "train_ratio": train_ratio,
            "val_ratio": val_ratio,
            "test_ratio": round(1.0 - train_ratio - val_ratio, 6),
            "split_mode": split_mode,
            "cnn_learning_rate": number("cnn_learning_rate", 0.001, 0.000001, 0.05),
            "mobilenet_head_learning_rate": number("mobilenet_head_learning_rate", 0.001, 0.000001, 0.05),
            "mobilenet_backbone_learning_rate": number("mobilenet_backbone_learning_rate", 0.00001, 0.0000001, 0.005),
            "mobilenet_classifier_learning_rate": number("mobilenet_classifier_learning_rate", 0.0001, 0.000001, 0.01),
            "weight_decay": number("weight_decay", 0.0001, 0.0, 0.05),
        }

    def start(self, payload: dict) -> dict:
        params = self._validate(payload)
        with self._lock:
            if self._process is not None and self._process.poll() is None:
                raise RuntimeError("A training job is already running")

            job_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
            job_dir = self.jobs_dir / job_id
            stage_dir = self.output_dir / ".staging" / job_id
            final_dir = self.output_dir / "runs" / job_id
            job_dir.mkdir(parents=True, exist_ok=False)
            stage_dir.mkdir(parents=True, exist_ok=False)
            config = {
                **params,
                "job_id": job_id,
                "dataset_dir": str(self.dataset_dir),
                "output_root": str(self.output_dir),
                "staging_dir": str(stage_dir),
                "final_dir": str(final_dir),
                "previous_output": str(self.active_model_dir()),
                "job_dir": str(job_dir),
                "classes": self.classes,
                "class_to_command": self.class_to_command,
            }
            config_path = job_dir / "config.json"
            config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
            (job_dir / "progress.json").write_text(json.dumps({
                "state": "starting", "job_id": job_id, "message": "Preparing training process",
                "progress": 0, "started_at": datetime.now().isoformat(timespec="seconds"),
            }), encoding="utf-8")
            log_path = job_dir / "training.log"
            log_file = log_path.open("a", encoding="utf-8", buffering=1)
            command = [sys.executable, "-m", "backend.train_worker", "--config", str(config_path)]
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            env["OMP_NUM_THREADS"] = env.get("OMP_NUM_THREADS", "4")
            env["MKL_NUM_THREADS"] = env.get("MKL_NUM_THREADS", "4")
            self._process = subprocess.Popen(
                command,
                cwd=str(Path(__file__).resolve().parents[1]),
                stdout=log_file,
                stderr=subprocess.STDOUT,
                env=env,
            )
            self._job_id = job_id
            return {"job_id": job_id, "state": "starting"}

    def status(self) -> dict:
        with self._lock:
            if not self._job_id:
                return {"state": "idle", "progress": 0, "message": "No training run in this session"}
            job_dir = self.jobs_dir / self._job_id
            progress_path = job_dir / "progress.json"
            if progress_path.exists():
                try:
                    data = json.loads(progress_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    data = {"state": "unknown", "message": "Could not read training status"}
                if not isinstance(data, dict):
                    data = {"state": "unknown", "message": "Training status is malformed"}
            else:
                data = {"state": "starting", "progress": 0}
            if self._process is not None:
                code = self._process.poll()
                published = self._is_published(self._job_id)
                if published:
                    data.update({
                        "state": "completed", "progress": 100,
                        "message": "Training completed. New model version is active.",
                    })
                elif code is not None and data.get("state") in {"starting", "running"}:
                    data.update({"state": "failed", "message": f"Training process exited unexpectedly (code {code})"})
            data["job_id"] = self._job_id
            return data

    def logs(self, max_chars: int = 12000) -> str:
        with self._lock:
            if not self._job_id:
                return "No training log yet."
            path = self.jobs_dir / self._job_id / "training.log"
            if not path.exists():
                return "Training log is being created…"
            return path.read_text(encoding="utf-8", errors="replace")[-max_chars:]

    def cancel(self) -> dict:
        with self._lock:
            if self._process is None or self._process.poll() is not None:
                return {"cancelled": False, "message": "No running training process"}
            process = self._process
            job_id = self._job_id
            try:
                process.terminate()
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
                process.wait()

            if not job_id:
                raise RuntimeError("Training process has no associated job ID")
            job_dir = self.jobs_dir / job_id
            progress_path = job_dir / "progress.json"
            try:
                progress = json.loads(progress_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                progress = {}
            if not isinstance(progress, dict):
                progress = {}
            if progress.get("state") == "completed" or self._is_published(job_id):
                progress.update({
                    "state": "completed", "job_id": job_id,
                    "message": "Training completed before cancellation took effect",
                    "progress": 100,
                })
                self._write_status(progress_path, progress)
                return {"cancelled": False, "message": "Training completed before cancellation took effect"}

            progress.update({
                "state": "cancelled", "job_id": job_id,
                "message": "Training cancelled by user",
                "progress": int(progress.get("progress", 0)),
            })
            self._write_status(progress_path, progress)
            stage_dir = self.output_dir / ".staging" / job_id
            if stage_dir.exists():
                shutil.rmtree(stage_dir)
            return {"cancelled": True, "message": "Training process was stopped"}

    @staticmethod
    def _write_status(path: Path, payload: dict):
        temp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
        temp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(temp, path)

    def _is_published(self, job_id: str | None) -> bool:
        pointer = self.output_dir / "active_model.json"
        if not job_id or pointer.is_symlink():
            return False
        try:
            payload = json.loads(pointer.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        return isinstance(payload, dict) and payload.get("run_id") == job_id
