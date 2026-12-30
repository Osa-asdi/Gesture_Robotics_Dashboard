"""Local Flask API + dashboard entry point."""
from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from urllib.parse import urlparse

from flask import Flask, abort, jsonify, render_template, request, send_file
from werkzeug.exceptions import RequestEntityTooLarge

from config import Config
from backend.dataset import DatasetService
from backend.inference import InferenceService
from backend.robot import RobotSimulator
from backend.training import TrainingManager


def create_app(config_class=Config):
    app = Flask(__name__)
    app.config.from_object(config_class)
    app.config["MAX_CONTENT_LENGTH"] = config_class.MAX_CONTENT_LENGTH
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    for folder in (config_class.DATASET_DIR, config_class.OUTPUT_DIR, config_class.JOBS_DIR,
                   config_class.RUNS_DIR, config_class.STAGING_DIR):
        Path(folder).mkdir(parents=True, exist_ok=True)

    dataset = DatasetService(
        config_class.DATASET_DIR, config_class.CLASS_NAMES,
        config_class.ALLOWED_IMAGE_EXTENSIONS, config_class.MAX_IMAGE_BYTES,
    )
    robot = RobotSimulator(config_class.FRAME_WATCHDOG_SECONDS)
    inference = InferenceService(
        config_class.OUTPUT_DIR, config_class.HAND_LANDMARKER_PATH,
        config_class.CLASS_NAMES, config_class.CLASS_TO_COMMAND,
        config_class.SMOOTHING_WINDOW, config_class.SWITCH_CONFIRMATIONS,
    )
    training = TrainingManager(
        config_class.DATASET_DIR, config_class.OUTPUT_DIR, config_class.JOBS_DIR,
        config_class.CLASS_NAMES, config_class.CLASS_TO_COMMAND,
    )
    camera_lifecycle_lock = threading.Lock()

    app.extensions["gesture_services"] = {
        "dataset": dataset, "robot": robot, "inference": inference, "training": training,
    }

    @app.before_request
    def protect_local_mutations():
        # Same-origin guard for state-changing local API calls. This is not a
        # replacement for authentication on a network-facing deployment.
        if request.path.startswith("/api/") and request.method in {"POST", "PUT", "PATCH", "DELETE"}:
            origin = request.headers.get("Origin")
            if origin:
                parsed_origin = urlparse(origin)
                request_origin = urlparse(request.host_url)
                if (parsed_origin.scheme not in {"http", "https"}
                        or parsed_origin.scheme != request_origin.scheme
                        or parsed_origin.netloc != request.host):
                    abort(403)

    # Initialize at startup, but do not prevent the UI from opening if model
    # files or the MediaPipe task asset have not yet been configured.
    inference_status = inference.initialize()
    if not inference_status.get("initialized"):
        app.logger.warning("Inference is not ready: %s", inference_status.get("error"))

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/health")
    def api_health():
        return jsonify({
            "ok": True,
            "inference": inference.status(),
            "robot": robot.state(),
            "training": training.status(),
            "paths": {
                "dataset": str(config_class.DATASET_DIR),
                "output": str(config_class.OUTPUT_DIR),
                "hand_landmarker": str(config_class.HAND_LANDMARKER_PATH),
            },
            "inference_fps_limit": config_class.INFERENCE_FPS_LIMIT,
        })

    @app.post("/api/camera/start")
    def camera_start():
        with camera_lifecycle_lock:
            session_id = robot.camera_started()
            inference.set_camera_session(session_id)
        return jsonify({
            "camera_active": True, "camera_session": session_id,
            "inference": inference.status(), "robot": robot.state(),
        })

    @app.post("/api/camera/stop")
    def camera_stop():
        data = request.get_json(silent=True)
        if request.is_json and not isinstance(data, dict):
            return jsonify({"error": "Expected a JSON object"}), 400
        session_id = data.get("camera_session") if isinstance(data, dict) else None
        if session_id is not None and (not isinstance(session_id, str) or not session_id):
            return jsonify({"error": "Invalid camera session"}), 400
        with camera_lifecycle_lock:
            if session_id is None and robot.state().get("camera_active"):
                return jsonify({"error": "camera_session is required to stop the active camera"}), 400
            stopped = robot.camera_stopped("Camera stopped by operator", session_id)
            if stopped:
                inference.set_camera_session(None)
        return jsonify({"camera_active": not stopped, "robot": robot.state()})

    @app.post("/api/infer")
    def infer_frame():
        upload = request.files.get("frame")
        if upload is None:
            return jsonify({"error": "Missing frame upload", "command": "STOP"}), 400
        session_id = request.form.get("camera_session", "")
        if not robot.camera_session_active(session_id):
            return jsonify({"error": "Camera session is no longer active", "command": "STOP"}), 409
        payload = upload.read(config_class.MAX_IMAGE_BYTES + 1)
        if len(payload) > config_class.MAX_IMAGE_BYTES:
            robot.inference_failed("Frame exceeds size limit", session_id)
            return jsonify({"error": "Frame is too large", "command": "STOP"}), 413
        try:
            result = inference.process_jpeg(payload, session_id)
            if not robot.inference_result(result, session_id):
                return jsonify({"error": "Camera session is no longer active", "command": "STOP"}), 409
            result["robot"] = robot.state()
            return jsonify(result)
        except Exception:
            app.logger.exception("Frame inference failed")
            if not robot.camera_session_active(session_id):
                return jsonify({"error": "Camera session is no longer active", "command": "STOP"}), 409
            robot.inference_failed("Frame inference failed", session_id)
            return jsonify({
                "error": "Inference failed; robot stopped", "command": "STOP",
                "robot": robot.state(),
            }), 503

    @app.post("/api/model")
    def select_model():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"error": "Expected a JSON object"}), 400
        model_type = data.get("model")
        if not isinstance(model_type, str) or model_type not in {"custom_cnn", "mobilenet"}:
            return jsonify({"error": "Model must be custom_cnn or mobilenet"}), 400
        if not inference.status().get("initialized"):
            status = inference.initialize()
            # initialize loads the default model, so apply the requested one
            # afterward when it is different.
            if status.get("initialized") and status.get("model") != model_type:
                status = inference.select_model(model_type)
        else:
            status = inference.select_model(model_type)
        inference.reset()
        if not status.get("initialized"):
            robot.inference_failed(status.get("error") or "Could not load selected model")
            return jsonify({"error": status.get("error"), "inference": status}), 409
        # Switching models must not clear an operator's emergency-stop latch.
        robot.inference_failed("Model changed; waiting for a newly confirmed gesture")
        return jsonify({"inference": status, "message": f"{model_type} loaded"})

    @app.post("/api/emergency-stop")
    def emergency_stop():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"error": "Expected a JSON object"}), 400
        active = data.get("active", True)
        if not isinstance(active, bool):
            return jsonify({"error": "active must be a boolean"}), 400
        robot.emergency(active)
        return jsonify({"robot": robot.state()})

    @app.get("/api/robot/state")
    def robot_state():
        return jsonify(robot.state())

    @app.get("/api/dataset")
    def dataset_list():
        try:
            class_filter = request.args.get("class") or None
            return jsonify(dataset.list_images(class_filter))
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

    @app.post("/api/dataset/upload")
    def dataset_upload():
        class_name = request.form.get("class", "")
        files = request.files.getlist("files")
        if not files:
            return jsonify({"error": "Choose at least one image"}), 400
        if len(files) > config_class.MAX_UPLOAD_FILES:
            return jsonify({"error": f"Upload up to {config_class.MAX_UPLOAD_FILES} images at a time"}), 400
        saved, errors = [], []
        for upload in files:
            try:
                saved.append(dataset.save(
                    class_name, upload.read(config_class.MAX_IMAGE_BYTES + 1),
                    upload.filename or "image.jpg", request.form.get("session", "") or None
                ))
            except ValueError as exc:
                errors.append({"name": upload.filename, "error": str(exc)})
        status = 200 if saved else 400
        return jsonify({"saved": saved, "errors": errors, "count": len(saved)}), status

    @app.post("/api/dataset/capture")
    def dataset_capture():
        upload = request.files.get("image")
        class_name = request.form.get("class", "")
        if upload is None:
            return jsonify({"error": "No captured image was provided"}), 400
        try:
            saved = dataset.save(
                class_name, upload.read(config_class.MAX_IMAGE_BYTES + 1), "webcam_capture.jpg",
                request.form.get("session", "") or None
            )
            return jsonify({"saved": saved})
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

    @app.post("/api/dataset/delete")
    def dataset_delete():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"error": "Expected a JSON object"}), 400
        try:
            result = dataset.delete(str(data.get("path", "")))
            return jsonify(result)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

    @app.get("/dataset-files/<path:relative_path>")
    def dataset_file(relative_path):
        try:
            path = dataset.resolve_for_serving(relative_path)
            return send_file(path, conditional=True, max_age=0)
        except (ValueError, FileNotFoundError):
            return jsonify({"error": "Dataset image not found"}), 404

    @app.post("/api/training/start")
    def training_start():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Expected a JSON object"}), 400
        try:
            result = training.start(payload)
            return jsonify(result), 202
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except RuntimeError as exc:
            return jsonify({"error": str(exc)}), 409

    @app.get("/api/training/status")
    def training_status():
        status = training.status()
        # Once a complete run publishes its active pointer, reload the current
        # inference model in memory. Failed/cancelled runs never reach this path.
        if status.get("state") == "completed" and inference.loaded_directory() != training.active_model_dir():
            refreshed = inference.refresh_active()
            if not refreshed.get("initialized"):
                robot.inference_failed(refreshed.get("error") or "Could not load newly trained model")
            else:
                robot.inference_failed("New trained model activated; waiting for next gesture")
        return jsonify(status)

    @app.get("/api/training/logs")
    def training_logs():
        return jsonify({"logs": training.logs()})

    @app.post("/api/training/cancel")
    def training_cancel():
        try:
            return jsonify(training.cancel())
        except (OSError, RuntimeError):
            app.logger.exception("Could not cancel training job")
            return jsonify({"error": "Could not cancel training job; see the server log for details"}), 500

    @app.get("/api/training/metrics")
    def training_metrics():
        active_dir = training.active_model_dir()
        metrics_path = active_dir / "model_metrics.json"
        if not metrics_path.exists() or metrics_path.is_symlink():
            return jsonify({"available": False, "metrics": None})
        try:
            config_path = active_dir / "model_config.json"
            resolved_config = config_path.resolve()
            if config_path.is_symlink() or active_dir.resolve() not in resolved_config.parents:
                return jsonify({"available": False, "metrics": None})
            model_config = json.loads(resolved_config.read_text(encoding="utf-8"))
            if not isinstance(model_config, dict):
                return jsonify({"available": False, "metrics": None})
            if model_config.get("classes") != config_class.CLASS_NAMES:
                return jsonify({
                    "available": False,
                    "metrics": None,
                    "message": "These results use a legacy gesture-class schema. Run training to generate current five-class metrics.",
                })
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            if not isinstance(metrics, dict) or not isinstance(metrics.get("models"), dict):
                return jsonify({"available": False, "metrics": None})
            return jsonify({"available": True, "metrics": metrics})
        except (OSError, ValueError):
            return jsonify({"available": False, "metrics": None})

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_error):
        return jsonify({"error": "Request is too large"}), 413

    return app


app = create_app()

if __name__ == "__main__":
    # Local-only by default. Do not change to 0.0.0.0 unless you understand
    # the security implications of exposing camera and training controls.
    app.run(host=Config.HOST, port=Config.PORT, debug=Config.DEBUG, threaded=True, use_reloader=False)
