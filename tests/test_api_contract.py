import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.inference import InferenceService
from config import Config

with patch.object(InferenceService, "initialize", return_value={"initialized": False}):
    from app import create_app


class ApiContractTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        test_config = type("TestConfig", (Config,), {
            "TESTING": True,
            "DATASET_DIR": root / "dataset",
            "OUTPUT_DIR": root / "output",
            "JOBS_DIR": root / "jobs",
            "RUNS_DIR": root / "output" / "runs",
            "STAGING_DIR": root / "output" / ".staging",
            "HAND_LANDMARKER_PATH": root / "missing.task",
        })
        with patch.object(InferenceService, "initialize", return_value={"initialized": False}):
            self.app = create_app(test_config)
        self.client = self.app.test_client()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_mutation_routes_reject_invalid_json_shapes_and_boolean_types(self):
        self.assertEqual(self.client.post("/api/training/start", json=["invalid"]).status_code, 400)
        response = self.client.post("/api/emergency-stop", json={"active": "false"})
        self.assertEqual(response.status_code, 400)
        self.assertIn("boolean", response.get_json()["error"])

    def test_mutation_routes_reject_cross_scheme_origins(self):
        response = self.client.post(
            "/api/emergency-stop",
            json={"active": True},
            headers={"Origin": "https://localhost"},
        )
        self.assertEqual(response.status_code, 403)

    def test_camera_stop_only_closes_the_matching_session(self):
        first = self.client.post("/api/camera/start").get_json()["camera_session"]
        second = self.client.post("/api/camera/start").get_json()["camera_session"]

        missing_session = self.client.post("/api/camera/stop")
        self.assertEqual(missing_session.status_code, 400)
        self.assertTrue(self.client.get("/api/robot/state").get_json()["camera_active"])

        stale_stop = self.client.post("/api/camera/stop", json={"camera_session": first})
        self.assertTrue(stale_stop.get_json()["camera_active"])
        self.assertTrue(self.client.get("/api/robot/state").get_json()["camera_active"])

        current_stop = self.client.post("/api/camera/stop", json={"camera_session": second})
        self.assertFalse(current_stop.get_json()["camera_active"])
        self.assertFalse(self.client.get("/api/robot/state").get_json()["camera_active"])

    def test_idle_camera_session_expires_after_frame_watchdog(self):
        self.client.post("/api/camera/start")
        robot = self.app.extensions["gesture_services"]["robot"]
        robot._last_frame_at -= robot.watchdog_seconds + 1

        self.assertFalse(self.client.get("/api/robot/state").get_json()["camera_active"])

    def test_inference_rejects_frames_from_an_inactive_camera_session(self):
        response = self.client.post(
            "/api/infer",
            data={
                "camera_session": "stale-session",
                "frame": (io.BytesIO(b"frame-data"), "frame.jpg"),
            },
        )
        self.assertEqual(response.status_code, 409)

    def test_dataset_filter_rejects_unknown_gesture(self):
        response = self.client.get("/api/dataset?class=unknown")
        self.assertEqual(response.status_code, 400)

    def test_training_metrics_hide_legacy_class_schema(self):
        output = self.app.extensions["gesture_services"]["training"].output_dir
        (output / "model_config.json").write_text(json.dumps({
            "classes": ["backward", "forward", "left", "no_hand", "right", "stop"],
        }), encoding="utf-8")
        (output / "model_metrics.json").write_text(json.dumps({
            "models": {"custom_cnn": {"test": {"accuracy": 1.0}}},
        }), encoding="utf-8")

        response = self.client.get("/api/training/metrics")

        self.assertFalse(response.get_json()["available"])
        self.assertIsNone(response.get_json()["metrics"])
        self.assertIn("legacy", response.get_json()["message"])


if __name__ == "__main__":
    unittest.main()
