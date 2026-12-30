import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from backend.training import TrainingManager


class TrainingLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        self.manager = TrainingManager(
            root / "dataset",
            root / "output",
            root / "jobs",
            ["backward", "forward", "left", "right", "stop"],
            {},
        )
        self.job_id = "20261225_100000_test1234"
        self.job_dir = self.manager.jobs_dir / self.job_id
        self.job_dir.mkdir()
        self.stage_dir = self.manager.output_dir / ".staging" / self.job_id
        self.stage_dir.mkdir()
        self.progress_path = self.job_dir / "progress.json"
        self.progress_path.write_text(json.dumps({
            "state": "running", "job_id": self.job_id, "progress": 35,
        }), encoding="utf-8")
        self.process = Mock()
        self.process.poll.return_value = None
        self.manager._process = self.process
        self.manager._job_id = self.job_id

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_cancel_waits_for_worker_and_removes_staging_files(self):
        result = self.manager.cancel()
        self.process.terminate.assert_called_once()
        self.process.wait.assert_called_once_with(timeout=10)
        self.assertTrue(result["cancelled"])
        self.assertFalse(self.stage_dir.exists())
        progress = json.loads(self.progress_path.read_text(encoding="utf-8"))
        self.assertEqual(progress["state"], "cancelled")
        self.assertEqual(progress["progress"], 35)

    def test_cancel_reports_completion_if_worker_published_its_run(self):
        (self.manager.output_dir / "active_model.json").write_text(json.dumps({
            "run_id": self.job_id,
            "run_dir": f"runs/{self.job_id}",
        }), encoding="utf-8")
        result = self.manager.cancel()
        self.assertFalse(result["cancelled"])
        progress = json.loads(self.progress_path.read_text(encoding="utf-8"))
        self.assertEqual(progress["state"], "completed")
        self.assertEqual(progress["progress"], 100)

    def test_cancel_kills_and_reaps_worker_that_does_not_stop(self):
        self.process.wait.side_effect = [subprocess.TimeoutExpired("worker", 10), 0]
        result = self.manager.cancel()
        self.process.kill.assert_called_once()
        self.assertEqual(self.process.wait.call_count, 2)
        self.assertTrue(result["cancelled"])

    def test_validation_rejects_non_object_payload(self):
        with self.assertRaises(ValueError):
            self.manager._validate(["not", "an", "object"])

    def test_validation_rejects_nonfinite_and_boolean_numbers(self):
        for payload in ({"train_ratio": float("nan")}, {"epochs": True}):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                self.manager._validate(payload)

    def test_validation_rejects_fractional_integer_settings(self):
        for payload in ({"batch_size": 8.9}, {"epochs": 30.5}, {"image_size": 224.25}):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                self.manager._validate(payload)


if __name__ == "__main__":
    unittest.main()
