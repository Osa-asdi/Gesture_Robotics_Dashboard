import os
import unittest

from config import Config, ROOT_DIR


class ConfigPathTests(unittest.TestCase):
    def test_default_runtime_assets_are_inside_project_folder(self):
        configured_paths = (
            ("GESTURE_DATASET_DIR", Config.DATASET_DIR, ROOT_DIR / "gesture_dataset"),
            ("GESTURE_OUTPUT_DIR", Config.OUTPUT_DIR, ROOT_DIR / "training_output"),
            ("HAND_LANDMARKER_PATH", Config.HAND_LANDMARKER_PATH, ROOT_DIR / "hand_landmarker.task"),
        )
        for variable, actual, expected in configured_paths:
            with self.subTest(variable=variable):
                if os.environ.get(variable):
                    self.skipTest(f"{variable} explicitly overrides the project-local default")
                self.assertEqual(actual, expected.resolve())


if __name__ == "__main__":
    unittest.main()
