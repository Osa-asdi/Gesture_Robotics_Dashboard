import json
import tempfile
import unittest
from pathlib import Path

import torch

from backend.inference import InferenceService
from backend.model_factory import adapt_checkpoint_classes


CLASSES = ["backward", "forward", "left", "right", "stop"]
LEGACY_CLASSES = ["backward", "forward", "left", "no_hand", "right", "stop"]


class ModelPathTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.output = self.root / "output"
        self.output.mkdir()
        self.service = InferenceService(
            self.output, self.root / "hand_landmarker.task", CLASSES, {}
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def write_config(self, directory, payload):
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "model_config.json").write_text(json.dumps(payload), encoding="utf-8")

    def test_active_model_pointer_cannot_escape_output_directory(self):
        outside = self.root / "outside"
        self.write_config(outside, {"classes": CLASSES})
        (self.output / "active_model.json").write_text(json.dumps({
            "run_dir": "../outside",
        }), encoding="utf-8")
        self.assertEqual(self.service._active_directory(), self.output)

    def test_malformed_active_pointer_falls_back_without_crashing_status(self):
        (self.output / "active_model.json").write_text("[]", encoding="utf-8")
        self.assertEqual(self.service._active_directory(), self.output)
        self.assertFalse(self.service.status()["available_models"]["mobilenet"])

    def test_model_config_must_keep_the_configured_gesture_classes(self):
        self.write_config(self.output, {"classes": ["forward"]})
        with self.assertRaisesRegex(ValueError, "gesture classes"):
            self.service._read_model_config()

    def test_model_config_accepts_legacy_classifier_with_detector_no_hand_output(self):
        self.write_config(self.output, {
            "classes": LEGACY_CLASSES,
            "class_to_idx": {name: index for index, name in enumerate(LEGACY_CLASSES)},
        })

        self.service._read_model_config()

        self.assertEqual(self.service.classes, CLASSES)
        self.assertEqual(self.service._checkpoint_classes, LEGACY_CLASSES)

    def test_model_config_rejects_class_index_order_mismatch(self):
        self.write_config(self.output, {
            "classes": CLASSES,
            "class_to_idx": {name: index for index, name in enumerate(reversed(CLASSES))},
        })
        with self.assertRaisesRegex(ValueError, "class_to_idx"):
            self.service._read_model_config()

    def test_detector_no_hand_state_has_zero_confidence_without_a_no_hand_class(self):
        self.service._active_class = "no_hand"

        self.assertEqual(self.service._active_class_confidence([0.1, 0.6, 0.1, 0.1, 0.1]), 0.0)

    def test_legacy_checkpoint_output_rows_drop_only_detector_no_hand(self):
        state = {
            "classifier.1.weight": torch.arange(12).reshape(6, 2),
            "classifier.1.bias": torch.arange(6),
            "features.0.weight": torch.ones(1),
        }

        adapted = adapt_checkpoint_classes(state, "mobilenet", LEGACY_CLASSES, CLASSES)

        self.assertEqual(adapted["classifier.1.weight"].shape[0], len(CLASSES))
        self.assertEqual(adapted["classifier.1.bias"].tolist(), [0, 1, 2, 4, 5])
        self.assertEqual(state["classifier.1.bias"].tolist(), [0, 1, 2, 3, 4, 5])
        self.assertIs(adapted["features.0.weight"], state["features.0.weight"])

    def test_legacy_checkpoint_class_adaptation_supports_custom_cnn_head(self):
        state = {
            "classifier.2.weight": torch.arange(18).reshape(6, 3),
            "classifier.2.bias": torch.arange(6),
        }

        adapted = adapt_checkpoint_classes(state, "custom_cnn", LEGACY_CLASSES, CLASSES)

        self.assertEqual(adapted["classifier.2.weight"].shape, (5, 3))
        self.assertEqual(adapted["classifier.2.bias"].tolist(), [0, 1, 2, 4, 5])

    def test_inference_loads_legacy_checkpoint_into_five_class_runtime(self):
        self.write_config(self.output, {
            "classes": LEGACY_CLASSES,
            "class_to_idx": {name: index for index, name in enumerate(LEGACY_CLASSES)},
        })
        torch.save({
            "classifier.2.weight": torch.arange(12, dtype=torch.float32).reshape(6, 2),
            "classifier.2.bias": torch.arange(6, dtype=torch.float32),
        }, self.output / "custom_cnn_best.pth")

        class LegacyHeadModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.classifier = torch.nn.Sequential(
                    torch.nn.Flatten(), torch.nn.Dropout(), torch.nn.Linear(2, 5),
                )

        class StubTransforms:
            Compose = staticmethod(lambda operations: operations)
            Resize = staticmethod(lambda size: ("resize", size))
            ToTensor = staticmethod(lambda: "tensor")
            Normalize = staticmethod(lambda mean, std: ("normalize", mean, std))

        self.service._read_model_config()
        self.service._torch = torch
        self.service._device = torch.device("cpu")
        self.service._create_model = lambda *_args, **_kwargs: LegacyHeadModel()
        self.service._adapt_checkpoint_classes = adapt_checkpoint_classes
        self.service._transforms = StubTransforms

        self.service._load_model("custom_cnn")

        self.assertEqual(self.service.classes, CLASSES)
        self.assertEqual(
            self.service._model.classifier[2].bias.detach().tolist(),
            [0.0, 1.0, 2.0, 4.0, 5.0],
        )

    def test_checkpoint_adaptation_rejects_unexpected_class_changes(self):
        with self.assertRaisesRegex(ValueError, "incompatible"):
            adapt_checkpoint_classes(
                {"classifier.1.weight": torch.zeros(6, 2), "classifier.1.bias": torch.zeros(6)},
                "mobilenet",
                ["backward", "forward", "left", "unknown", "right", "stop"],
                CLASSES,
            )

    def test_model_config_rejects_invalid_preprocessing_values(self):
        self.write_config(self.output, {
            "classes": CLASSES,
            "image_size": 0,
        })
        with self.assertRaisesRegex(ValueError, "image_size"):
            self.service._read_model_config()

    def test_model_config_symlink_cannot_read_outside_directory(self):
        outside = self.root / "external-config.json"
        outside.write_text(json.dumps({"classes": CLASSES}), encoding="utf-8")
        config_path = self.output / "model_config.json"
        try:
            config_path.symlink_to(outside)
        except (OSError, NotImplementedError) as exc:
            self.skipTest(f"File symlinks are unavailable: {exc}")
        with self.assertRaisesRegex(ValueError, "outside"):
            self.service._read_model_config()


if __name__ == "__main__":
    unittest.main()
