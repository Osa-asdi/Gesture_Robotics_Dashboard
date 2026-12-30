import json
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from backend.train_worker import Worker


CLASSES = ["backward", "forward", "left", "right", "stop"]
LEGACY_CLASSES = ["backward", "forward", "left", "no_hand", "right", "stop"]


class TinyFeatureModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.BatchNorm1d(2),
            nn.Linear(2, 2),
            nn.BatchNorm1d(2),
        )
        self.classifier = nn.Linear(2, 2)

    def forward(self, inputs):
        return self.classifier(self.features(inputs))


class TrainingParityTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        self.worker = Worker({
            "job_id": "test-job",
            "job_dir": str(root / "job"),
            "staging_dir": str(root / "staging"),
            "final_dir": str(root / "final"),
            "classes": ["left", "right"],
        })

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_head_training_keeps_frozen_batch_norm_layers_in_eval_mode(self):
        model = TinyFeatureModel()
        for parameter in model.features.parameters():
            parameter.requires_grad = False
        optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=0.01)
        inputs = torch.tensor([[1.0, 0.0], [0.0, 1.0], [2.0, 1.0], [1.0, 2.0]])
        targets = torch.tensor([0, 1, 0, 1])
        initial_mean = model.features[0].running_mean.clone()
        loader = DataLoader(TensorDataset(inputs, targets), batch_size=2)

        self.worker.run_phase(
            model, loader, nn.CrossEntropyLoss(), training=True,
            optimizer=optimizer, frozen_feature_layers=2,
        )

        self.assertFalse(model.features[0].training)
        self.assertTrue(model.features[2].training)
        torch.testing.assert_close(model.features[0].running_mean, initial_mean)

    def test_epoch_loss_weights_partial_final_batch_by_sample_count(self):
        model = nn.Linear(1, 2)
        with torch.no_grad():
            model.weight.copy_(torch.tensor([[0.5], [-0.25]]))
            model.bias.zero_()
        inputs = torch.tensor([[0.0], [1.0], [4.0]])
        targets = torch.tensor([0, 0, 1])
        loader = DataLoader(TensorDataset(inputs, targets), batch_size=2)
        criterion = nn.CrossEntropyLoss()
        with torch.inference_mode():
            expected_loss = criterion(model(inputs), targets).item()

        actual_loss, _ = self.worker.run_phase(
            model, loader, criterion, training=False,
        )

        self.assertAlmostEqual(actual_loss, expected_loss, places=6)

    def test_empty_training_or_validation_loader_fails_explicitly(self):
        with self.assertRaisesRegex(RuntimeError, "validation data loader is empty"):
            self.worker.run_phase(
                nn.Linear(1, 2), [], nn.CrossEntropyLoss(), training=False,
            )

    def test_previous_six_class_checkpoints_are_adapted_and_metrics_invalidated(self):
        root = Path(self.temp_dir.name)
        previous = root / "previous"
        previous.mkdir()
        self.worker.classes = CLASSES
        self.worker.stage_dir.mkdir(parents=True)
        self.worker.cfg["previous_output"] = str(previous)
        (previous / "model_config.json").write_text(json.dumps({
            "classes": LEGACY_CLASSES,
        }), encoding="utf-8")
        torch.save({
            "classifier.2.weight": torch.arange(12).reshape(6, 2),
            "classifier.2.bias": torch.arange(6),
        }, previous / "custom_cnn_best.pth")

        self.worker.copy_previous()

        checkpoint = torch.load(
            self.worker.stage_dir / "custom_cnn_best.pth",
            map_location="cpu",
            weights_only=True,
        )
        self.assertEqual(checkpoint["classifier.2.weight"].shape[0], len(CLASSES))
        self.assertEqual(checkpoint["classifier.2.bias"].tolist(), [0, 1, 2, 4, 5])
        self.assertFalse(self.worker.previous_metrics_compatible)


if __name__ == "__main__":
    unittest.main()
