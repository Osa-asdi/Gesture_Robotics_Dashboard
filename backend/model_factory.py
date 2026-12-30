"""Model definitions shared by inference and training."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models


def adapt_checkpoint_classes(state_dict: dict, model_type: str,
                             source_classes: list[str], target_classes: list[str]) -> dict:
    if (len(source_classes) != len(set(source_classes))
            or len(target_classes) != len(set(target_classes))):
        raise ValueError("Checkpoint gesture classes are incompatible with the configured classes")
    if source_classes == target_classes:
        return state_dict
    if (len(source_classes) != len(target_classes) + 1
            or set(source_classes) - set(target_classes) != {"no_hand"}
            or set(source_classes) & set(target_classes) != set(target_classes)):
        raise ValueError("Checkpoint gesture classes are incompatible with the configured classes")

    layer_prefix = {
        "custom_cnn": "classifier.2",
        "mobilenet": "classifier.1",
    }.get(model_type)
    if layer_prefix is None:
        raise ValueError(f"Unsupported model type: {model_type}")

    indices = [source_classes.index(name) for name in target_classes]
    adapted = dict(state_dict)
    for suffix in ("weight", "bias"):
        key = f"{layer_prefix}.{suffix}"
        value = adapted.get(key)
        if value is None or value.shape[0] != len(source_classes):
            raise ValueError(f"Checkpoint output layer does not match its gesture classes: {key}")
        adapted[key] = value[indices]
    return adapted


class CustomCNN(nn.Module):
    """Must stay architecture-compatible with the existing training script."""

    def __init__(self, number_of_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.30), nn.Linear(256, number_of_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def create_mobilenet(number_of_classes: int, pretrained: bool = False):
    model = models.mobilenet_v2(weights=None)
    if pretrained:
        # Offline-only: load the official torchvision weights from its local
        # cache. Never trigger an implicit network download during training.
        weights = models.MobileNet_V2_Weights.DEFAULT
        cached_weights = Path(torch.hub.get_dir()) / "checkpoints" / Path(weights.url).name
        if not cached_weights.is_file():
            raise FileNotFoundError(
                "The ImageNet MobileNetV2 weights are not present in the local "
                f"torchvision cache: {cached_weights}. Add this weights file to "
                "the cache before running offline MobileNetV2 training."
            )
        try:
            state = torch.load(cached_weights, map_location="cpu", weights_only=True)
        except TypeError:
            state = torch.load(cached_weights, map_location="cpu")
        model.load_state_dict(state)
    input_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(input_features, number_of_classes)
    return model


def create_model(model_type: str, number_of_classes: int, pretrained: bool = False):
    if model_type == "custom_cnn":
        return CustomCNN(number_of_classes)
    if model_type == "mobilenet":
        return create_mobilenet(number_of_classes, pretrained=pretrained)
    raise ValueError(f"Unsupported model type: {model_type}")
