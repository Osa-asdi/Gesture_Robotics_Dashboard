"""Isolated CPU training worker. Writes to a staging folder and publishes only
when the complete requested run succeeds. Existing active checkpoints remain
untouched after any failure or cancellation.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .model_factory import CustomCNN, adapt_checkpoint_classes, create_mobilenet


class GestureDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image:
            image = image.convert("RGB")
        return self.transform(image), label


def atomic_json(path: Path, payload: dict):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temp, path)


class Worker:
    def __init__(self, config: dict):
        self.cfg = config
        self.job_dir = Path(config["job_dir"])
        self.stage_dir = Path(config["staging_dir"])
        self.final_dir = Path(config["final_dir"])
        self.progress_path = self.job_dir / "progress.json"
        self.classes = config["classes"]
        self.class_to_idx = {name: index for index, name in enumerate(self.classes)}
        self.total_steps = 1
        self.completed_steps = 0
        self.previous_metrics_compatible = False
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        torch.manual_seed(42)
        np.random.seed(42)
        random.seed(42)
        self.device = torch.device("cpu")

    def update(self, state="running", message="", **fields):
        payload = {
            "state": state,
            "job_id": self.cfg["job_id"],
            "message": message,
            "progress": min(99, int(self.completed_steps / max(1, self.total_steps) * 100)),
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            **fields,
        }
        atomic_json(self.progress_path, payload)

    def load_samples(self):
        root = Path(self.cfg["dataset_dir"]).resolve()
        samples, labels, groups = [], [], []
        counts = {name: 0 for name in self.classes}
        for class_name in self.classes:
            folder = root / class_name
            resolved_folder = folder.resolve()
            if folder.is_symlink() or root not in resolved_folder.parents or not resolved_folder.is_dir():
                raise RuntimeError(f"Dataset class folder is missing: {folder}")
            for path in sorted(resolved_folder.rglob("*")):
                if path.is_symlink():
                    raise RuntimeError(f"Dataset contains a symbolic link: {path}")
                if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                    resolved_path = path.resolve()
                    if root not in resolved_path.parents:
                        raise RuntimeError(f"Dataset image is outside the configured root: {path}")
                    try:
                        with Image.open(path) as im:
                            im.verify()
                    except Exception:
                        print(f"Skipping unreadable image: {path}", flush=True)
                        continue
                    relative = path.relative_to(folder)
                    group = relative.parts[0] if len(relative.parts) > 1 else None
                    samples.append((str(resolved_path), self.class_to_idx[class_name]))
                    labels.append(self.class_to_idx[class_name])
                    groups.append(group)
                    counts[class_name] += 1
        missing = [name for name, count in counts.items() if count < 10]
        if missing:
            raise RuntimeError("At least 10 valid images are required per class. Add images to: " + ", ".join(missing))
        print("Dataset counts: " + ", ".join(f"{k}={v}" for k, v in counts.items()), flush=True)
        return samples, np.asarray(labels), groups, counts

    def split_samples(self, samples, labels, groups):
        train_ratio = float(self.cfg["train_ratio"])
        val_ratio = float(self.cfg["val_ratio"])
        test_ratio = 1.0 - train_ratio - val_ratio
        indices = np.arange(len(samples))
        if self.cfg["split_mode"] == "random":
            try:
                train_idx, remainder = train_test_split(
                    indices, test_size=(1.0 - train_ratio), random_state=42, stratify=labels
                )
                remainder_labels = labels[remainder]
                val_fraction = val_ratio / (val_ratio + test_ratio)
                val_idx, test_idx = train_test_split(
                    remainder, test_size=(1.0 - val_fraction), random_state=42, stratify=remainder_labels
                )
            except ValueError as exc:
                raise RuntimeError(f"Could not create a stratified split: {exc}") from exc
        else:
            if any(group is None for group in groups):
                raise RuntimeError("Session split requires images inside session subfolders (class/session/image.jpg).")
            group_arr = np.asarray(groups)
            if len(set(group_arr)) < 3:
                raise RuntimeError("Session split requires at least three distinct session folder names.")
            found = None
            for seed in range(42, 342):
                try:
                    first = GroupShuffleSplit(n_splits=1, test_size=test_ratio, random_state=seed)
                    train_val_pos, test_pos = next(first.split(indices, labels, group_arr))
                    second = GroupShuffleSplit(
                        n_splits=1, test_size=val_ratio / (train_ratio + val_ratio), random_state=seed + 1000
                    )
                    train_pos, val_pos = next(second.split(
                        train_val_pos, labels[train_val_pos], group_arr[train_val_pos]
                    ))
                    train_idx = train_val_pos[train_pos]
                    val_idx = train_val_pos[val_pos]
                    test_idx = test_pos
                    required = set(range(len(self.classes)))
                    if all(set(labels[idx].tolist()) == required for idx in (train_idx, val_idx, test_idx)):
                        found = (train_idx, val_idx, test_idx)
                        break
                except (ValueError, StopIteration):
                    continue
            if found is None:
                raise RuntimeError(
                    f"Could not find a session-based split containing all {len(self.classes)} "
                    "gesture classes in train, validation and test. Add more balanced "
                    "recording sessions or use Random split."
                )
            train_idx, val_idx, test_idx = found

        result = {
            "train": [samples[int(i)][0] for i in train_idx],
            "validation": [samples[int(i)][0] for i in val_idx],
            "test": [samples[int(i)][0] for i in test_idx],
        }
        for split, idx in (("train", train_idx), ("validation", val_idx), ("test", test_idx)):
            unique = set(labels[idx].tolist())
            if unique != set(range(len(self.classes))):
                raise RuntimeError(f"The {split} split does not contain all classes. Add more balanced data.")
        atomic_json(self.stage_dir / "dataset_split.json", {
            "mode": self.cfg["split_mode"],
            "ratios": {"train": train_ratio, "validation": val_ratio, "test": test_ratio},
            "counts": {"train": len(train_idx), "validation": len(val_idx), "test": len(test_idx)},
            "files": result,
        })
        return train_idx, val_idx, test_idx

    def make_loaders(self, samples, train_idx, val_idx, test_idx):
        size = int(self.cfg["image_size"])
        mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
        train_transform = transforms.Compose([
            transforms.Resize((size, size)),
            transforms.RandomAffine(degrees=5, translate=(0.05, 0.05), scale=(0.95, 1.05)),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10),
            transforms.ToTensor(), transforms.Normalize(mean=mean, std=std),
        ])
        eval_transform = transforms.Compose([
            transforms.Resize((size, size)), transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])
        batch = int(self.cfg["batch_size"])
        make = lambda idx, tf: DataLoader(
            GestureDataset([samples[int(i)] for i in idx], tf), batch_size=batch,
            shuffle=(tf is train_transform), num_workers=0, pin_memory=False
        )
        return make(train_idx, train_transform), make(val_idx, eval_transform), make(test_idx, eval_transform), mean, std

    def run_phase(self, model, loader, criterion, training, optimizer=None,
                  frozen_feature_layers=0):
        if training:
            model.train()
            if frozen_feature_layers > 0 and hasattr(model, "features"):
                model.features[:frozen_feature_layers].eval()
        else:
            model.eval()

        total_loss = 0.0
        total_correct = 0
        total_images = 0
        with torch.set_grad_enabled(training):
            for images, targets in loader:
                images = images.to(self.device)
                targets = targets.to(self.device)
                if training:
                    optimizer.zero_grad(set_to_none=True)
                logits = model(images)
                loss = criterion(logits, targets)
                if training:
                    loss.backward()
                    optimizer.step()

                batch_size = targets.size(0)
                total_loss += float(loss.item()) * batch_size
                total_correct += int((logits.argmax(1) == targets).sum().item())
                total_images += batch_size

        if total_images == 0:
            phase_name = "training" if training else "validation"
            raise RuntimeError(f"The {phase_name} data loader is empty")
        return total_loss / total_images, total_correct / total_images

    def train_loop(self, model, train_loader, val_loader, optimizer, scheduler, checkpoint_name,
                   model_name, phase, epochs, patience, frozen_feature_layers=0):
        criterion = nn.CrossEntropyLoss()
        best_accuracy, best_loss, best_epoch = -1.0, float("inf"), 0
        best_early_stop_loss = float("inf")
        best_state = None
        no_improve = 0
        history = []
        for epoch in range(1, epochs + 1):
            train_loss, train_acc = self.run_phase(
                model, train_loader, criterion, training=True, optimizer=optimizer,
                frozen_feature_layers=frozen_feature_layers,
            )
            val_loss, val_acc = self.run_phase(
                model, val_loader, criterion, training=False,
            )
            current_lrs = [float(group["lr"]) for group in optimizer.param_groups]
            record = {
                "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                "train_accuracy": train_acc, "val_accuracy": val_acc,
                "learning_rates": current_lrs,
            }
            history.append(record)
            scheduler.step(val_loss)
            print(
                f"{model_name} / {phase} epoch {epoch}/{epochs} | "
                f"train loss {train_loss:.4f} | val loss {val_loss:.4f} | val acc {val_acc:.4f}",
                flush=True,
            )
            self.completed_steps += 1
            self.update(
                state="running", message=f"Training {model_name.replace('_', ' ')} · {phase}",
                model=model_name, phase=phase, epoch=epoch, epochs=epochs,
                train_loss=train_loss, val_loss=val_loss, train_accuracy=train_acc,
                val_accuracy=val_acc, history=history,
            )
            improved = val_acc > best_accuracy or (
                np.isclose(val_acc, best_accuracy) and val_loss < best_loss
            )
            if improved:
                best_accuracy, best_loss, best_epoch = val_acc, val_loss, epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                torch.save(best_state, self.stage_dir / checkpoint_name)

            # Early stopping monitors validation loss independently from the
            # best-checkpoint tie-break rule (matching the supplied training flow).
            if val_loss < best_early_stop_loss - 1e-4:
                best_early_stop_loss = val_loss
                no_improve = 0
            else:
                no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping {model_name} after epoch {epoch}.", flush=True)
                break
        if best_state is None:
            raise RuntimeError(f"Training produced no valid checkpoint for {model_name}")
        model.load_state_dict(best_state)
        atomic_json(self.stage_dir / f"{model_name}_{phase}_history.json", {
            "history": history, "best_epoch": best_epoch,
            "best_validation_accuracy": best_accuracy, "best_validation_loss": best_loss,
        })
        return model, history, {"best_epoch": best_epoch, "best_validation_accuracy": best_accuracy,
                                "best_validation_loss": best_loss}

    def evaluate(self, model, loader):
        model.eval()
        true, pred = [], []
        timings = []
        with torch.inference_mode():
            for images, targets in loader:
                start = time.perf_counter()
                logits = model(images.to(self.device))
                timings.append(time.perf_counter() - start)
                true.extend(targets.tolist())
                pred.extend(logits.argmax(1).cpu().tolist())
        report = classification_report(true, pred, labels=list(range(len(self.classes))),
                                       target_names=self.classes, output_dict=True, zero_division=0)
        return {
            "accuracy": float(accuracy_score(true, pred)),
            "balanced_accuracy": float(balanced_accuracy_score(true, pred)),
            "inference_ms_per_image": float(sum(timings) * 1000 / len(true)) if true else 0.0,
            "classification_report": report,
            "confusion_matrix": confusion_matrix(true, pred, labels=list(range(len(self.classes)))).tolist(),
        }

    def copy_previous(self):
        previous = Path(self.cfg["previous_output"])
        if previous.is_dir() and previous.resolve() != self.stage_dir.resolve():
            config = previous / "model_config.json"
            if not config.is_file() or config.is_symlink() or previous.resolve() not in config.resolve().parents:
                print("Previous model config is unavailable; old checkpoints will not be carried forward.", flush=True)
                return
            try:
                previous_config = json.loads(config.read_text(encoding="utf-8"))
                source_classes = previous_config["classes"]
                if not isinstance(source_classes, list) or not all(
                    isinstance(name, str) for name in source_classes
                ):
                    raise ValueError("Previous model config has invalid gesture classes")
                self.previous_metrics_compatible = source_classes == self.classes
                shutil.copy2(config, self.stage_dir / "previous_model_config.json")
                model_types = {
                    "custom_cnn_best.pth": "custom_cnn",
                    "mobilenetv2_best.pth": "mobilenet",
                    "mobilenetv2_head_best.pth": "mobilenet",
                }
                for filename, model_type in model_types.items():
                    path = previous / filename
                    if not path.is_file() or path.is_symlink() or previous.resolve() not in path.resolve().parents:
                        continue
                    try:
                        state = torch.load(path, map_location="cpu", weights_only=True)
                    except TypeError:
                        state = torch.load(path, map_location="cpu")
                    state = adapt_checkpoint_classes(
                        state, model_type, source_classes, self.classes,
                    )
                    torch.save(state, self.stage_dir / filename)
            except (OSError, KeyError, TypeError, ValueError) as exc:
                raise RuntimeError(f"Could not reuse previous model files safely: {exc}") from exc

    def run(self):
        self.stage_dir.mkdir(parents=True, exist_ok=True)
        self.copy_previous()
        self.update(message="Reading image dataset")
        samples, labels, groups, counts = self.load_samples()
        train_idx, val_idx, test_idx = self.split_samples(samples, labels, groups)
        train_loader, val_loader, test_loader, mean, std = self.make_loaders(
            samples, train_idx, val_idx, test_idx
        )
        selected = self.cfg["model_choice"]
        cnn_epochs = int(self.cfg["epochs"])
        head_epochs = int(self.cfg["mobilenet_head_epochs"])
        fine_epochs = int(self.cfg["mobilenet_finetune_epochs"])
        self.total_steps = (
            (cnn_epochs if selected in {"custom_cnn", "both"} else 0) +
            ((head_epochs + fine_epochs) if selected in {"mobilenet", "both"} else 0)
        )
        self.completed_steps = 0
        metrics = {}
        histories = {}
        cnn_patience = int(self.cfg["patience"])
        mobilenet_patience = int(self.cfg["mobilenet_patience"])

        if selected in {"custom_cnn", "both"}:
            self.update(message="Initializing Custom CNN", model="custom_cnn", phase="train")
            model = CustomCNN(len(self.classes)).to(self.device)
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=self.cfg["cnn_learning_rate"], weight_decay=self.cfg["weight_decay"]
            )
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", factor=0.5, patience=2, threshold=1e-4, min_lr=1e-7
            )
            model, history, summary = self.train_loop(
                model, train_loader, val_loader, optimizer, scheduler,
                "custom_cnn_best.pth", "custom_cnn", "training", cnn_epochs, cnn_patience
            )
            histories["custom_cnn"] = history
            metrics["custom_cnn"] = {"training": summary, "test": self.evaluate(model, test_loader)}

        if selected in {"mobilenet", "both"}:
            self.update(message="Loading ImageNet-pretrained MobileNetV2", model="mobilenet", phase="head")
            model = create_mobilenet(len(self.classes), pretrained=True).to(self.device)
            for parameter in model.features.parameters():
                parameter.requires_grad = False
            for parameter in model.classifier.parameters():
                parameter.requires_grad = True
            optimizer = torch.optim.AdamW(
                model.classifier.parameters(), lr=self.cfg["mobilenet_head_learning_rate"],
                weight_decay=self.cfg["weight_decay"]
            )
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", factor=0.5, patience=2, threshold=1e-4, min_lr=1e-7
            )
            model, head_history, head_summary = self.train_loop(
                model, train_loader, val_loader, optimizer, scheduler,
                "mobilenetv2_head_best.pth", "mobilenetv2", "head", head_epochs,
                mobilenet_patience, frozen_feature_layers=len(model.features)
            )
            histories["mobilenetv2_head"] = head_history

            # Fine-tune the final three feature blocks and classifier with
            # separate, lower learning rates, matching the supplied pipeline.
            for parameter in model.features.parameters():
                parameter.requires_grad = False
            for block in model.features[-3:]:
                for parameter in block.parameters():
                    parameter.requires_grad = True
            optimizer = torch.optim.AdamW([
                {"params": [p for p in model.features.parameters() if p.requires_grad],
                 "lr": self.cfg["mobilenet_backbone_learning_rate"]},
                {"params": model.classifier.parameters(),
                 "lr": self.cfg["mobilenet_classifier_learning_rate"]},
            ], weight_decay=self.cfg["weight_decay"])
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", factor=0.5, patience=2, threshold=1e-4, min_lr=1e-7
            )
            model, fine_history, fine_summary = self.train_loop(
                model, train_loader, val_loader, optimizer, scheduler,
                "mobilenetv2_best.pth", "mobilenetv2", "fine_tune", fine_epochs,
                mobilenet_patience, frozen_feature_layers=len(model.features) - 3
            )
            histories["mobilenetv2"] = fine_history
            metrics["mobilenet"] = {
                "head_training": head_summary,
                "fine_tuning": fine_summary,
                "test": self.evaluate(model, test_loader),
            }

        # Carry forward untouched models and their last evaluation metrics if
        # the user trained only one model. Their checkpoint bytes remain the
        # copied previous version; only selected models receive fresh weights.
        previous_metrics_path = Path(self.cfg["previous_output"]) / "model_metrics.json"
        previous_histories = {}
        if (self.previous_metrics_compatible and previous_metrics_path.exists()
                and not previous_metrics_path.is_symlink()):
            try:
                previous_metrics = json.loads(previous_metrics_path.read_text(encoding="utf-8"))
                for model_name, model_metrics in previous_metrics.get("models", {}).items():
                    metrics.setdefault(model_name, model_metrics)
                previous_histories = previous_metrics.get("histories", {})
                for history_name, history in previous_histories.items():
                    histories.setdefault(history_name, history)
            except (OSError, ValueError):
                pass

        model_config = {
            "classes": self.classes,
            "class_to_idx": self.class_to_idx,
            "class_to_command": self.cfg["class_to_command"],
            "image_size": int(self.cfg["image_size"]),
            "input_color": "RGB",
            "normalization_mean": mean,
            "normalization_std": std,
            "training_device": "cpu",
            "split_mode": self.cfg["split_mode"],
            "training_parameters": {k: v for k, v in self.cfg.items() if k in {
                "image_size", "batch_size", "epochs", "mobilenet_head_epochs", "mobilenet_finetune_epochs",
                "patience", "mobilenet_patience", "train_ratio", "val_ratio",
                "test_ratio", "split_mode", "cnn_learning_rate", "mobilenet_head_learning_rate",
                "mobilenet_backbone_learning_rate", "mobilenet_classifier_learning_rate", "weight_decay"
            }},
            "trained_at": datetime.now().isoformat(timespec="seconds"),
        }
        # If a previous config exists, preserve its optional metadata but
        # always make class/preprocessing/command fields explicit and current.
        prior_cfg = self.stage_dir / "previous_model_config.json"
        if prior_cfg.exists():
            try:
                prior = json.loads(prior_cfg.read_text(encoding="utf-8"))
                prior.update(model_config)
                model_config = prior
            except (OSError, ValueError):
                pass
        atomic_json(self.stage_dir / "model_config.json", model_config)
        atomic_json(self.stage_dir / "model_metrics.json", {
            "dataset_counts": counts,
            "split_counts": {"train": len(train_idx), "validation": len(val_idx), "test": len(test_idx)},
            "models": metrics,
            "histories": histories,
        })
        atomic_json(self.stage_dir / "model_comparison.json", metrics)

        # Publish a complete immutable run, then atomically switch the pointer.
        self.final_dir.parent.mkdir(parents=True, exist_ok=True)
        if self.final_dir.exists():
            shutil.rmtree(self.final_dir)
        os.replace(self.stage_dir, self.final_dir)
        output_root = Path(self.cfg["output_root"])
        pointer_tmp = output_root / "active_model.json.tmp"
        pointer_tmp.write_text(json.dumps({
            "run_id": self.cfg["job_id"],
            "run_dir": self.final_dir.relative_to(output_root).as_posix(),
            "activated_at": datetime.now().isoformat(timespec="seconds"),
        }, indent=2), encoding="utf-8")
        os.replace(pointer_tmp, output_root / "active_model.json")
        self.completed_steps = self.total_steps
        self.update(state="completed", message="Training completed. New model version is active.", progress=100,
                    metrics=metrics, run_dir=self.final_dir.relative_to(output_root).as_posix())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    worker = Worker(config)
    try:
        worker.run()
    except Exception as exc:
        traceback.print_exc()
        try:
            worker.update(state="failed", message=str(exc), error=traceback.format_exc())
        finally:
            if worker.stage_dir.exists():
                shutil.rmtree(worker.stage_dir)
        sys.exit(1)


if __name__ == "__main__":
    main()
