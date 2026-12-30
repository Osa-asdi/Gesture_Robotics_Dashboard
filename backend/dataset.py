"""Safe dataset browsing, image validation, uploads, captures and deletion."""
from __future__ import annotations

import io
import os
import uuid
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

from PIL import Image, UnidentifiedImageError
from werkzeug.utils import secure_filename


class DatasetService:
    def __init__(self, dataset_dir: Path, classes: list[str], allowed_exts: set[str], max_bytes: int):
        self.root = Path(dataset_dir).resolve()
        self.classes = list(classes)
        self.allowed_exts = set(allowed_exts)
        self.max_bytes = max_bytes
        self.root.mkdir(parents=True, exist_ok=True)
        for name in self.classes:
            (self.root / name).mkdir(exist_ok=True)

    def _class_dir(self, class_name: str) -> Path:
        if class_name not in self.classes:
            raise ValueError("Unknown gesture class")
        candidate = self.root / class_name
        path = candidate.resolve()
        if self._has_symlink_component(candidate) or self.root not in path.parents:
            raise ValueError("Invalid class path")
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _has_symlink_component(self, path: Path) -> bool:
        current = path
        while current != self.root and self.root in current.parents:
            if current.is_symlink():
                return True
            current = current.parent
        return False

    def _validate_image(self, data: bytes, filename: str):
        if not data or len(data) > self.max_bytes:
            raise ValueError("Image is empty or exceeds the upload size limit")
        ext = Path(filename).suffix.lower()
        if ext not in self.allowed_exts:
            raise ValueError("Unsupported image extension")
        try:
            with Image.open(io.BytesIO(data)) as image:
                image.verify()
            with Image.open(io.BytesIO(data)) as image:
                if image.width < 32 or image.height < 32:
                    raise ValueError("Image is too small (minimum 32 × 32 pixels)")
                if (image.width > 4096 or image.height > 4096
                        or image.width * image.height > 16_000_000):
                    raise ValueError("Image dimensions are too large")
                image.convert("RGB")
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
            raise ValueError("The selected file is not a valid image") from exc
        return ext

    def save(self, class_name: str, data: bytes, filename: str, session_name: str | None = None) -> dict:
        folder = self._class_dir(class_name)
        if session_name:
            safe_session = secure_filename(session_name.strip())[:64]
            if not safe_session or safe_session in {".", ".."}:
                raise ValueError("Session ID contains no usable characters")
            candidate = folder / safe_session
            folder = candidate.resolve()
            if self._has_symlink_component(candidate) or self.root not in folder.parents:
                raise ValueError("Invalid session path")
            folder.mkdir(parents=True, exist_ok=True)
        ext = self._validate_image(data, filename)
        safe_stem = Path(secure_filename(Path(filename).stem) or "gesture").stem[:48]
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        destination = folder / f"{stamp}_{uuid.uuid4().hex[:8]}_{safe_stem}{ext}"
        destination.write_bytes(data)
        return self._serialize(destination)

    def list_images(self, class_filter: str | None = None) -> dict:
        if class_filter and class_filter not in self.classes:
            raise ValueError("Unknown gesture class")
        images = []
        counts = {name: 0 for name in self.classes}
        for class_name in self.classes:
            folder = self._class_dir(class_name)
            for current, directories, filenames in os.walk(folder, followlinks=False):
                current_path = Path(current)
                directories[:] = sorted(
                    name for name in directories if not (current_path / name).is_symlink()
                )
                for filename in sorted(filenames):
                    path = current_path / filename
                    if path.is_symlink() or path.suffix.lower() not in self.allowed_exts:
                        continue
                    counts[class_name] += 1
                    if class_filter and class_name != class_filter:
                        continue
                    images.append(self._serialize(path))
        images.sort(key=lambda item: item["name"], reverse=True)
        return {"classes": self.classes, "counts": counts, "total": sum(counts.values()), "images": images}

    def _serialize(self, path: Path) -> dict:
        resolved = path.resolve()
        if (self.root not in resolved.parents or not path.is_file()
                or self._has_symlink_component(path)):
            raise ValueError("Image path is outside the dataset")
        relative = resolved.relative_to(self.root).as_posix()
        stat = path.stat()
        class_name = relative.split("/", 1)[0]
        return {
            "path": relative,
            "name": path.name,
            "class_name": class_name,
            "url": f"/dataset-files/{quote(relative, safe='/')}",
            "size": stat.st_size,
            "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
        }

    def delete(self, relative_path: str):
        # Resolve and verify containment; never trust path components from a request.
        normalized = relative_path.replace("\\", "/") if isinstance(relative_path, str) else ""
        if not normalized or normalized.split("/", 1)[0] not in self.classes:
            raise ValueError("Image not found or invalid gesture class")
        candidate = self.root / relative_path
        target = candidate.resolve()
        if (self.root not in target.parents or not target.is_file()
                or self._has_symlink_component(candidate)):
            raise ValueError("Image not found or invalid path")
        if target.suffix.lower() not in self.allowed_exts:
            raise ValueError("Unsupported file type")
        target.unlink()
        return {"deleted": True, "path": relative_path}

    def resolve_for_serving(self, relative_path: str) -> Path:
        normalized = relative_path.replace("\\", "/") if isinstance(relative_path, str) else ""
        if not normalized or normalized.split("/", 1)[0] not in self.classes:
            raise FileNotFoundError("Dataset image not found")
        candidate = self.root / relative_path
        target = candidate.resolve()
        if (self.root not in target.parents or not target.is_file()
                or self._has_symlink_component(candidate)):
            raise FileNotFoundError("Dataset image not found")
        if target.suffix.lower() not in self.allowed_exts:
            raise FileNotFoundError("Unsupported dataset file")
        return target
