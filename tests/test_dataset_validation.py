import io
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from backend.dataset import DatasetService


class DatasetValidationTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name) / "dataset"
        self.service = DatasetService(
            self.root,
            ["backward", "forward", "left", "right", "stop"],
            {".jpg", ".jpeg", ".png"},
            1024 * 1024,
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    @staticmethod
    def image_bytes():
        buffer = io.BytesIO()
        Image.new("RGB", (64, 64), "blue").save(buffer, format="JPEG")
        return buffer.getvalue()

    def test_save_uses_safe_class_and_session_paths(self):
        saved = self.service.save(
            "forward", self.image_bytes(), "../../unsafe-name.jpg", "../session_01"
        )
        self.assertTrue(saved["path"].startswith("forward/session_01/"))
        self.assertNotIn("..", saved["path"])
        self.assertTrue(self.service.resolve_for_serving(saved["path"]).is_file())

    def test_rejects_unknown_class_invalid_image_and_path_traversal(self):
        with self.assertRaises(ValueError):
            self.service.save("../../outside", self.image_bytes(), "sample.jpg")
        with self.assertRaises(ValueError):
            self.service.save("forward", b"not an image", "sample.jpg")
        with self.assertRaises(ValueError):
            self.service.delete("../outside.jpg")
        with self.assertRaises(FileNotFoundError):
            self.service.resolve_for_serving("../outside.jpg")

    def test_rejects_images_with_excessive_pixel_dimensions(self):
        buffer = io.BytesIO()
        Image.new("RGB", (4097, 32), "blue").save(buffer, format="JPEG")
        with self.assertRaisesRegex(ValueError, "dimensions"):
            self.service.save("forward", buffer.getvalue(), "large.jpg")

    def test_rejects_symlinked_class_directory(self):
        outside = Path(self.temp_dir.name) / "outside"
        outside.mkdir()
        class_dir = self.root / "forward"
        class_dir.rmdir()
        try:
            class_dir.symlink_to(outside, target_is_directory=True)
        except (OSError, NotImplementedError) as exc:
            self.skipTest(f"Directory symlinks are unavailable: {exc}")
        with self.assertRaises(ValueError):
            self.service.list_images("forward")

    def test_list_ignores_symlinked_image_files(self):
        outside = Path(self.temp_dir.name) / "outside.jpg"
        outside.write_bytes(self.image_bytes())
        link = self.root / "forward" / "outside.jpg"
        try:
            link.symlink_to(outside)
        except (OSError, NotImplementedError) as exc:
            self.skipTest(f"File symlinks are unavailable: {exc}")
        payload = self.service.list_images("forward")
        self.assertEqual(payload["counts"]["forward"], 0)

    def test_gallery_urls_encode_special_filename_characters(self):
        image_path = self.root / "forward" / "sample name.jpg"
        image_path.write_bytes(self.image_bytes())
        image = self.service.list_images("forward")["images"][0]
        self.assertIn("sample%20name.jpg", image["url"])

    def test_detector_no_hand_is_not_a_dataset_class(self):
        legacy_dir = self.root / "no_hand"
        legacy_dir.mkdir()
        (legacy_dir / "old.jpg").write_bytes(self.image_bytes())

        payload = self.service.list_images()

        self.assertEqual(payload["classes"], ["backward", "forward", "left", "right", "stop"])
        self.assertNotIn("no_hand", payload["counts"])
        self.assertEqual(payload["total"], 0)
        with self.assertRaises(ValueError):
            self.service.save("no_hand", self.image_bytes(), "old.jpg")
        with self.assertRaises(ValueError):
            self.service.delete("no_hand/old.jpg")
        with self.assertRaises(FileNotFoundError):
            self.service.resolve_for_serving("no_hand/old.jpg")


if __name__ == "__main__":
    unittest.main()
