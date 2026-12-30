import unittest

from types import SimpleNamespace

from backend.inference import (
    _box_from_mirrored_to_source_frame,
    _landmarks_from_mirrored_to_source_frame,
    _prepare_classifier_and_detector_frames,
)


class CoordinateMappingTests(unittest.TestCase):
    def assertClose(self, actual, expected):
        self.assertAlmostEqual(actual, expected, places=7)

    def test_left_side_detection_maps_back_then_css_mirror_aligns(self):
        width, height = 1280, 720
        # Hand is on the right in the mirrored inference frame.
        box = _box_from_mirrored_to_source_frame(960, 180, 1120, 500, width, height)
        self.assertEqual(box["coordinate_space"], "source_frame")
        self.assertClose(box["x"], 160 / width)
        self.assertClose(box["width"], 160 / width)
        # Mirroring the overlay canvas in CSS returns it to the detector's x.
        screen_left = 1 - box["x"] - box["width"]
        self.assertClose(screen_left, 960 / width)

    def test_opposite_side_detection_maps_back_symmetrically(self):
        width, height = 1280, 720
        box = _box_from_mirrored_to_source_frame(160, 100, 320, 420, width, height)
        screen_left = 1 - box["x"] - box["width"]
        self.assertClose(screen_left, 160 / width)

    def test_exclusive_edges_are_preserved(self):
        box = _box_from_mirrored_to_source_frame(0, 0, 1280, 720, 1280, 720)
        self.assertClose(box["x"], 0)
        self.assertClose(box["y"], 0)
        self.assertClose(box["width"], 1)
        self.assertClose(box["height"], 1)

    def test_mapping_holds_for_many_box_positions(self):
        width, height = 1920, 1080
        for x1 in range(0, width - 100, 137):
            x2 = min(width, x1 + 100 + (x1 % 311))
            box = _box_from_mirrored_to_source_frame(x1, 120, x2, 840, width, height)
            rendered_left = 1 - box["x"] - box["width"]
            self.assertClose(rendered_left, x1 / width)
            self.assertClose(box["height"], 720 / height)

    def test_landmarks_are_converted_to_source_frame_for_css_mirroring(self):
        mirrored = [
            SimpleNamespace(x=0.2, y=0.3),
            SimpleNamespace(x=0.8, y=0.7),
        ]
        points = _landmarks_from_mirrored_to_source_frame(mirrored)
        self.assertAlmostEqual(points[0]["x"], 0.8)
        self.assertAlmostEqual(points[0]["y"], 0.3)
        self.assertAlmostEqual(points[1]["x"], 0.2)
        self.assertAlmostEqual(points[1]["y"], 0.7)
        # The browser's matching CSS mirror returns the points to detector x.
        self.assertAlmostEqual(1 - points[0]["x"], mirrored[0].x)

    def test_landmark_coordinates_are_clamped(self):
        points = _landmarks_from_mirrored_to_source_frame([
            SimpleNamespace(x=-0.2, y=1.2),
        ])
        self.assertEqual(points, [{"x": 1.0, "y": 1.0}])

    def test_classifier_keeps_source_orientation_while_detector_frame_is_mirrored(self):
        cv2 = SimpleNamespace(
            COLOR_BGR2RGB=1,
            cvtColor=lambda frame, _: frame,
            flip=lambda frame, _: list(reversed(frame)),
        )

        classifier, detector = _prepare_classifier_and_detector_frames([1, 2, 3], cv2)

        self.assertEqual(classifier, [1, 2, 3])
        self.assertEqual(detector, [3, 2, 1])

    def test_invalid_dimensions_are_rejected(self):
        with self.assertRaises(ValueError):
            _box_from_mirrored_to_source_frame(0, 0, 10, 10, 0, 10)


if __name__ == "__main__":
    unittest.main()
