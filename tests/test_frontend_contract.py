from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class FrontendContractTests(unittest.TestCase):
    def test_video_and_overlay_share_the_same_mirror_transform(self):
        css = (ROOT / "static/css/app.css").read_text(encoding="utf-8")
        video_rule_start = css.index(".camera-stage video {")
        overlay_rule_start = css.index(".camera-stage canvas {")
        video_rule = css[video_rule_start:css.index("}", video_rule_start) + 1]
        overlay_rule = css[overlay_rule_start:css.index("}", overlay_rule_start) + 1]
        self.assertIn("transform: scaleX(-1)", video_rule)
        self.assertIn("transform: scaleX(-1)", overlay_rule)
        self.assertIn("transform-origin: center center", video_rule)
        self.assertIn("transform-origin: center center", overlay_rule)

    def test_camera_preview_contains_script_style_diagnostics_and_landmark_hud(self):
        html = (ROOT / "templates/index.html").read_text(encoding="utf-8")
        js = (ROOT / "static/js/dashboard.js").read_text(encoding="utf-8")
        self.assertIn('id="inferenceHud"', html)
        self.assertIn('id="hudCandidate"', html)
        self.assertIn('id="hudConfirming"', html)
        self.assertIn("result.landmarks || []", js)
        self.assertIn("ctx.arc(x, y, 2", js)
        self.assertIn("ctx.strokeStyle = '#00ff00'", js)
        self.assertIn("Active probability:", js)


    def test_camera_ui_helper_exists_for_camera_start_and_stop(self):
        js = (ROOT / "static/js/dashboard.js").read_text(encoding="utf-8")
        self.assertIn("function setCameraUi(active)", js)
        self.assertIn("setCameraUi(true)", js)
        self.assertIn("setCameraUi(false)", js)
        self.assertIn("cameraPlaceholder').classList.toggle('hidden', active)", js)


    def test_robot_motion_helper_loads_before_robot_renderer(self):
        html = (ROOT / "templates/index.html").read_text(encoding="utf-8")
        helper = html.index("filename='js/robot-motion.js'")
        renderer = html.index("filename='js/robot3d.js'")
        self.assertLess(helper, renderer)

    def test_hidden_state_and_camera_session_contract_are_present(self):
        css = (ROOT / "static/css/app.css").read_text(encoding="utf-8")
        dashboard = (ROOT / "static/js/dashboard.js").read_text(encoding="utf-8")
        app = (ROOT / "app.py").read_text(encoding="utf-8")
        self.assertIn(".hidden { display: none !important; }", css)
        self.assertIn("window.isSecureContext", dashboard)
        self.assertIn("camera_session", dashboard)
        self.assertIn('"camera_session": session_id', app)

    def test_page_exit_stops_pending_camera_start_session(self):
        dashboard = (ROOT / "static/js/dashboard.js").read_text(encoding="utf-8")
        self.assertIn("pendingStart.then((started)", dashboard)
        self.assertIn("started.camera_session", dashboard)
        self.assertIn("navigator.sendBeacon('/api/camera/stop'", dashboard)

    def test_webcam_dataset_capture_preserves_classifier_source_orientation(self):
        dashboard = (ROOT / "static/js/dashboard.js").read_text(encoding="utf-8")
        capture = dashboard.split("function captureFrameBlob() {", 1)[1].split("\n  }", 1)[0]
        self.assertIn("ctx.drawImage(video", capture)
        self.assertNotIn("ctx.scale(-1", capture)

    def test_dataset_file_metadata_is_rendered_as_text_not_html(self):
        js = (ROOT / "static/js/dataset.js").read_text(encoding="utf-8")
        self.assertIn("name.textContent = image.name", js)
        self.assertIn("thumbnail.src = image.url", js)
        self.assertNotRegex(js, r"\.innerHTML\s*=[^\n]*image\.(?:name|url)")

    def test_no_hand_is_runtime_detector_status_not_a_dataset_choice(self):
        html = (ROOT / "templates/index.html").read_text(encoding="utf-8")
        dashboard = (ROOT / "static/js/dashboard.js").read_text(encoding="utf-8")
        dataset_options = html.split('<select id="datasetFilter"', 1)[1].split("</select>", 1)[0]
        upload_options = html.split('<select id="uploadClass"', 1)[1].split("</select>", 1)[0]
        capture_options = html.split('<select id="captureClass"', 1)[1].split("</select>", 1)[0]

        self.assertNotIn('value="no_hand"', dataset_options + upload_options + capture_options)
        self.assertIn("NO HAND DETECTED", dashboard)

    def test_frontend_api_routes_exist_on_the_backend(self):
        js = "\n".join(path.read_text(encoding="utf-8") for path in (ROOT / "static/js").glob("*.js"))
        app = (ROOT / "app.py").read_text(encoding="utf-8")
        routes = (
            "/api/health", "/api/camera/start", "/api/camera/stop", "/api/infer",
            "/api/model", "/api/emergency-stop", "/api/dataset", "/api/dataset/upload",
            "/api/dataset/capture", "/api/dataset/delete", "/api/training/start",
            "/api/training/status", "/api/training/logs", "/api/training/cancel",
            "/api/training/metrics",
        )
        for route in routes:
            with self.subTest(route=route):
                self.assertIn(route, js)
                self.assertIn(route, app)


if __name__ == "__main__":
    unittest.main()
