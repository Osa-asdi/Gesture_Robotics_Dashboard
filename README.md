# Gesture Robotics Control Studio

Gesture Robotics Control Studio is a local Flask web app for recognizing hand gestures from a webcam and using them to control a simulated mobile robot. It was made to fulfill the requirements of the AI Bootcamp by AI Approach company in Yemen.

The app recognizes five gestures: `forward`, `backward`, `left`, `right`, and `stop`. MediaPipe detects whether a hand is present; no hand is a runtime state, not a training class. Inference and model training run on the CPU.

## Interface preview

The screenshots below show the actual control center, robot preview, dataset library, and training screen included with this project.

![Control center with the camera idle, recognition status, and model selector](media/Screenshot%202026-12-30%20192439.png)

![Four-wheel robot shown in the 3D simulation](media/image.png)

![Dataset library with gesture counts and sample collection controls](media/Screenshot%202026-12-30%20193334.png)

![Training setup and progress monitor](media/Screenshot%202026-12-30%20193223.png)

## Use the dashboard

1. Start the Flask app using the instructions below, then open `http://127.0.0.1:5000` in a modern browser.
2. In **Control center**, select an available model and choose **Start camera**. Allow camera access when the browser asks. Keep one hand clearly visible.
3. Watch the recognized gesture, confidence, candidate confirmation count, and robot command. The interface draws a hand box and landmarks over the mirrored preview. The model averages five recent probability vectors and requires three consecutive confirmations before changing the active gesture.
4. The 3D robot moves forward or backward and turns left or right when a stable command is active. Drag the scene to orbit and use the mouse wheel to zoom. This is a visual simulation only; it is not connected to a physical robot.
5. Use **Engage emergency stop** to hold the simulator at STOP. Releasing it leaves the robot stopped until a new gesture is confirmed. Stop the camera when finished.

If inference is not configured yet, the camera can still be used to collect dataset samples. The dashboard reports why inference is unavailable and keeps the simulated robot stopped.

## Dataset library

Choose **Dataset library** to review class counts, filter the image gallery, add image files, capture a clean webcam frame, or delete a sample after confirmation. The supported classes are `backward`, `forward`, `left`, `right`, and `stop`.

Uploads accept JPG, JPEG, PNG, BMP, and WEBP files. Each image is verified, must be no larger than 12 MB, and must have dimensions no larger than 4096 pixels per side or 16 million pixels total. A request can contain up to 100 files, subject to the 16 MB request limit. Images are saved under their selected class with generated filenames. Webcam captures keep the source orientation used by the classifier.

The optional **Session ID** creates a subfolder under the selected class. Use the same ID for samples collected in one recording session. At least 10 valid images per class are needed to train. For a session-based split, collect examples in session subfolders for all five classes and use enough distinct sessions for every split to contain every class. Otherwise, use the random stratified split.

## Train and evaluate models

Open **Model training** to train the Custom CNN, MobileNetV2, or both. The form controls image size, batch size, epoch limits, early-stopping patience, learning rates, weight decay, and train/validation/test proportions. Splits can be random and stratified or grouped by session.

Training runs in a separate Python process so the dashboard remains responsive. It reports progress, loss, accuracy, learning curves, and logs. After a successful run, the evaluation panel shows test accuracy, balanced accuracy, and average inference time per image. Run files also retain per-class results and the confusion matrix.

Custom CNN trains from scratch. MobileNetV2 training first fits its classifier head, then fine-tunes the final three feature blocks. It uses ImageNet weights from the local Torch cache and does not download them automatically. For MobileNetV2 training, the cache must contain `mobilenet_v2-7ebf99e0.pth`.

Each run is prepared in a staging directory and moved to `training_output/runs/<run_id>` only after it succeeds. `training_output/active_model.json` points to the active run. Cancelling or failing a run does not replace the previously active model.

## Install and start

Use Python 3.11 and run commands from the project root, the folder containing `app.py`.

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python scripts\download_hand_landmarker.py
python app.py
```

### Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python scripts/download_hand_landmarker.py
python app.py
```

The `download_hand_landmarker.py` helper only checks for a local `hand_landmarker.task` file. It does not download anything. Place that file in the project root or set `HAND_LANDMARKER_PATH`. Once dependencies and local assets are ready, the dashboard serves its own JavaScript and CSS and makes no external runtime requests.

## Local assets and configuration

The app uses project-local paths by default:

| Environment variable | Purpose | Default |
| --- | --- | --- |
| `GESTURE_DATASET_DIR` | Folder containing the five gesture-class folders | `gesture_dataset/` |
| `GESTURE_OUTPUT_DIR` | Model configuration, checkpoints, and versioned training runs | `training_output/` |
| `HAND_LANDMARKER_PATH` | MediaPipe hand detector task file | `hand_landmarker.task` |
| `GESTURE_JOBS_DIR` | Training job status and logs | `instance/jobs/` |
| `GESTURE_APP_HOST` | Flask bind address | `127.0.0.1` |
| `GESTURE_APP_PORT` | Flask port | `5000` |
| `GESTURE_APP_DEBUG` | Flask debug mode | `0` |

Copy `.env.example` to `.env` to override the paths or server settings. Use absolute paths when assets live elsewhere. Keep the host on `127.0.0.1` for local use.

Inference needs a compatible `model_config.json`, at least one model checkpoint, and the MediaPipe task file. The supported checkpoint names are `custom_cnn_best.pth` and `mobilenetv2_best.pth`. If the dashboard opens but says **Setup required**, check its status message and confirm these files exist in the active model directory.

The local dataset, training output, MediaPipe task file, `.env`, and generated job files are excluded from Git. A fresh clone will not include them. Copy the assets into the configured paths or collect a dataset and train a model. MobileNetV2 training also requires the cached ImageNet weights described above.

## Project layout

- `app.py` creates the Flask app, API routes, and shared services.
- `backend/dataset.py` validates, stores, lists, and deletes dataset images.
- `backend/inference.py` loads checkpoints, runs hand detection and gesture inference, and stabilizes predictions.
- `backend/robot.py` tracks simulated robot state and applies the camera watchdog and emergency stop.
- `backend/training.py` validates settings and manages isolated training jobs; `backend/train_worker.py` handles dataset splits, training, evaluation, and model publishing.
- `backend/model_factory.py` defines the Custom CNN and MobileNetV2 architectures used for both training and inference.
- `templates/index.html` and `static/` contain the dashboard. The robot is drawn with native WebGL, and training charts use a local canvas.
- `tests/` contains API, configuration, dataset, inference, training, frontend-contract, and robot-motion tests.

## Safety and scope

The robot is virtual only. The simulator starts in STOP, no detected hand commands STOP, and a camera stop, inference failure, or stale camera frames also stops it. A two-second frame watchdog expires inactive camera sessions. Emergency stop overrides gesture commands until it is released.

The app has no user authentication and is intended for local development and demonstration, not for exposure to a public or shared network. The browser camera API requires permission and a secure context; `localhost` and `127.0.0.1` are suitable local addresses.

## Tests

From the project root, run the Python tests with:

```powershell
python -m pytest -q
```

The robot motion helper also has a standalone Node.js test:

```powershell
node tests\test_robot_motion.js
```
