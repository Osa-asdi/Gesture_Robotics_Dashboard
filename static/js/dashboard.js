(() => {
  const $ = (id) => document.getElementById(id);
  const toastRegion = $('toastRegion');
  const video = $('cameraVideo');
  const overlay = $('cameraOverlay');
  const captureCanvas = document.createElement('canvas');
  const captureContext = captureCanvas.getContext('2d', { willReadFrequently: false });
  let stream = null;
  let cameraActive = false;
  let cameraStarting = false;
  let cameraStopping = false;
  let cameraSessionId = null;
  let cameraGeneration = 0;
  let cameraStartRequest = null;
  let inferenceTimer = null;
  let inferenceIntervalMs = 1000 / 12;
  let inferenceInFlight = false;
  let inferenceController = null;
  let inferenceReady = false;
  let inferenceSetupError = '';
  let consecutiveErrors = 0;
  let emergencyActive = false;

  function toast(message, type = 'success') {
    const node = document.createElement('div');
    node.className = `toast ${type}`;
    node.textContent = message;
    toastRegion.appendChild(node);
    window.setTimeout(() => node.remove(), 3600);
  }

  async function api(url, options = {}) {
    const response = await fetch(url, options);
    const body = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(body.error || `Request failed (${response.status})`);
    return body;
  }

  // Keep the camera controls and preview visibility in sync with the stream.
  // This helper is intentionally separate from the inference HUD updater.
  function setCameraUi(active) {
    cameraActive = active;
    $('startCameraBtn').disabled = active || cameraStarting || cameraStopping;
    $('stopCameraBtn').disabled = !active;
    $('cameraPlaceholder').classList.toggle('hidden', active);
    $('cameraDot').className = `state-dot ${active ? 'online' : ''}`;
    $('cameraLabel').textContent = active ? 'Camera active' : 'Camera idle';
    $('cameraOverlayText').textContent = active ? 'LIVE FEED' : 'STANDBY';
  }

  function setInferenceHud(result, errorMessage = '') {
    const hud = $('inferenceHud');
    if (!cameraActive) {
      hud.classList.add('hidden');
      $('hudModel').classList.add('hidden');
      return;
    }
    hud.classList.remove('hidden');
    $('hudModel').classList.remove('hidden');

    if (errorMessage) {
      $('hudGesture').textContent = 'Gesture: INFERENCE UNAVAILABLE';
      $('hudGesture').style.color = '#ff5252';
      $('hudRobot').textContent = 'Robot: STOP';
      $('hudActiveProbability').textContent = 'Active probability: --';
      $('hudCandidate').classList.add('hidden');
      $('hudConfirming').classList.add('hidden');
      $('hudNoHand').textContent = errorMessage;
      $('hudNoHand').classList.remove('hidden');
      $('hudModel').textContent = `Model: ${$('modelSelect').value}`;
      return;
    }

    const handDetected = !!result.hand_detected;
    const activeGesture = (result.gesture || 'no_hand').replaceAll('_', ' ').toUpperCase();
    $('hudGesture').textContent = `Gesture: ${activeGesture}`;
    $('hudGesture').style.color = '#ffff00';
    $('hudRobot').textContent = `Robot: ${result.command || 'STOP'}`;
    $('hudActiveProbability').textContent = `Active probability: ${Number(result.confidence ?? 0).toFixed(2)}`;
    $('hudCandidate').textContent = handDetected
      ? `Candidate: ${(result.candidate || '—').toUpperCase()} (${Number(result.candidate_confidence ?? 0).toFixed(2)})`
      : '';
    $('hudCandidate').classList.toggle('hidden', !handDetected);
    $('hudConfirming').textContent = handDetected
      ? `Confirming: ${result.confirming || 0}/${result.confirmations_required || 3}`
      : '';
    $('hudConfirming').classList.toggle('hidden', !handDetected);
    $('hudNoHand').textContent = handDetected ? '' : 'NO HAND DETECTED';
    $('hudNoHand').classList.toggle('hidden', handDetected);
    $('hudModel').textContent = `Model: ${result.model || $('modelSelect').value}`;
  }

  function setVideoOverlay(box, landmarks, handDetected) {
    if (!video.videoWidth || !video.videoHeight) return;
    const width = video.videoWidth;
    const height = video.videoHeight;
    if (overlay.width !== width || overlay.height !== height) {
      overlay.width = width;
      overlay.height = height;
    }
    const ctx = overlay.getContext('2d');
    ctx.clearRect(0, 0, width, height);
    if (!handDetected) return;

    // Match the standalone OpenCV preview: a green square around the hand
    // and blue dots for all detected MediaPipe landmarks. Coordinates are
    // in source-frame space; CSS mirrors this canvas with the video element.
    if (box) {
      const x = box.x * width;
      const y = box.y * height;
      const w = box.width * width;
      const h = box.height * height;
      ctx.strokeStyle = '#00ff00';
      ctx.lineWidth = 2;
      ctx.strokeRect(x, y, w, h);
    }
    ctx.fillStyle = '#0000ff';
    for (const point of (Array.isArray(landmarks) ? landmarks : [])) {
      const x = point.x * width;
      const y = point.y * height;
      ctx.beginPath();
      ctx.arc(x, y, 2, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  function updateRecognition(result) {
    const gesture = (result.gesture || 'no_hand').replaceAll('_', ' ').toUpperCase();
    $('gestureValue').textContent = gesture;
    $('gestureCommand').textContent = `${result.command || 'STOP'} COMMAND`;
    $('confidenceValue').textContent = `${Math.round((result.confidence || 0) * 100)}%`;
    $('confidenceBar').style.width = `${Math.max(0, Math.min(100, (result.confidence || 0) * 100))}%`;
    $('candidateText').textContent = result.hand_detected
      ? `Candidate: ${(result.candidate || '—').replaceAll('_', ' ').toUpperCase()} (${Math.round((result.candidate_confidence || 0) * 100)}%)`
      : 'Waiting for a hand';
    $('confirmationText').textContent = `${result.confirming || 0} / ${result.confirmations_required || 3} confirmations`;
    $('handStatusText').textContent = result.hand_detected ? 'Hand detected' : 'No hand detected';
    $('handStatusDot').className = `footer-dot ${result.hand_detected ? 'detected' : ''}`;
    $('inferenceModelLabel').textContent = `MODEL · ${(result.model || '—').replace('_', ' ').toUpperCase()}`;
    const glyphs = { forward: '↑', backward: '↓', left: '←', right: '→', stop: 'Ⅱ', no_hand: 'Ⅱ' };
    $('gestureGlyph').textContent = glyphs[result.gesture] || 'Ⅱ';
    $('robotCommand').textContent = result.command || 'STOP';
    setVideoOverlay(result.box, result.landmarks || [], result.hand_detected);
    setInferenceHud(result);
  }

  async function sendFrame() {
    if (!inferenceReady || !cameraActive || inferenceInFlight || !cameraSessionId || !video.videoWidth || video.readyState < 2) return;
    inferenceInFlight = true;
    const generation = cameraGeneration;
    const controller = new AbortController();
    inferenceController = controller;
    try {
      // Preserve the webcam frame at up to the requested 1280 px width,
      // matching the standalone script as closely as browser capture allows.
      const maxWidth = 1280;
      const scale = Math.min(1, maxWidth / video.videoWidth);
      captureCanvas.width = Math.round(video.videoWidth * scale);
      captureCanvas.height = Math.round(video.videoHeight * scale);
      captureContext.drawImage(video, 0, 0, captureCanvas.width, captureCanvas.height);
      const blob = await new Promise((resolve) => captureCanvas.toBlob(resolve, 'image/jpeg', 0.94));
      if (!blob) throw new Error('Could not encode the camera frame');
      const form = new FormData();
      form.append('frame', blob, 'camera-frame.jpg');
      form.append('camera_session', cameraSessionId);
      const result = await api('/api/infer', {
        method: 'POST', body: form, signal: controller.signal,
      });
      if (generation !== cameraGeneration) return;
      consecutiveErrors = 0;
      updateRecognition(result);
      window.robot3D?.setState(result.robot || { command: result.command, camera_active: true });
    } catch (error) {
      if (error.name === 'AbortError' || generation !== cameraGeneration) return;
      consecutiveErrors += 1;
      $('handStatusText').textContent = 'Inference unavailable';
      $('handStatusDot').className = 'footer-dot';
      $('robotCommand').textContent = 'STOP';
      setInferenceHud(null, 'INFERENCE UNAVAILABLE');
      window.robot3D?.setState({ command: 'STOP', camera_active: cameraActive });
      if (consecutiveErrors === 1) toast(`Inference stopped safely: ${error.message}`, 'error');
      if (consecutiveErrors >= 3) await stopCamera('Camera stopped after repeated inference failures');
    } finally {
      if (inferenceController === controller) {
        inferenceController = null;
        inferenceInFlight = false;
      }
    }
  }

  function cameraErrorMessage(error) {
    const messages = {
      NotAllowedError: 'Camera permission was denied. Allow camera access in your browser settings.',
      NotFoundError: 'No camera was found. Connect a webcam and try again.',
      NotReadableError: 'The camera is already in use or could not be opened.',
      OverconstrainedError: 'The camera cannot satisfy the requested video settings.',
      SecurityError: 'Camera access is blocked by this browser context.',
    };
    return messages[error.name] || error.message || 'The browser could not start the camera.';
  }

  async function startCamera() {
    if (cameraActive || cameraStarting || cameraStopping) return;
    if (!window.isSecureContext) {
      toast('Camera access requires HTTPS or a trusted localhost address.', 'error');
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      toast('Camera access is not available in this browser or context.', 'error');
      return;
    }
    cameraStarting = true;
    const generation = ++cameraGeneration;
    $('startCameraBtn').disabled = true;
    let acquiredStream = null;
    try {
      acquiredStream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 24, max: 30 } },
        audio: false,
      });
      if (generation !== cameraGeneration) {
        acquiredStream.getTracks().forEach((track) => track.stop());
        return;
      }
      stream = acquiredStream;
      for (const track of stream.getTracks()) {
        track.addEventListener('ended', () => {
          if (stream === acquiredStream && generation === cameraGeneration) {
            stopCamera('The camera stream ended.');
          }
        }, { once: true });
      }
      video.srcObject = stream;
      await video.play();
      if (generation !== cameraGeneration) return;
      const startRequest = api('/api/camera/start', { method: 'POST' });
      cameraStartRequest = startRequest;
      const data = await startRequest;
      if (cameraStartRequest === startRequest) cameraStartRequest = null;
      if (generation !== cameraGeneration) return;
      cameraSessionId = data.camera_session;
      inferenceReady = !!data.inference?.initialized;
      inferenceSetupError = data.inference?.error || '';
      setCameraUi(true);
      consecutiveErrors = 0;
      inferenceTimer = window.setInterval(sendFrame, inferenceIntervalMs);
      if (inferenceReady) {
        toast('Camera started. Robot is held in STOP until a gesture is confirmed.');
      } else {
        const message = inferenceSetupError || 'Inference setup is incomplete.';
        setInferenceHud(null, message);
        toast(`Camera is ready for dataset capture, but inference is unavailable: ${message}`, 'error');
      }
    } catch (error) {
      if (cameraStartRequest) cameraStartRequest = null;
      if (acquiredStream) acquiredStream.getTracks().forEach((track) => track.stop());
      if (stream === acquiredStream) stream = null;
      video.srcObject = null;
      if (generation === cameraGeneration) {
        cameraSessionId = null;
        setCameraUi(false);
        if (error.name !== 'AbortError') toast(`Could not start camera: ${cameraErrorMessage(error)}`, 'error');
      }
    } finally {
      if (generation === cameraGeneration) cameraStarting = false;
      setCameraUi(cameraActive);
    }
  }

  async function stopCamera(reason = 'Camera stopped') {
    if (cameraStopping) return;
    cameraStopping = true;
    const generation = ++cameraGeneration;
    cameraStarting = false;
    if (inferenceTimer) window.clearInterval(inferenceTimer);
    inferenceTimer = null;
    if (inferenceController) inferenceController.abort();
    inferenceController = null;
    inferenceInFlight = false;
    if (stream) stream.getTracks().forEach((track) => track.stop());
    stream = null;
    video.srcObject = null;
    const pendingStart = cameraStartRequest;
    let sessionToStop = cameraSessionId;
    let startError = null;
    setCameraUi(false);
    setVideoOverlay(null, [], false);
    $('inferenceHud').classList.add('hidden');
    $('hudModel').classList.add('hidden');
    $('gestureValue').textContent = 'NO HAND';
    $('gestureCommand').textContent = 'STOP COMMAND';
    $('confidenceValue').textContent = '—';
    $('confidenceBar').style.width = '0%';
    $('candidateText').textContent = 'Camera is inactive';
    $('confirmationText').textContent = '0 / 3 confirmations';
    $('handStatusText').textContent = 'Camera stopped';
    $('handStatusDot').className = 'footer-dot';
    $('robotCommand').textContent = 'STOP';
    let stopError = null;
    try {
      if (pendingStart) {
        try {
          const started = await pendingStart;
          sessionToStop = sessionToStop || started.camera_session;
        } catch (error) {
          startError = error;
        }
      }
      if (generation !== cameraGeneration) return;
      const options = sessionToStop
        ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ camera_session: sessionToStop }) }
        : { method: 'POST' };
      await api('/api/camera/stop', options);
      if (cameraSessionId === sessionToStop) cameraSessionId = null;
    } catch (error) {
      stopError = stopError || error;
    } finally {
      cameraStopping = false;
      setCameraUi(cameraActive);
    }
    window.robot3D?.setState({ command: 'STOP', camera_active: false });
    if (stopError) toast(`Camera stopped locally, but the backend did not confirm STOP: ${stopError.message}`, 'error');
    else if (startError) toast(`Camera stopped. The start request ended with an error: ${startError.message}`, 'error');
    else if (reason) toast(reason, 'success');
  }

  async function selectModel(model) {
    try {
      const data = await api('/api/model', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ model }),
      });
      inferenceReady = !!data.inference?.initialized;
      inferenceSetupError = data.inference?.error || '';
      $('inferenceModelLabel').textContent = `MODEL · ${model.replace('_', ' ').toUpperCase()}`;
      toast(`${model === 'mobilenet' ? 'MobileNetV2' : 'Custom CNN'} loaded successfully.`);
    } catch (error) {
      toast(`Could not load model: ${error.message}`, 'error');
      refreshHealth();
    }
  }

  async function toggleEmergency() {
    const next = !emergencyActive;
    try {
      const data = await api('/api/emergency-stop', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ active: next }),
      });
      emergencyActive = next;
      updateSafetyUi(data.robot);
      window.robot3D?.setState(data.robot);
      toast(next ? 'Emergency stop engaged. Robot command is locked to STOP.' : 'Emergency stop released. Waiting for a new confirmed gesture.');
    } catch (error) { toast(error.message, 'error'); }
  }

  function updateSafetyUi(robot) {
    emergencyActive = !!robot.emergency_stop;
    $('emergencyBtn').classList.toggle('active', emergencyActive);
    $('emergencyBtnText').textContent = emergencyActive ? 'Release emergency stop' : 'Engage emergency stop';
    $('safetyStateTitle').textContent = emergencyActive ? 'Emergency stop engaged' : 'Safety system armed';
    $('safetyStateText').textContent = emergencyActive ? 'All gesture commands are being overridden.' : 'Robot starts in STOP mode.';
    $('robotSafety').textContent = emergencyActive ? 'Emergency STOP' : 'Watchdog armed';
  }

  async function refreshHealth() {
    try {
      const data = await api('/api/health');
      const fpsLimit = Number(data.inference_fps_limit);
      if (Number.isFinite(fpsLimit) && fpsLimit > 0) inferenceIntervalMs = 1000 / fpsLimit;
      const inference = data.inference || {};
      inferenceReady = !!inference.initialized;
      inferenceSetupError = inference.error || '';
      $('systemDot').className = `state-dot ${inference.initialized ? 'online' : 'warning'}`;
      $('systemLabel').textContent = inference.initialized ? 'Inference ready' : 'Setup required';
      $('modelSelect').value = inference.model || 'mobilenet';
      if (!cameraActive) {
        $('cameraDot').className = 'state-dot';
        $('cameraLabel').textContent = 'Camera idle';
      }
      updateSafetyUi(data.robot || {});
      window.robot3D?.setState(data.robot || { command: 'STOP' });
      if (data.robot) {
        const moving = ['FORWARD', 'BACKWARD', 'TURN LEFT', 'TURN RIGHT'].includes(data.robot.command);
        $('robotStatusLabel').textContent = data.robot.emergency_stop ? 'EMERGENCY STOP' : (moving ? 'ACTIVE' : 'STOPPED');
        $('robotDot').className = `state-dot ${moving ? 'online' : (data.robot.emergency_stop ? 'error' : '')}`;
        $('robotCommand').textContent = data.robot.command || 'STOP';
        $('robotStatusLabel').parentElement.classList.toggle('moving', moving);
        $('robotStatusLabel').parentElement.classList.toggle('stopped', !moving);
      }
      if (!inference.initialized && inference.error) {
        $('handStatusText').textContent = 'Inference setup required';
      }
    } catch (_) {
      $('systemDot').className = 'state-dot error';
      $('systemLabel').textContent = 'Backend disconnected';
      $('robotCommand').textContent = 'STOP';
      window.robot3D?.setState({ command: 'STOP', camera_active: false });
    }
  }

  function switchView(viewName) {
    if (viewName === 'training' && (cameraActive || cameraStarting)) {
      stopCamera('Camera stopped after switching to Model Training.');
    }
    document.querySelectorAll('.view').forEach((section) => section.classList.toggle('active', section.id === `view-${viewName}`));
    document.querySelectorAll('.nav-item').forEach((button) => button.classList.toggle('active', button.dataset.view === viewName));
    const labels = { dashboard: 'Control center', dataset: 'Dataset library', training: 'Model training' };
    $('breadcrumbCurrent').textContent = labels[viewName] || 'Control center';
    if (viewName === 'dataset') window.GestureDataset?.refresh();
    if (viewName === 'training') window.GestureTraining?.refresh();
  }

  function captureFrameBlob() {
    return new Promise((resolve) => {
      if (!cameraActive || !video.videoWidth || video.readyState < 2) return resolve(null);
      const scale = Math.min(1, 1280 / video.videoWidth);
      const canvas = document.createElement('canvas');
      canvas.width = Math.round(video.videoWidth * scale);
      canvas.height = Math.round(video.videoHeight * scale);
      const ctx = canvas.getContext('2d');
      // Save source orientation to match the trained classifier's inputs.
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      canvas.toBlob(resolve, 'image/jpeg', 0.94);
    });
  }

  $('startCameraBtn').addEventListener('click', startCamera);
  $('stopCameraBtn').addEventListener('click', () => stopCamera('Camera stopped. Robot returned to STOP.'));
  $('modelSelect').addEventListener('change', (event) => selectModel(event.target.value));
  $('emergencyBtn').addEventListener('click', toggleEmergency);
  document.querySelectorAll('.nav-item').forEach((button) => button.addEventListener('click', () => switchView(button.dataset.view)));
  function releaseCameraOnPageExit() {
    if (stream) stream.getTracks().forEach((track) => track.stop());
    if (cameraSessionId) {
      const body = new Blob(
        [JSON.stringify({ camera_session: cameraSessionId })],
        { type: 'application/json' },
      );
      navigator.sendBeacon('/api/camera/stop', body);
    } else if (cameraStartRequest) {
      const pendingStart = cameraStartRequest;
      pendingStart.then((started) => {
        const body = new Blob(
          [JSON.stringify({ camera_session: started.camera_session })],
          { type: 'application/json' },
        );
        navigator.sendBeacon('/api/camera/stop', body);
      }).catch(() => {});
    } else if (cameraStarting || cameraStopping) {
      navigator.sendBeacon('/api/camera/stop');
    }
  }

  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'hidden' && (cameraActive || cameraStarting)) {
      stopCamera('');
    }
  });
  window.addEventListener('pagehide', releaseCameraOnPageExit);

  window.GestureDashboard = {
    api, toast, captureFrameBlob, get cameraActive() { return cameraActive; }, switchView,
  };
  setCameraUi(false);
  refreshHealth();
  window.setInterval(refreshHealth, 1800);
})();
