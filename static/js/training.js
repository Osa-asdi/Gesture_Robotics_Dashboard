(() => {
  const $ = (id) => document.getElementById(id);
  const api = (...args) => window.GestureDashboard.api(...args);
  const toast = (...args) => window.GestureDashboard.toast(...args);
  let pollTimer = null;
  let activeJobId = null;
  let pollInFlight = false;
  let lastHistoryKey = '';
  let latestHistory = null;

  const value = (id) => Number($(id).value);
  const format = (n, digits = 5) => Number(n).toFixed(digits);

  function updateSliderLabels() {
    $('epochsValue').textContent = $('epochs').value;
    $('patienceValue').textContent = $('patience').value;
    $('headEpochsValue').textContent = $('headEpochs').value;
    $('fineEpochsValue').textContent = $('fineEpochs').value;
    $('mobilePatienceValue').textContent = $('mobilePatience').value;
    $('cnnLrValue').textContent = format(value('cnnLr') / 10000, 5);
    $('headLrValue').textContent = format(value('headLr') / 10000, 5);
    $('backboneLrValue').textContent = format(value('backboneLr') / 1000000, 6);
    $('classifierLrValue').textContent = format(value('classifierLr') / 100000, 5);
    $('weightDecayValue').textContent = format(value('weightDecay') * 0.00005, 5);
    $('trainRatioValue').textContent = `${$('trainRatio').value}%`;
    $('valRatioValue').textContent = `${$('valRatio').value}%`;
    $('trainRatioText').textContent = `${$('trainRatio').value}%`;
    $('valRatioText').textContent = `${$('valRatio').value}%`;
    $('testRatioText').textContent = `${100 - value('trainRatio') - value('valRatio')}%`;
  }

  function adjustRatios(changed) {
    const train = value('trainRatio');
    const val = value('valRatio');
    if (train + val > 95) {
      if (changed === 'trainRatio') $('valRatio').value = Math.max(5, 95 - train);
      else $('trainRatio').value = Math.min(85, 95 - val);
    }
    updateSliderLabels();
  }

  function selectedModel() {
    return document.querySelector('input[name="trainModel"]:checked')?.value || 'both';
  }

  function setBusy(busy) {
    $('startTrainingBtn').disabled = busy;
    $('cancelTrainingBtn').disabled = !busy;
    $('trainingStateChip').innerHTML = `<span class="state-dot ${busy ? 'warning' : 'online'}"></span><span>${busy ? 'TRAINING IN PROGRESS' : 'READY TO TRAIN'}</span>`;
  }

  function drawHistory(history) {
    const canvas = $('trainingChart');
    if (!canvas || !history?.length) return;
    const rect = canvas.getBoundingClientRect();
    if (rect.width < 20 || rect.height < 20) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.max(320, Math.round(rect.width * dpr));
    const height = Math.max(150, Math.round(rect.height * dpr));
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, width, height);
    ctx.save();
    ctx.scale(dpr, dpr);
    const w = width / dpr, h = height / dpr;
    const left = 38, right = w - 34, top = 12, bottom = h - 43;
    const plotW = Math.max(10, right - left), plotH = Math.max(10, bottom - top);
    const series = [
      { key: 'train_loss', label: 'Train loss', color: '#3779d6', axis: 'loss', dash: [] },
      { key: 'val_loss', label: 'Validation loss', color: '#db9255', axis: 'loss', dash: [] },
      { key: 'train_accuracy', label: 'Train accuracy', color: '#2a9b80', axis: 'accuracy', dash: [4, 3] },
      { key: 'val_accuracy', label: 'Validation accuracy', color: '#9b82cb', axis: 'accuracy', dash: [4, 3] },
    ];
    const losses = history.flatMap((point) => [Number(point.train_loss), Number(point.val_loss)]).filter(Number.isFinite);
    const maxLoss = Math.max(.1, ...losses) * 1.12;
    const count = history.length;
    const x = (index) => left + (count <= 1 ? plotW / 2 : (index / (count - 1)) * plotW);
    const yLoss = (value) => bottom - (Math.max(0, Number(value) || 0) / maxLoss) * plotH;
    const yAccuracy = (value) => bottom - Math.max(0, Math.min(1, Number(value) || 0)) * plotH;

    ctx.font = '8px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif';
    ctx.textBaseline = 'middle';
    for (let tick = 0; tick <= 4; tick++) {
      const yy = top + plotH * tick / 4;
      ctx.strokeStyle = '#edf1f6'; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(left, yy); ctx.lineTo(right, yy); ctx.stroke();
      const lossValue = maxLoss * (1 - tick / 4);
      ctx.fillStyle = '#9ba8b7'; ctx.textAlign = 'right';
      ctx.fillText(lossValue.toFixed(1), left - 7, yy);
      ctx.fillStyle = '#9b82cb'; ctx.textAlign = 'left';
      ctx.fillText(`${100 - tick * 25}%`, right + 6, yy);
    }
    ctx.strokeStyle = '#dfe6ef'; ctx.beginPath(); ctx.moveTo(left, bottom); ctx.lineTo(right, bottom); ctx.stroke();

    for (const item of series) {
      ctx.beginPath(); ctx.strokeStyle = item.color; ctx.lineWidth = 2;
      ctx.setLineDash(item.dash);
      history.forEach((point, index) => {
        const value = Number(point[item.key]);
        if (!Number.isFinite(value)) return;
        const px = x(index), py = item.axis === 'loss' ? yLoss(value) : yAccuracy(value);
        if (index === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      });
      ctx.stroke(); ctx.setLineDash([]);
      const last = history[history.length - 1];
      const lastValue = Number(last[item.key]);
      if (Number.isFinite(lastValue)) {
        const py = item.axis === 'loss' ? yLoss(lastValue) : yAccuracy(lastValue);
        ctx.fillStyle = item.color; ctx.beginPath(); ctx.arc(x(count - 1), py, 2.5, 0, Math.PI * 2); ctx.fill();
      }
    }

    ctx.fillStyle = '#9ba8b7'; ctx.textAlign = 'center'; ctx.textBaseline = 'top';
    const labelCount = Math.min(6, count);
    for (let i = 0; i < labelCount; i++) {
      const index = labelCount === 1 ? 0 : Math.round(i * (count - 1) / (labelCount - 1));
      ctx.fillText(`E${history[index].epoch ?? index + 1}`, x(index), bottom + 7);
    }
    const legendY = h - 12;
    const legendPositions = [left, left + 94, left + 205, left + 315];
    ctx.font = '7px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif';
    ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
    series.forEach((item, index) => {
      const lx = legendPositions[index];
      ctx.strokeStyle = item.color; ctx.lineWidth = 2; ctx.setLineDash(item.dash);
      ctx.beginPath(); ctx.moveTo(lx, legendY); ctx.lineTo(lx + 13, legendY); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = '#8492a4'; ctx.fillText(item.label, lx + 18, legendY);
    });
    ctx.restore();
  }

  function updateChart(history) {
    if (!history?.length) return;
    const key = JSON.stringify(history.map((point) => [point.epoch, point.train_loss, point.val_loss, point.train_accuracy, point.val_accuracy]));
    if (key === lastHistoryKey) return;
    lastHistoryKey = key;
    latestHistory = history;
    drawHistory(history);
    $('chartEmpty').classList.add('hidden');
  }

  async function startTraining() {
    const trainRatio = value('trainRatio') / 100;
    const valRatio = value('valRatio') / 100;
    if (trainRatio + valRatio >= .95) {
      toast('Leave at least 5% of the dataset for testing.', 'error');
      return;
    }
    const payload = {
      model_choice: selectedModel(),
      image_size: value('imageSize'),
      batch_size: value('batchSize'),
      epochs: value('epochs'),
      patience: value('patience'),
      mobilenet_head_epochs: value('headEpochs'),
      mobilenet_finetune_epochs: value('fineEpochs'),
      mobilenet_patience: value('mobilePatience'),
      train_ratio: trainRatio,
      val_ratio: valRatio,
      split_mode: $('splitMode').value,
      cnn_learning_rate: value('cnnLr') / 10000,
      mobilenet_head_learning_rate: value('headLr') / 10000,
      mobilenet_backbone_learning_rate: value('backboneLr') / 1000000,
      mobilenet_classifier_learning_rate: value('classifierLr') / 100000,
      weight_decay: value('weightDecay') * 0.00005,
    };
    try {
      const result = await api('/api/training/start', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload),
      });
      activeJobId = result.job_id;
      lastHistoryKey = '';
      $('chartEmpty').classList.remove('hidden');
      $('trainingLog').textContent = 'Training process started…';
      $('jobIdLabel').textContent = `JOB · ${activeJobId}`;
      setBusy(true);
      toast('Training process started. Existing active checkpoints remain in place until the new run completes.');
      beginPolling();
    } catch (error) { toast(error.message, 'error'); }
  }

  function beginPolling() {
    if (pollTimer) window.clearInterval(pollTimer);
    pollTimer = window.setInterval(pollOnce, 1300);
    pollOnce();
  }

  async function pollOnce() {
    if (pollInFlight) return;
    pollInFlight = true;
    try {
      const [status, logData] = await Promise.all([
        api('/api/training/status'), api('/api/training/logs'),
      ]);
      renderStatus(status);
      $('trainingLog').textContent = logData.logs || 'No training output yet.';
      $('trainingLog').scrollTop = $('trainingLog').scrollHeight;
      const isActive = ['starting', 'running'].includes(status.state);
      $('logLiveLabel').textContent = isActive ? 'RUNNING' : (status.state || 'WAITING').toUpperCase();
      if (status.history) updateChart(status.history);
      if (status.state === 'completed') {
        setBusy(false);
        window.clearInterval(pollTimer); pollTimer = null;
        toast('Training completed. The new model version is now active.');
        await loadMetrics();
      } else if (status.state === 'failed' || status.state === 'cancelled') {
        setBusy(false);
        window.clearInterval(pollTimer); pollTimer = null;
        toast(status.message || `Training ${status.state}.`, status.state === 'failed' ? 'error' : 'success');
      }
    } catch (error) {
      $('progressMessage').textContent = `Could not read training status: ${error.message}`;
    } finally {
      pollInFlight = false;
    }
  }

  function renderStatus(status) {
    const progress = Math.max(0, Math.min(100, Number(status.progress || 0)));
    $('progressStatusLabel').textContent = (status.state || 'idle').replaceAll('_', ' ').toUpperCase();
    $('progressMessage').textContent = status.message || 'Ready when you are';
    $('progressPercent').textContent = `${progress}%`;
    $('trainingProgressBar').style.width = `${progress}%`;
    $('progressModel').textContent = status.model ? status.model.replaceAll('_', ' ') : '—';
    $('progressPhase').textContent = status.phase || '—';
    $('progressEpoch').textContent = status.epoch ? `${status.epoch} / ${status.epochs || '—'}` : '—';
    $('trainLossValue').textContent = Number.isFinite(status.train_loss) ? format(status.train_loss, 4) : '—';
    $('valLossValue').textContent = Number.isFinite(status.val_loss) ? format(status.val_loss, 4) : '—';
    $('valAccuracyValue').textContent = Number.isFinite(status.val_accuracy) ? `${(status.val_accuracy * 100).toFixed(1)}%` : '—';
    if (status.job_id) { activeJobId = status.job_id; $('jobIdLabel').textContent = `JOB · ${status.job_id}`; }
    const active = ['starting', 'running'].includes(status.state);
    setBusy(active);
  }

  async function loadMetrics() {
    try {
      const data = await api('/api/training/metrics');
      if (!data.available || !data.metrics?.models) {
        $('evaluationContent').textContent = data.message
          || 'Evaluation results will be available after a successful training run.';
        $('evaluationContent').className = 'evaluation-empty';
        return;
      }
      const models = data.metrics.models;
      const rows = Object.entries(models).map(([name, info]) => {
        const test = info.test || {};
        return `<tr><td>${name === 'mobilenet' ? 'MobileNetV2' : 'Custom CNN'}</td><td><strong>${(Number(test.accuracy || 0) * 100).toFixed(1)}%</strong></td><td>${(Number(test.balanced_accuracy || 0) * 100).toFixed(1)}%</td><td>${Number(test.inference_ms_per_image || 0).toFixed(2)} ms</td></tr>`;
      }).join('');
      $('evaluationContent').className = '';
      $('evaluationContent').innerHTML = `<table class="evaluation-table"><thead><tr><th>MODEL</th><th>TEST ACCURACY</th><th>BALANCED ACC.</th><th>INFERENCE / IMAGE</th></tr></thead><tbody>${rows}</tbody></table>`;
    } catch (error) { toast(`Could not load evaluation: ${error.message}`, 'error'); }
  }

  async function refresh() {
    try {
      const status = await api('/api/training/status');
      renderStatus(status);
      if (status.history) updateChart(status.history);
      if (['starting', 'running'].includes(status.state)) beginPolling();
      else if (pollTimer) { window.clearInterval(pollTimer); pollTimer = null; }
      const logs = await api('/api/training/logs');
      $('trainingLog').textContent = logs.logs || 'No training output yet.';
      const metricsData = await api('/api/training/metrics');
      if (metricsData.available && metricsData.metrics?.histories) {
        const histories = metricsData.metrics.histories;
        const latest = histories.mobilenetv2 || histories.custom_cnn || histories.mobilenetv2_head;
        if (latest) updateChart(latest);
      }
      await loadMetrics();
      if (latestHistory) drawHistory(latestHistory);
    } catch (error) { toast(`Training monitor unavailable: ${error.message}`, 'error'); }
  }

  document.querySelectorAll('input[name="trainModel"]').forEach((radio) => radio.addEventListener('change', () => {
    document.querySelectorAll('.model-choice').forEach((card) => card.classList.toggle('selected', card.querySelector('input').checked));
  }));
  ['epochs','patience','headEpochs','fineEpochs','mobilePatience','cnnLr','headLr','backboneLr','classifierLr','weightDecay'].forEach((id) => $(id).addEventListener('input', updateSliderLabels));
  $('trainRatio').addEventListener('input', () => adjustRatios('trainRatio'));
  $('valRatio').addEventListener('input', () => adjustRatios('valRatio'));
  $('startTrainingBtn').addEventListener('click', startTraining);
  $('cancelTrainingBtn').addEventListener('click', async () => {
    if (!window.confirm('Stop the current training process? The previous active checkpoint version will remain unchanged.')) return;
    try { await api('/api/training/cancel', { method: 'POST' }); toast('Training cancellation requested.'); }
    catch (error) { toast(error.message, 'error'); }
  });
  $('refreshMetricsBtn').addEventListener('click', loadMetrics);

  window.addEventListener('resize', () => { if (latestHistory) drawHistory(latestHistory); });
  updateSliderLabels();
  window.GestureTraining = { refresh };
})();
