(() => {
  const $ = (id) => document.getElementById(id);
  const api = (...args) => window.GestureDashboard.api(...args);
  const toast = (...args) => window.GestureDashboard.toast(...args);
  let lastPayload = null;

  const titleCase = (text) => text.replaceAll('_', ' ').replace(/\b\w/g, (letter) => letter.toUpperCase());

  function renderCounts(payload) {
    $('datasetTotal').textContent = payload.total;
    const grid = $('classCountGrid');
    const fragment = document.createDocumentFragment();
    for (const name of payload.classes) {
      const card = document.createElement('div');
      card.className = 'class-count-card';
      const top = document.createElement('div');
      top.className = 'class-count-top';
      const dot = document.createElement('span');
      dot.className = 'class-dot';
      const label = document.createElement('small');
      label.textContent = name.replaceAll('_', ' ');
      top.append(dot, label);
      const count = document.createElement('strong');
      count.textContent = payload.counts[name] || 0;
      const imageLabel = document.createElement('small');
      imageLabel.textContent = 'images';
      card.append(top, count, imageLabel);
      fragment.append(card);
    }
    grid.replaceChildren(fragment);
  }

  function renderGallery(images) {
    $('galleryCount').textContent = `${images.length} image${images.length === 1 ? '' : 's'}`;
    const gallery = $('imageGallery');
    if (!images.length) {
      const empty = document.createElement('div');
      empty.className = 'empty-state';
      empty.innerHTML = '<div class="empty-icon">▧</div><strong>No images to display</strong><span>Add samples to your dataset to see them here.</span>';
      gallery.replaceChildren(empty);
      return;
    }
    const fragment = document.createDocumentFragment();
    for (const image of images) {
      const card = document.createElement('article');
      card.className = 'image-card';
      const thumbnail = document.createElement('img');
      thumbnail.src = image.url;
      thumbnail.alt = `${titleCase(image.class_name)} training sample`;
      thumbnail.loading = 'lazy';
      const info = document.createElement('div');
      info.className = 'image-card-info';
      const details = document.createElement('div');
      const name = document.createElement('strong');
      name.textContent = image.name;
      name.title = image.name;
      const metadata = document.createElement('small');
      metadata.textContent = `${titleCase(image.class_name)} · ${(image.size / 1024).toFixed(0)} KB`;
      details.append(name, metadata);
      const button = document.createElement('button');
      button.className = 'delete-image';
      button.dataset.path = image.path;
      button.title = 'Delete sample';
      button.setAttribute('aria-label', `Delete ${image.name}`);
      button.textContent = '×';
      button.addEventListener('click', () => removeImage(button.dataset.path));
      info.append(details, button);
      card.append(thumbnail, info);
      fragment.append(card);
    }
    gallery.replaceChildren(fragment);
  }

  async function refresh() {
    try {
      const filter = $('datasetFilter').value;
      const payload = await api(`/api/dataset${filter ? `?class=${encodeURIComponent(filter)}` : ''}`);
      lastPayload = payload;
      renderCounts(payload);
      renderGallery(payload.images);
    } catch (error) { toast(`Could not load dataset: ${error.message}`, 'error'); }
  }

  async function removeImage(path) {
    if (!window.confirm(`Delete this image from the ${path.split('/')[0]} class? This cannot be undone.`)) return;
    try {
      await api('/api/dataset/delete', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ path }),
      });
      toast('Dataset image deleted.');
      await refresh();
    } catch (error) { toast(error.message, 'error'); }
  }

  async function uploadFiles(files) {
    if (!files.length) return;
    const form = new FormData();
    form.append('class', $('uploadClass').value);
    if ($('datasetSession').value.trim()) form.append('session', $('datasetSession').value.trim());
    Array.from(files).forEach((file) => form.append('files', file, file.name));
    try {
      const response = await fetch('/api/dataset/upload', { method: 'POST', body: form });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || 'Upload failed');
      const errors = data.errors || [];
      toast(`${data.count} image${data.count === 1 ? '' : 's'} added to ${titleCase($('uploadClass').value)}${errors.length ? ` · ${errors.length} skipped` : ''}.`, errors.length ? 'error' : 'success');
      await refresh();
    } catch (error) { toast(error.message, 'error'); }
    $('datasetFiles').value = '';
  }

  async function captureCurrentFrame() {
    const blob = await window.GestureDashboard.captureFrameBlob();
    if (!blob) {
      toast('Start the camera on the Control Center before capturing a sample.', 'error');
      return;
    }
    const form = new FormData();
    form.append('class', $('captureClass').value);
    if ($('datasetSession').value.trim()) form.append('session', $('datasetSession').value.trim());
    form.append('image', blob, 'webcam-capture.jpg');
    try {
      await api('/api/dataset/capture', { method: 'POST', body: form });
      toast(`Captured a clean ${titleCase($('captureClass').value)} sample.`);
      await refresh();
    } catch (error) { toast(error.message, 'error'); }
  }

  $('datasetFilter').addEventListener('change', refresh);
  $('datasetFiles').addEventListener('change', (event) => uploadFiles(event.target.files));
  $('captureFrameBtn').addEventListener('click', captureCurrentFrame);
  window.GestureDataset = { refresh };
})();
