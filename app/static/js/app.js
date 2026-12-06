const $ = (id) => document.getElementById(id);
const api = async (path, options = {}) => {
  const response = await fetch(path, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.detail || `Request failed (${response.status})`);
  return body;
};

let lastParking = null;
let toastTimer = null;

function toast(message, error = false) {
  const element = $('toast');
  element.textContent = message;
  element.style.background = error ? '#402b30' : '#243a34';
  element.style.borderColor = error ? '#86515a' : '#397b5e';
  element.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => element.classList.remove('show'), 3200);
}

function setCameraPill(camera) {
  const pill = $('camera-pill');
  if (camera.running && !camera.error) {
    pill.className = 'status-pill status-ok';
    pill.innerHTML = '<i></i> Source running';
  } else if (camera.error) {
    pill.className = 'status-pill status-error';
    pill.innerHTML = '<i></i> Source error';
  } else {
    pill.className = 'status-pill status-warn';
    pill.innerHTML = '<i></i> Source stopped';
  }
  $('feed-empty').classList.toggle('visible', !camera.running);
  $('feed-label').style.visibility = camera.running ? 'visible' : 'hidden';
  $('source-label').textContent = `SOURCE: ${(camera.mode || 'STOPPED').toUpperCase()}`;
}

function renderParking(data) {
  lastParking = data;
  $('total-count').textContent = data.total;
  $('free-count').textContent = data.free;
  $('occupied-count').textContent = data.occupied;
  $('unknown-count').textContent = data.unknown;
  $('occupancy-pct').textContent = `${data.occupancy_pct.toFixed(1)}%`;
  $('occupancy-bar').style.width = `${Math.min(100, data.occupancy_pct)}%`;
  const grid = $('slot-grid');
  grid.innerHTML = '';
  $('slot-empty').hidden = data.total !== 0;
  if (!data.slots.length) {
    grid.innerHTML = '<div class="placeholder-line">No calibrated parking bays.</div>';
    return;
  }
  data.slots.forEach((slot) => {
    const chip = document.createElement('div');
    const status = (slot.status || 'UNKNOWN').toLowerCase();
    chip.className = `slot-chip ${status}`;
    const name = document.createElement('strong');
    name.textContent = slot.id;
    const label = document.createElement('span');
    label.textContent = status;
    chip.append(name, label);
    grid.appendChild(chip);
  });
}

function drawHistory(samples) {
  const canvas = $('history-chart');
  const rect = canvas.getBoundingClientRect();
  if (rect.width < 10) return;
  const ratio = window.devicePixelRatio || 1;
  const width = Math.floor(rect.width * ratio);
  const height = Math.floor(150 * ratio);
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, width, height);
  const pad = { left: 26 * ratio, right: 8 * ratio, top: 12 * ratio, bottom: 20 * ratio };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;
  ctx.font = `${9 * ratio}px system-ui`;
  ctx.strokeStyle = '#2a3a44';
  ctx.fillStyle = '#748893';
  for (let tick = 0; tick <= 4; tick++) {
    const y = pad.top + plotH * tick / 4;
    ctx.beginPath(); ctx.moveTo(pad.left, y); ctx.lineTo(width - pad.right, y); ctx.stroke();
    ctx.fillText(`${100 - tick * 25}%`, 0, y + 3 * ratio);
  }
  if (!samples.length) {
    ctx.fillStyle = '#7e909b'; ctx.fillText('History will appear after the first database sample.', pad.left, pad.top + plotH / 2);
    $('history-note').textContent = 'Waiting for first sample';
    return;
  }
  const visible = samples.slice(-45);
  const pointY = (sample, key) => { const total = Math.max(1, Number(sample.total) || 0); const pct = (Number(sample[key]) || 0) / total; return pad.top + plotH * (1 - pct); };
  const drawLine = (key, stroke) => {
    if (visible.length < 2) return;
    ctx.beginPath();
    visible.forEach((sample, index) => {
      const x = pad.left + plotW * index / Math.max(1, visible.length - 1);
      const y = pointY(sample, key);
      if (index === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = stroke; ctx.lineWidth = 2 * ratio; ctx.stroke();
  };
  drawLine('free', '#54d69a');
  drawLine('occupied', '#f07878');
  $('history-note').textContent = `${visible.length} local samples · latest first refreshed`;
}

async function refresh() {
  try {
    const [status, parking, history, emissions] = await Promise.all([
      api('/api/status'), api('/api/parking'), api('/api/parking/history?limit=100'), api('/api/emissions'),
    ]);
    setCameraPill(status.camera);
    renderParking(parking);
    drawHistory(history.samples || []);
    $('fuel-saved').innerHTML = `${Number(emissions.potential_fuel_litres).toFixed(4)} <small>L</small>`;
    $('co2-saved').innerHTML = `${Number(emissions.potential_co2_kg).toFixed(4)} <small>kg</small>`;
    $('idle-saved').innerHTML = `${Number(emissions.potential_idle_time_minutes).toFixed(2)} <small>min</small>`;
    $('emissions-method').textContent = emissions.methodology;
    const assumptions = emissions.assumptions;
    $('assumptions').innerHTML = `Vacancy announcements counted: <b>${emissions.vacancy_announcements}</b><br>Idle fuel consumption: <b>${assumptions.idle_fuel_litres_per_hour} L/hour</b><br>CO₂ factor: <b>${assumptions.co2_kg_per_litre} kg/L</b><br>Assumed time avoided per vacancy: <b>${assumptions.avoided_search_seconds_per_vacancy} seconds</b>`;
  } catch (error) {
    setCameraPill({ running: false, error: true, mode: 'unknown' });
    console.error(error);
  }
}

async function loadConfig() {
  try {
    const result = await api('/api/config');
    const vision = result.settings?.vision || {};
    $('pixel-threshold').value = vision.pixel_delta_threshold ?? 28;
    $('ratio-threshold').value = vision.occupancy_ratio_threshold ?? 0.10;
    $('stable-frames').value = vision.consecutive_frames ?? 3;
    $('detection-interval').value = vision.detection_interval_seconds ?? 0.20;
  } catch (error) { toast(`Could not load configuration: ${error.message}`, true); }
}

$('save-config').addEventListener('click', async () => {
  const vision = {
    pixel_delta_threshold: Number($('pixel-threshold').value),
    occupancy_ratio_threshold: Number($('ratio-threshold').value),
    consecutive_frames: Number($('stable-frames').value),
    detection_interval_seconds: Number($('detection-interval').value),
  };
  try {
    await api('/api/config', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ vision }) });
    toast('Detection settings saved and applied');
  } catch (error) { toast(error.message, true); }
});

async function loadVideos() {
  try {
    const data = await api('/api/videos');
    const select = $('video-select');
    select.innerHTML = '';
    (data.videos || []).forEach((name) => {
      const option = document.createElement('option'); option.value = name; option.textContent = name; select.appendChild(option);
    });
    if (!data.videos.length) {
      const option = document.createElement('option'); option.value = ''; option.textContent = 'Upload a video first'; select.appendChild(option);
    }
  } catch (error) { console.error(error); }
}

$('source-mode').addEventListener('change', (event) => {
  const mode = event.target.value;
  $('device-index').hidden = mode !== 'webcam';
  $('video-select').hidden = mode !== 'video';
});
$('start-camera').addEventListener('click', async () => {
  const mode = $('source-mode').value;
  const payload = { mode, device_index: Number($('device-index').value || 0), video_name: $('video-select').value || '' };
  try {
    await api('/api/camera/start', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
    $('camera-feed').src = `/api/stream.mjpg?session=${Date.now()}`;
    toast(`${mode === 'demo' ? 'Synthetic demo' : mode === 'webcam' ? 'Camera' : 'Video'} source started`);
    setTimeout(refresh, 800);
  } catch (error) { toast(error.message, true); }
});
$('stop-camera').addEventListener('click', async () => {
  try { await api('/api/camera/stop', { method: 'POST' }); toast('Video source stopped'); await refresh(); }
  catch (error) { toast(error.message, true); }
});
$('video-file').addEventListener('change', async (event) => {
  const file = event.target.files?.[0];
  if (!file) return;
  $('upload-status').textContent = `Uploading ${file.name}…`;
  try {
    const result = await api(`/api/video/upload?filename=${encodeURIComponent(file.name)}`, {
      method: 'POST', headers: { 'Content-Type': 'application/octet-stream' }, body: file,
    });
    $('upload-status').textContent = `${result.video_name} uploaded`;
    $('source-mode').value = 'video'; $('device-index').hidden = true; $('video-select').hidden = false;
    await loadVideos(); $('video-select').value = result.video_name;
    toast('Video uploaded and ready to process');
  } catch (error) { $('upload-status').textContent = error.message; toast(error.message, true); }
  event.target.value = '';
});
$('assumptions-toggle').addEventListener('click', () => {
  const box = $('assumptions'); box.hidden = !box.hidden;
  $('assumptions-toggle').textContent = box.hidden ? 'View estimation assumptions +' : 'Hide estimation assumptions −';
});
$('camera-feed').addEventListener('error', () => $('feed-empty').classList.add('visible'));
$('camera-feed').addEventListener('load', () => $('feed-empty').classList.remove('visible'));

function updateClock() { $('clock').textContent = new Date().toLocaleTimeString([], { hour12: false }); }
updateClock(); setInterval(updateClock, 1000);
loadVideos(); loadConfig(); refresh(); setInterval(refresh, 2000);
window.addEventListener('resize', () => { if (lastParking) api('/api/parking/history?limit=100').then((r) => drawHistory(r.samples || [])).catch(() => {}); });
