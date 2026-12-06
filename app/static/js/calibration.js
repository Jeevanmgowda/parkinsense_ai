const cal$ = (id) => document.getElementById(id);
const calApi = async (path, options = {}) => {
  const response = await fetch(path, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.detail || `Request failed: ${response.status}`);
  return data;
};

const image = cal$('calibration-image');
const canvas = cal$('calibration-canvas');
const context = canvas.getContext('2d');
let frameWidth = 0;
let frameHeight = 0;
let slots = [];
let currentPoints = [];
let selectedIndex = -1;

function setMessage(message, error = false) {
  cal$('calibration-message').textContent = message;
  cal$('calibration-message').style.color = error ? '#f18c8c' : '#89dfb2';
}

function fitCanvas() {
  if (!frameWidth || !frameHeight) return;
  const bounds = image.getBoundingClientRect();
  canvas.style.width = `${bounds.width}px`;
  canvas.style.height = `${bounds.height}px`;
  canvas.width = frameWidth;
  canvas.height = frameHeight;
  cal$('calibration-stage').style.height = `${bounds.height}px`;
  draw();
}

function draw() {
  if (!frameWidth || !frameHeight) return;
  context.clearRect(0, 0, canvas.width, canvas.height);
  slots.forEach((slot, index) => {
    const points = slot.polygon || [];
    if (points.length < 2) return;
    context.beginPath();
    context.moveTo(points[0][0], points[0][1]);
    points.slice(1).forEach(([x, y]) => context.lineTo(x, y));
    context.closePath();
    context.fillStyle = index === selectedIndex ? 'rgba(255,190,86,.22)' : 'rgba(66,205,142,.16)';
    context.strokeStyle = index === selectedIndex ? '#f2bd67' : '#59dc9e';
    context.lineWidth = Math.max(2, frameWidth / 640);
    context.fill(); context.stroke();
    const [x, y] = points[0];
    context.font = `bold ${Math.max(16, frameWidth / 75)}px system-ui`;
    context.lineWidth = 4; context.strokeStyle = '#08130e'; context.strokeText(slot.id, x + 6, y + 24);
    context.fillStyle = '#ffffff'; context.fillText(slot.id, x + 6, y + 24);
  });
  if (currentPoints.length) {
    context.beginPath(); context.moveTo(currentPoints[0][0], currentPoints[0][1]);
    currentPoints.slice(1).forEach(([x, y]) => context.lineTo(x, y));
    context.strokeStyle = '#f3c46f'; context.lineWidth = Math.max(2, frameWidth / 640); context.stroke();
    currentPoints.forEach(([x, y]) => { context.beginPath(); context.arc(x, y, Math.max(4, frameWidth / 190), 0, Math.PI * 2); context.fillStyle = '#f3c46f'; context.fill(); });
  }
}

function renderList() {
  const list = cal$('calibration-list');
  list.innerHTML = '';
  cal$('slot-total-tag').textContent = `${slots.length} slots`;
  if (!slots.length) {
    list.innerHTML = '<div class="placeholder-line">No slots loaded. Draw one on the camera frame.</div>';
    return;
  }
  slots.forEach((slot, index) => {
    const row = document.createElement('div'); row.className = 'calibration-row';
    const name = document.createElement('span'); name.textContent = `${slot.id} · ${slot.polygon.length} points`;
    const remove = document.createElement('button'); remove.type = 'button'; remove.textContent = 'Remove';
    remove.addEventListener('click', () => { slots.splice(index, 1); selectedIndex = -1; renderList(); draw(); });
    row.append(name, remove); list.appendChild(row);
  });
}

async function loadFrame() {
  try {
    const url = `/api/frame.jpg?t=${Date.now()}`;
    const probe = new Image();
    probe.onload = () => {
      frameWidth = probe.naturalWidth; frameHeight = probe.naturalHeight;
      image.src = url;
      cal$('frame-status').textContent = `${frameWidth} × ${frameHeight}`;
      cal$('calibration-empty').style.display = 'none';
      requestAnimationFrame(fitCanvas);
    };
    probe.onerror = () => { cal$('calibration-empty').style.display = 'block'; cal$('frame-status').textContent = 'No camera frame'; };
    probe.src = url;
  } catch (error) { setMessage(error.message, true); }
}

async function loadCalibration() {
  try {
    const calibration = await calApi('/api/calibration');
    slots = calibration.slots || [];
    if (calibration.frame_width) frameWidth = calibration.frame_width;
    if (calibration.frame_height) frameHeight = calibration.frame_height;
    renderList(); draw();
  } catch (error) { setMessage(error.message, true); }
}

canvas.addEventListener('click', (event) => {
  const rect = canvas.getBoundingClientRect();
  if (!rect.width || !frameWidth) return;
  const x = (event.clientX - rect.left) * frameWidth / rect.width;
  const y = (event.clientY - rect.top) * frameHeight / rect.height;
  currentPoints.push([Math.round(x), Math.round(y)]); draw();
});
cal$('undo-point').addEventListener('click', () => { currentPoints.pop(); draw(); });
cal$('clear-current').addEventListener('click', () => { currentPoints = []; draw(); });
cal$('finish-slot').addEventListener('click', () => {
  const id = cal$('slot-id').value.trim();
  if (!id) return setMessage('Enter a slot ID first.', true);
  if (currentPoints.length < 3) return setMessage('A parking slot polygon needs at least three points.', true);
  if (slots.some((slot) => slot.id === id)) return setMessage(`Slot ID ${id} already exists.`, true);
  slots.push({ id, polygon: currentPoints.map((point) => [...point]) });
  currentPoints = []; selectedIndex = -1; renderList(); draw();
  cal$('slot-id').value = nextSlotId(id);
  setMessage(`Added slot ${id}. Save calibration when all bays are defined.`);
});
function nextSlotId(current) {
  const match = current.match(/^([A-Za-z]+)(\d+)$/);
  return match ? `${match[1]}${Number(match[2]) + 1}` : `${current}_2`;
}
cal$('save-calibration').addEventListener('click', async () => {
  if (!frameWidth || !frameHeight) return setMessage('Load a camera frame before saving calibration.', true);
  if (!slots.length) return setMessage('Add at least one parking slot before saving.', true);
  try {
    const result = await calApi('/api/calibration/save', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ frame_width: frameWidth, frame_height: frameHeight, slots }),
    });
    setMessage(`Saved ${result.slot_count} parking bays to config/parking_slots.json.`);
  } catch (error) { setMessage(error.message, true); }
});
cal$('capture-reference').addEventListener('click', async () => {
  if (!slots.length) return setMessage('Save at least one calibrated slot before capturing a reference.', true);
  try {
    const result = await calApi('/api/calibration/reference', { method: 'POST' });
    cal$('reference-status').textContent = `Reference captured: ${result.width} × ${result.height}.`;
    setMessage('Empty-lot reference captured. Occupancy classification is now active.');
  } catch (error) { setMessage(error.message, true); }
});
cal$('refresh-frame').addEventListener('click', loadFrame);
image.addEventListener('load', fitCanvas);
window.addEventListener('resize', fitCanvas);
loadFrame(); loadCalibration();
