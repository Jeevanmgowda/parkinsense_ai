const displayApi = async () => {
  const response = await fetch('/api/display', { cache: 'no-store' });
  if (!response.ok) throw new Error(`API ${response.status}`);
  return response.json();
};

function renderDisplay(data) {
  document.getElementById('available-count').textContent = String(data.available).padStart(2, '0');
  document.getElementById('total-count').textContent = `/ ${data.total} TOTAL`;
  const state = document.getElementById('availability-state');
  if (!data.camera_running) {
    state.textContent = 'PARKING CAMERA OFFLINE';
    state.style.background = '#3a2c20'; state.style.color = '#f0c47b';
  } else if (data.unknown > 0 && data.free + data.occupied === 0) {
    state.textContent = 'CALIBRATION / REFERENCE REQUIRED';
    state.style.background = '#3a2c20'; state.style.color = '#f0c47b';
  } else {
    state.textContent = data.available > 0 ? 'SPACES AVAILABLE — PLEASE PROCEED' : 'PARKING FULL';
    state.style.background = data.available > 0 ? '#1b3b2d' : '#3a2529';
    state.style.color = data.available > 0 ? '#85e4ae' : '#f18b8b';
  }
  const grid = document.getElementById('display-slot-grid');
  grid.innerHTML = '';
  if (!data.slots.length) {
    grid.innerHTML = '<div class="display-placeholder">No parking bays have been calibrated.</div>';
  }
  data.slots.forEach((slot) => {
    const status = (slot.status || 'UNKNOWN').toLowerCase();
    const card = document.createElement('div'); card.className = `display-slot ${status}`;
    const id = document.createElement('strong'); id.textContent = slot.id;
    const label = document.createElement('span'); label.textContent = status;
    card.append(id, label); grid.appendChild(card);
  });
  document.getElementById('updated-label').textContent = `UPDATED ${new Date(data.updated_at * 1000).toLocaleTimeString([], { hour12: false })}`;
}

async function refreshDisplay() {
  try { renderDisplay(await displayApi()); }
  catch (error) {
    document.getElementById('availability-state').textContent = 'CONNECTION TO PARKING SYSTEM LOST';
    document.getElementById('updated-label').textContent = 'RETRYING…';
    console.error(error);
  }
}
function updateDisplayClock() { document.getElementById('display-clock').textContent = new Date().toLocaleTimeString([], { hour12: false }); }
updateDisplayClock(); setInterval(updateDisplayClock, 1000); refreshDisplay(); setInterval(refreshDisplay, 1500);
