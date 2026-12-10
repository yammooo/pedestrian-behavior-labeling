'use strict';

const $ = id => document.getElementById(id);
const video = $('video');
const seek = $('seek');
const timeline = $('timeline');
const state = {
  task: null,
  labels: [],
  range: null,
  pending: Promise.resolve(),
  busy: false,
  clock: null,
};

async function api(path, body) {
  const request = body === undefined ? {} : {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(body),
  };
  const response = await fetch('/api/' + path, request);
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || `Request failed (${response.status})`);
  return result;
}

function showError(message = '') {
  $('error').textContent = message;
}

function show(section) {
  for (const id of ['welcome', 'paused', 'done', 'work']) $(id).hidden = id !== section;
}

function setBusy(value) {
  state.busy = value;
  for (const id of ['open', 'refresh', 'resume', 'play', 'back', 'forward', 'seek', 'range-start',
                    'range-end', 'cross', 'other', 'fill', 'pause-study', 'submit']) {
    $(id).disabled = value;
  }
}

function stopClock() {
  clearInterval(state.clock);
  state.clock = null;
}

function startClock(activeMs) {
  stopClock();
  const started = performance.now();
  function update() {
    const seconds = (activeMs + performance.now() - started) / 1000;
    $('elapsed').textContent = `Active ${seconds.toFixed(1)} s`;
  }
  update();
  state.clock = setInterval(update, 500);
}

function updatePlayhead(index) {
  seek.value = index;
  $('clock').textContent = `${(index / 5).toFixed(1)} s`;
  const line = timeline.querySelector('.playhead');
  if (line) line.style.left = `${100 * (index + .5) / state.labels.length}%`;
}

function renderTimeline() {
  timeline.replaceChildren();
  state.labels.forEach((value, index) => {
    const slot = document.createElement('div');
    slot.className = 'slot ' + (value === 1 ? 'cross' : value === 0 ? 'other' : 'blank');
    slot.dataset.index = index;
    const label = value === 1 ? 'Crossing' : value === 0 ? 'Not crossing' : 'Blank';
    slot.title = `${(index / 5).toFixed(1)} s · ${label}`;
    timeline.append(slot);
  });
  const line = document.createElement('div');
  line.className = 'playhead';
  timeline.append(line);
  updatePlayhead(+seek.value);
  renderSelection();
}

function renderSelection() {
  const bounds = state.range ? [...state.range].sort((a, b) => a - b) : null;
  for (let index = 0; index < state.labels.length; index++) {
    timeline.children[index].classList.toggle('selected', bounds !== null && index >= bounds[0] && index <= bounds[1]);
  }
  $('selection').textContent = bounds
    ? `Selected ${(bounds[0] / 5).toFixed(1)}–${(bounds[1] / 5).toFixed(1)} s`
    : 'No range selected';
}

function seekTo(index) {
  const slot = Math.max(0, Math.min(state.labels.length - 1, index));
  video.pause();
  video.currentTime = slot / 5;
  updatePlayhead(slot);
}

function saveDraft() {
  const body = {id: state.task.id, labels: [...state.labels]};
  $('status').textContent = 'Saving…';
  state.pending = state.pending.then(async () => {
    try {
      await api('draft', body);
      $('status').textContent = 'Saved';
      showError();
    } catch (error) {
      $('status').textContent = 'Draft save failed. Submit will retry with the full timeline.';
      showError(error.message);
    }
  });
}

function display(current) {
  const task = current.task;
  if (state.task?.id !== task?.id) {
    state.range = null;
    seek.value = 0;
    $('status').textContent = '';
  }
  state.task = task;
  const phase = current.phase === 'practice' ? 'Practice' : 'Study';
  $('intro').textContent = current.phase === 'practice' ? 'Practice tracks are separate from the timed sample.'
    : 'Label the pedestrian as Crossing or Not crossing across the full track.';
  $('progress').textContent = task ? `${phase} · ${current.completed}/${current.total}` : 'Complete';
  stopClock();
  if (!task || task.state === 'waiting') {
    video.pause();
    video.removeAttribute('src');
    video.load();
    $('welcome-title').textContent = `${phase} ready`;
    show(task ? 'welcome' : 'done');
    return;
  }
  state.labels = [...task.labels];
  seek.max = state.labels.length - 1;
  renderTimeline();
  if (task.state === 'paused') {
    video.pause();
    show('paused');
  } else {
    startClock(task.active_ms);
    show('work');
  }
}

function loadVideo(url) {
  if (video.getAttribute('src') === url && video.readyState >= 2) return Promise.resolve();
  return new Promise((resolve, reject) => {
    function cleanup() {
      video.removeEventListener('loadeddata', ready);
      video.removeEventListener('error', failed);
    }
    function ready() {
      cleanup();
      resolve();
    }
    function failed() {
      cleanup();
      reject(new Error('Could not load this track video. Try Refresh.'));
    }
    video.addEventListener('loadeddata', ready);
    video.addEventListener('error', failed);
    video.src = url;
  });
}

async function refresh() {
  const current = await api('current');
  if (current.task && current.task.state !== 'waiting') {
    await loadVideo(current.task.media);
    display(await api('current'));
  } else {
    display(current);
  }
}

async function perform(action) {
  if (state.busy) return;
  setBusy(true);
  showError();
  try {
    await state.pending;
    if (action === 'current') {
      await refresh();
      return;
    }
    const task = state.task;
    const body = {id: task.id};
    if (action === 'ready') {
      $('open').textContent = 'Loading track…';
      await loadVideo(task.media);
    }
    if (action === 'pause' || action === 'submit') body.labels = [...state.labels];
    display(await api(action, body));
  } catch (error) {
    showError(error.message);
  } finally {
    setBusy(false);
    $('open').disabled = state.task?.state !== 'waiting';
    $('open').textContent = 'Open track';
  }
}

function assign(value) {
  if (!state.range) {
    $('status').textContent = 'Select a timeline range first.';
    return;
  }
  const [start, end] = [...state.range].sort((a, b) => a - b);
  for (let index = start; index <= end; index++) state.labels[index] = value;
  renderTimeline();
  saveDraft();
}

let drag = null;
timeline.addEventListener('pointerdown', event => {
  const slot = event.target.closest('.slot');
  if (!slot || state.busy || drag || event.button !== 0) return;
  event.preventDefault();
  const start = +slot.dataset.index;
  drag = {pointerId: event.pointerId, start};
  state.range = [start, start];
  timeline.setPointerCapture(event.pointerId);
  // Keep the pressed cell mounted throughout the gesture.
  renderSelection();
});
function extendSelection(event) {
  if (event.pointerId !== drag?.pointerId || state.busy) return;
  const rect = timeline.getBoundingClientRect();
  const offset = event.clientX - rect.left - timeline.clientLeft;
  const index = Math.floor(offset / timeline.clientWidth * state.labels.length);
  state.range = [drag.start, Math.max(0, Math.min(state.labels.length - 1, index))];
  renderSelection();
}
// A browser can release capture while the button is still held.
window.addEventListener('pointermove', event => {
  if (event.pointerId === drag?.pointerId && !(event.buttons & 1)) drag = null;
  extendSelection(event);
});
window.addEventListener('pointerup', event => {
  extendSelection(event);
  if (event.pointerId === drag?.pointerId) drag = null;
});
window.addEventListener('pointercancel', event => {
  if (event.pointerId === drag?.pointerId) drag = null;
});
window.addEventListener('blur', () => { drag = null; });

$('play').onclick = async () => {
  if (!video.paused) {
    video.pause();
    return;
  }
  if (video.ended) seekTo(0);
  try {
    await video.play();
  } catch (error) {
    showError(error.message);
  }
};
video.onplay = () => { $('play').textContent = 'Pause'; };
video.onpause = () => { $('play').textContent = 'Play'; };
video.ontimeupdate = () => {
  if (!state.labels.length || state.task?.state !== 'active') return;
  const index = Math.floor(video.currentTime * 5 + .0001);
  updatePlayhead(Math.min(state.labels.length - 1, index));
};
seek.oninput = () => seekTo(+seek.value);
$('back').onclick = () => seekTo(+seek.value - 1);
$('forward').onclick = () => seekTo(+seek.value + 1);
$('range-start').onclick = () => {
  state.range = [+seek.value, state.range?.[1] ?? +seek.value];
  renderSelection();
};
$('range-end').onclick = () => {
  state.range = [state.range?.[0] ?? +seek.value, +seek.value];
  renderSelection();
};
$('cross').onclick = () => assign(1);
$('other').onclick = () => assign(0);
$('fill').onclick = () => {
  state.labels = state.labels.map(value => value < 0 ? 0 : value);
  renderTimeline();
  saveDraft();
};
$('open').onclick = () => perform('ready');
$('refresh').onclick = () => perform('current');
$('resume').onclick = () => perform('resume');
$('pause-study').onclick = () => perform('pause');
$('submit').onclick = () => {
  if (state.labels.includes(-1)) {
    showError('Fill every blank interval before submitting.');
    return;
  }
  perform('submit');
};
window.addEventListener('keydown', event => {
  if ($('work').hidden || state.busy || event.target.matches('input,button')) return;
  if (event.code === 'Space') {
    event.preventDefault();
    $('play').click();
  }
  if (event.key === 'ArrowLeft') seekTo(+seek.value - 1);
  if (event.key === 'ArrowRight') seekTo(+seek.value + 1);
});
perform('current');
