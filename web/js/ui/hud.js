// Top HUD bar, dynamic K0..KN sensor toggles, floating 3D sensor pins,
// error banner, and subtle transient status toast.

import { getSensorStyle } from '../engine/palette.js';

export function formatPointsShort(n) {
  if (!Number.isFinite(n) || n < 0) return '--';
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`;
  if (n >= 1000) return `${(n / 1000).toFixed(1)}k`;
  return String(Math.round(n));
}

export function formatPointsWithUnit(n) {
  if (!Number.isFinite(n) || n < 0) return '-- pts';
  return `${formatPointsShort(n)} pts`;
}

export function formatSyncOffset(usec) {
  if (!Number.isFinite(usec) || usec === 0) return '0 \u00b5s';
  return `${usec > 0 ? '+' : ''}${Math.round(usec)} \u00b5s`;
}

export function formatDemoModeLabel(mode) {
  return mode === 'NFOV_2X2BINNED' ? 'NFOV 320\u00d7288' : 'NFOV 640\u00d7576';
}

function formatConnShort(connState) {
  switch (connState) {
    case 'connected':
      return 'Live';
    case 'connecting':
      return 'Connecting';
    case 'reconnecting':
      return 'Reconnecting';
    default:
      return 'Offline';
  }
}

export function createHud({
  onSelectSource,
  onToggleSensor,
  onSelectPreset,
  onToggleFeeds,
  onToggleControls,
  onToggleVr,
} = {}) {
  const $ = (id) => document.getElementById(id);

  const btnSourceDemo = $('btnSourceDemo');
  const btnSourceLive = $('btnSourceLive');
  const hudConnDot = $('hudConnDot');
  const hudModeReadout = $('hudModeReadout');
  const hudPointsReadout = $('hudPointsReadout');
  const hudFpsReadout = $('hudFpsReadout');
  const sensorToggles = $('sensorToggles');
  const sensorLabels = $('sensorLabels');
  const btnEnterVr = $('btnEnterVr');
  const btnEnterVrLabel = $('btnEnterVrLabel');
  const btnFeeds = $('btnFeeds');
  const btnControls = $('btnControls');
  const errorBanner = $('errorBanner');
  const errorMessage = $('errorMessage');
  const btnDismissError = $('btnDismissError');
  const liveStatusToast = $('liveStatusToast');

  const sensorBtns = new Map(); // sensorId -> { btn, dot, labelEl }
  const sensorPins = new Map(); // sensorId -> { pin, dot, labelEl }
  const sensorVisibleMap = new Map(); // sensorId -> boolean
  let toastTimer = null;

  btnSourceDemo.addEventListener('click', () => {
    if (!btnSourceDemo.disabled && onSelectSource) onSelectSource('demo');
  });
  btnSourceLive.addEventListener('click', () => {
    if (!btnSourceLive.disabled && onSelectSource) onSelectSource('live');
  });
  btnFeeds.addEventListener('click', () => {
    if (onToggleFeeds) onToggleFeeds();
  });
  btnControls.addEventListener('click', () => {
    if (onToggleControls) onToggleControls();
  });
  btnEnterVr.addEventListener('click', () => {
    if (onToggleVr) onToggleVr();
  });
  btnDismissError.addEventListener('click', () => hideError());

  function setSource(source, { hasDemo = true } = {}) {
    const isDemo = source === 'demo';
    btnSourceDemo.setAttribute('aria-pressed', String(isDemo));
    btnSourceLive.setAttribute('aria-pressed', String(!isDemo));
    btnSourceDemo.disabled = !hasDemo;
    btnSourceDemo.title = hasDemo
      ? 'Offline 3-camera K4AS demo'
      : 'Demo dataset is not available on this server';
    hudConnDot.hidden = isDemo;
    hudFpsReadout.classList.toggle('is-live', !isDemo);
  }

  function setMeta({
    source = 'demo',
    depthMode = 'NFOV_UNBINNED',
    connState = 'disconnected',
    wireFormat = '',
    resolutionText = '',
    activePoints = null,
    renderFps = null,
    recvFps = null,
  } = {}) {
    const isLive = source === 'live';
    hudConnDot.hidden = !isLive;
    if (isLive) {
      if (hudConnDot.dataset.state !== connState) {
        hudConnDot.dataset.state = connState;
      }
      let modeText = formatConnShort(connState);
      if (connState === 'connected') {
        const parts = [];
        if (wireFormat) parts.push(String(wireFormat).toUpperCase());
        if (resolutionText) parts.push(resolutionText);
        modeText = parts.length > 0 ? parts.join(' ') : 'Live';
      }
      if (hudModeReadout.textContent !== modeText) {
        hudModeReadout.textContent = modeText;
      }
    } else {
      const modeText = formatDemoModeLabel(depthMode);
      if (hudModeReadout.textContent !== modeText) {
        hudModeReadout.textContent = modeText;
      }
    }

    if (activePoints !== undefined) {
      const ptsText = formatPointsWithUnit(activePoints);
      if (hudPointsReadout.textContent !== ptsText) {
        hudPointsReadout.textContent = ptsText;
      }
    }

    hudFpsReadout.classList.toggle('is-live', isLive);
    const rText = Number.isFinite(renderFps) ? `${Math.round(renderFps)} fps` : '-- fps';
    let fpsText = rText;
    if (isLive) {
      const inText = Number.isFinite(recvFps) ? `${Math.round(recvFps)} in` : '-- in';
      fpsText = `${inText} \u00b7 ${rText}`;
    }
    if (hudFpsReadout.textContent !== fpsText) {
      hudFpsReadout.textContent = fpsText;
    }
  }

  function setSensors(sensors = []) {
    const list = Array.isArray(sensors) ? sensors : [];
    const seen = new Set();
    sensorVisibleMap.clear();

    for (let i = 0; i < list.length; i++) {
      const s = list[i];
      if (!s || !Number.isFinite(Number(s.sensorId))) continue;
      const sid = Number(s.sensorId);
      seen.add(sid);
      const hex = s.hex || getSensorStyle(s.slotIndex ?? sid).hex;
      const label = s.label || `K${sid}`;
      const visible = s.visible !== false;
      sensorVisibleMap.set(sid, visible);

      let entry = sensorBtns.get(sid);
      if (!entry) {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'hud-btn sensor-btn';
        btn.dataset.sensorId = String(sid);
        const dot = document.createElement('span');
        dot.className = 'sensor-dot';
        dot.setAttribute('aria-hidden', 'true');
        const labelEl = document.createElement('span');
        btn.append(dot, labelEl);
        btn.addEventListener('click', () => {
          if (onToggleSensor) onToggleSensor(sid);
        });
        entry = { btn, dot, labelEl };
        sensorBtns.set(sid, entry);
      }

      if (entry.btn.style.getPropertyValue('--sensor-color') !== hex) {
        entry.btn.style.setProperty('--sensor-color', hex);
      }
      if (entry.labelEl.textContent !== label) {
        entry.labelEl.textContent = label;
      }
      const pressed = String(visible);
      if (entry.btn.getAttribute('aria-pressed') !== pressed) {
        entry.btn.setAttribute('aria-pressed', pressed);
      }

      const rolePart = s.role ? ` (${s.role})` : '';
      const ariaLabel = `Toggle ${label}${rolePart}`;
      if (entry.btn.getAttribute('aria-label') !== ariaLabel) {
        entry.btn.setAttribute('aria-label', ariaLabel);
      }

      const titleParts = [`Toggle ${label}`];
      if (s.role) titleParts.push(s.role);
      if (Number.isFinite(s.syncDelayUsec)) {
        titleParts.push(formatSyncOffset(s.syncDelayUsec));
      } else if (s.width > 0 && s.height > 0) {
        titleParts.push(`${s.width}\u00d7${s.height}`);
      }
      const shortcut = i < 8 ? ` (${i + 1})` : '';
      const title = `${titleParts.join(' \u00b7 ')}${shortcut}`;
      if (entry.btn.title !== title) {
        entry.btn.title = title;
      }

      // Keep DOM order aligned without removing/recreating existing buttons.
      const curAtIdx = sensorToggles.children[i];
      if (curAtIdx !== entry.btn) {
        sensorToggles.insertBefore(entry.btn, curAtIdx || null);
      }
    }

    for (const [sid, entry] of Array.from(sensorBtns.entries())) {
      if (!seen.has(sid)) {
        entry.btn.remove();
        sensorBtns.delete(sid);
      }
    }

    sensorToggles.hidden = sensorBtns.size === 0;

    // Remove floating pins for sensors no longer present.
    for (const [sid, entry] of Array.from(sensorPins.entries())) {
      if (!seen.has(sid)) {
        entry.pin.remove();
        sensorPins.delete(sid);
      }
    }
  }

  function updateLabels(labels, showLabels = true) {
    if (!showLabels || !Array.isArray(labels) || labels.length === 0) {
      for (const entry of sensorPins.values()) {
        entry.pin.classList.add('is-hidden');
        entry.pin.tabIndex = -1;
      }
      return;
    }

    const seen = new Set();
    for (let i = 0; i < labels.length; i++) {
      const item = labels[i];
      if (!item || !Number.isFinite(Number(item.sensorId))) continue;
      const sid = Number(item.sensorId);
      seen.add(sid);

      const label = item.label || `K${sid}`;
      const hex = item.hex || getSensorStyle(sid).hex;
      const presetId = item.presetId || `k${sid}_pov`;

      let entry = sensorPins.get(sid);
      if (!entry) {
        const pin = document.createElement('button');
        pin.type = 'button';
        pin.className = 'sensor-pin is-hidden';
        pin.tabIndex = -1;
        pin.dataset.sensorId = String(sid);
        const dot = document.createElement('span');
        dot.className = 'sensor-dot';
        dot.setAttribute('aria-hidden', 'true');
        const labelEl = document.createElement('span');
        labelEl.className = 'sensor-pin__label';
        pin.append(dot, labelEl);
        pin.addEventListener('click', () => {
          const target = pin.dataset.preset;
          if (target && onSelectPreset) onSelectPreset(target);
        });
        sensorLabels.appendChild(pin);
        entry = { pin, dot, labelEl };
        sensorPins.set(sid, entry);
      }

      if (entry.pin.dataset.preset !== presetId) {
        entry.pin.dataset.preset = presetId;
      }
      if (entry.pin.style.getPropertyValue('--sensor-color') !== hex) {
        entry.pin.style.setProperty('--sensor-color', hex);
      }
      if (entry.labelEl.textContent !== label) {
        entry.labelEl.textContent = label;
        entry.pin.title = `View from ${label}`;
        entry.pin.setAttribute('aria-label', `View from ${label}`);
      }

      const show = Boolean(item.visible && Number.isFinite(item.x) && Number.isFinite(item.y));
      if (!show) {
        entry.pin.classList.add('is-hidden');
        entry.pin.tabIndex = -1;
        continue;
      }

      entry.pin.style.transform =
        `translate3d(${item.x.toFixed(1)}px, ${item.y.toFixed(1)}px, 0) translate(-50%, -100%)`;
      const isActive = sensorVisibleMap.has(sid) ? sensorVisibleMap.get(sid) : true;
      entry.pin.classList.toggle('is-inactive', !isActive);
      entry.pin.classList.remove('is-hidden');
      entry.pin.tabIndex = 0;
    }

    for (const [sid, entry] of sensorPins.entries()) {
      if (!seen.has(sid)) {
        entry.pin.classList.add('is-hidden');
        entry.pin.tabIndex = -1;
      }
    }
  }

  function setFeedsExpanded(open) {
    btnFeeds.setAttribute('aria-expanded', String(Boolean(open)));
  }

  function setControlsExpanded(open) {
    btnControls.setAttribute('aria-expanded', String(Boolean(open)));
  }

  function setXrState({ supported = false, presenting = false } = {}) {
    btnEnterVr.hidden = !supported && !presenting;
    const text = presenting ? 'Exit VR' : 'Enter VR';
    btnEnterVr.setAttribute('aria-pressed', String(Boolean(presenting)));
    btnEnterVr.setAttribute('aria-label', text);
    btnEnterVr.title = presenting ? 'Exit WebXR VR session' : 'Enter WebXR VR session';
    if (btnEnterVrLabel.textContent !== text) {
      btnEnterVrLabel.textContent = text;
    }
  }

  function showError(err) {
    const msg = err instanceof Error ? err.message : String(err || 'Unexpected error');
    errorMessage.textContent = msg;
    errorBanner.hidden = false;
  }

  function hideError() {
    errorBanner.hidden = true;
  }

  function showToast(text, durationMs = 2200) {
    if (toastTimer !== null) {
      window.clearTimeout(toastTimer);
      toastTimer = null;
    }
    if (!text) {
      liveStatusToast.hidden = true;
      return;
    }
    liveStatusToast.textContent = text;
    liveStatusToast.hidden = false;
    if (durationMs > 0) {
      toastTimer = window.setTimeout(() => {
        toastTimer = null;
        liveStatusToast.hidden = true;
      }, durationMs);
    }
  }

  function focusFeedsButton() {
    btnFeeds.focus();
  }

  function focusControlsButton() {
    btnControls.focus();
  }

  return {
    setSource,
    setMeta,
    setSensors,
    updateLabels,
    setFeedsExpanded,
    setControlsExpanded,
    setXrState,
    showError,
    hideError,
    showToast,
    focusFeedsButton,
    focusControlsButton,
  };
}
