// Dynamic 1..N 2D sensor feeds tray (Depth / IR / RGB).
// Completely skipped while hidden; throttled to ~15 Hz in live mode and
// rendered only on frame/state changes in demo mode.

import { getSensorStyle } from '../engine/palette.js';
import { normalizeRotationCw } from '../engine/math3d.js';
import {
  feedCanvasPointToGrid,
  feedGridToCanvasPoint,
  renderNormalizedFrameFeed,
} from '../protocol/k4a_data.js';
import { formatPointsShort, formatSyncOffset } from './hud.js';

const FEED_CHANNELS = ['depth', 'ir', 'rgb'];
const LIVE_MIN_INTERVAL_MS = 66; // ~15 Hz
const SVG_NS = 'http://www.w3.org/2000/svg';

function makeRotateIcon(clockwise) {
  const svg = document.createElementNS(SVG_NS, 'svg');
  svg.setAttribute('viewBox', '0 0 16 16');
  svg.setAttribute('width', '12');
  svg.setAttribute('height', '12');
  svg.setAttribute('fill', 'none');
  svg.setAttribute('stroke', 'currentColor');
  svg.setAttribute('stroke-width', '1.6');
  svg.setAttribute('stroke-linecap', 'round');
  svg.setAttribute('stroke-linejoin', 'round');
  svg.setAttribute('aria-hidden', 'true');
  svg.setAttribute('focusable', 'false');
  const arc = document.createElementNS(SVG_NS, 'path');
  const head = document.createElementNS(SVG_NS, 'polyline');
  if (clockwise) {
    arc.setAttribute('d', 'M12.5 8a4.5 4.5 0 1 1-1.3-3.2L13 6.5');
    head.setAttribute('points', '13 3 13 6.5 9.5 6.5');
  } else {
    arc.setAttribute('d', 'M3.5 8a4.5 4.5 0 1 0 1.3-3.2L3 6.5');
    head.setAttribute('points', '3 3 3 6.5 6.5 6.5');
  }
  svg.append(arc, head);
  return svg;
}

function drawPickMarker(canvas, pt) {
  if (!canvas || !pt || typeof canvas.getContext !== 'function') return;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  ctx.save();
  ctx.beginPath();
  ctx.arc(pt.x, pt.y, 9, 0, Math.PI * 2);
  ctx.strokeStyle = 'rgba(5, 7, 10, 0.85)';
  ctx.lineWidth = 4;
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(pt.x, pt.y, 9, 0, Math.PI * 2);
  ctx.strokeStyle = '#7dd8f0';
  ctx.lineWidth = 2;
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(pt.x, pt.y, 2.5, 0, Math.PI * 2);
  ctx.fillStyle = '#eef2f6';
  ctx.fill();
  ctx.restore();
}

function chooseDesktopCols(count) {
  if (count <= 1) return 1;
  if (count === 2 || count === 4) return 2;
  return 3;
}

export function createFeedsTray({
  onClose,
  onChannelChange,
  onColorControlsChange,
  onRotateSensor,
  onPickFloorPoint,
  onPickFloorApply,
  onPickFloorCancel,
} = {}) {
  const $ = (id) => document.getElementById(id);

  const tray = $('feedsTray');
  const grid = $('feedsGrid');
  const noteEl = $('feedsNote');
  const pickBar = $('feedsPickBar');
  const pickTextEl = $('feedsPickText');
  const btnPickApply = $('btnFeedsPickApply');
  const btnPickCancel = $('btnFeedsPickCancel');
  const emptyEl = $('feedsEmpty');
  const btnClose = $('btnCloseFeeds');
  const channelButtons = Array.from(tray.querySelectorAll('[data-channel]'));

  const expSection = $('feedsExposureSection');
  const btnExpToggle = $('btnFeedExpToggle');
  const expMetaEl = $('feedsExpMeta');
  const expBody = $('feedsExpBody');
  const btnExpAuto = $('btnFeedExpAuto');
  const btnExpManual = $('btnFeedExpManual');
  const btnBacklight = $('btnFeedBacklight');
  const sliderExposure = $('sliderFeedExposure');
  const valExposure = $('valFeedExposure');
  const sliderGain = $('sliderFeedGain');
  const valGain = $('valFeedGain');
  const sliderBrightness = $('sliderFeedBrightness');
  const valBrightness = $('valFeedBrightness');

  const expState = {
    auto: true,
    exposureMs: 30,
    gain: 128,
    brightness: 128,
    backlight: false,
    expanded: true,
  };

  function syncExposureUi() {
    if (!expSection) return;
    if (btnExpToggle) btnExpToggle.setAttribute('aria-expanded', String(expState.expanded));
    if (expBody) expBody.hidden = !expState.expanded;
    if (btnExpAuto) btnExpAuto.setAttribute('aria-pressed', String(expState.auto));
    if (btnExpManual) btnExpManual.setAttribute('aria-pressed', String(!expState.auto));
    if (btnBacklight) btnBacklight.setAttribute('aria-pressed', String(expState.backlight));
    if (sliderExposure) sliderExposure.value = String(expState.exposureMs);
    if (valExposure) valExposure.textContent = `${expState.exposureMs} ms`;
    if (sliderGain) sliderGain.value = String(expState.gain);
    if (valGain) valGain.textContent = String(expState.gain);
    if (sliderBrightness) sliderBrightness.value = String(expState.brightness);
    if (valBrightness) valBrightness.textContent = String(expState.brightness);
    if (expMetaEl) {
      expMetaEl.textContent = expState.auto
        ? (expState.backlight ? 'Auto · BL' : 'Auto')
        : `${expState.exposureMs} ms · G${expState.gain}`;
    }
  }

  function emitColorControls(payload, opts) {
    if (typeof onColorControlsChange === 'function') {
      onColorControlsChange(payload, opts);
    }
  }

  if (btnExpToggle) {
    btnExpToggle.addEventListener('click', () => {
      expState.expanded = !expState.expanded;
      syncExposureUi();
    });
  }
  if (btnExpAuto) {
    btnExpAuto.addEventListener('click', () => {
      expState.auto = true;
      syncExposureUi();
      emitColorControls(
        {
          auto_exposure: true,
          brightness: expState.brightness,
          backlight_compensation: expState.backlight,
        },
        { immediate: true }
      );
    });
  }
  if (btnExpManual) {
    btnExpManual.addEventListener('click', () => {
      expState.auto = false;
      syncExposureUi();
      emitColorControls(
        {
          auto_exposure: false,
          exposure_us: expState.exposureMs * 1000,
          gain: expState.gain,
          brightness: expState.brightness,
          backlight_compensation: expState.backlight,
        },
        { immediate: true }
      );
    });
  }
  if (btnBacklight) {
    btnBacklight.addEventListener('click', () => {
      expState.backlight = !expState.backlight;
      syncExposureUi();
      emitColorControls(
        { backlight_compensation: expState.backlight },
        { immediate: true }
      );
    });
  }
  if (sliderExposure) {
    sliderExposure.addEventListener('input', () => {
      expState.exposureMs = Math.max(5, Math.min(100, Math.round(Number(sliderExposure.value) || 30)));
      expState.auto = false;
      syncExposureUi();
      emitColorControls(
        {
          auto_exposure: false,
          exposure_us: expState.exposureMs * 1000,
          gain: expState.gain,
        },
        { immediate: false }
      );
    });
  }
  if (sliderGain) {
    sliderGain.addEventListener('input', () => {
      expState.gain = Math.max(0, Math.min(255, Math.round(Number(sliderGain.value) || 0)));
      expState.auto = false;
      syncExposureUi();
      emitColorControls(
        {
          auto_exposure: false,
          exposure_us: expState.exposureMs * 1000,
          gain: expState.gain,
        },
        { immediate: false }
      );
    });
  }
  if (sliderBrightness) {
    sliderBrightness.addEventListener('input', () => {
      expState.brightness = Math.max(0, Math.min(255, Math.round(Number(sliderBrightness.value) || 0)));
      syncExposureUi();
      emitColorControls(
        { brightness: expState.brightness },
        { immediate: false }
      );
    });
  }
  syncExposureUi();

  let liveControlsVisible = false;
  const pickState = {
    active: false,
    picks: new Map(),
  };

  function setExposureVisible(visible) {
    liveControlsVisible = Boolean(visible);
    if (expSection) expSection.hidden = !liveControlsVisible;
    for (const entry of tiles.values()) {
      entry.rotRow.hidden = !liveControlsVisible;
    }
  }

  function setColorControls(cc) {
    if (!cc || typeof cc !== 'object') return;
    if (typeof cc.auto_exposure === 'boolean') expState.auto = cc.auto_exposure;
    if (Number.isFinite(cc.exposure_us)) {
      expState.exposureMs = Math.max(5, Math.min(100, Math.round(cc.exposure_us / 1000)));
    }
    if (Number.isFinite(cc.gain)) {
      expState.gain = Math.max(0, Math.min(255, Math.round(cc.gain)));
    }
    if (Number.isFinite(cc.brightness)) {
      expState.brightness = Math.max(0, Math.min(255, Math.round(cc.brightness)));
    }
    if (typeof cc.backlight_compensation === 'boolean') {
      expState.backlight = cc.backlight_compensation;
    }
    syncExposureUi();
  }

  const tiles = new Map(); // sensorId -> { tile, labelEl, countEl, canvas, lastKey }
  let sensors = [];
  let channel = 'depth';
  let open = false;
  let lastLiveRenderMs = 0;
  let lastDemoKey = '';

  btnClose.addEventListener('click', () => {
    if (onClose) onClose();
  });

  if (btnPickApply) {
    btnPickApply.addEventListener('click', () => {
      if (typeof onPickFloorApply === 'function') onPickFloorApply();
    });
  }
  if (btnPickCancel) {
    btnPickCancel.addEventListener('click', () => {
      if (typeof onPickFloorCancel === 'function') onPickFloorCancel();
    });
  }

  function setPickFloorState({
    active = false,
    text = '',
    showApply = false,
    canApply = false,
    picks = null,
  } = {}) {
    pickState.active = Boolean(active);
    pickState.picks = new Map();
    if (pickState.active && picks instanceof Map) {
      for (const [sid, p] of picks.entries()) {
        if (p && Number.isFinite(p.nu) && Number.isFinite(p.nv)) {
          pickState.picks.set(Number(sid), { nu: p.nu, nv: p.nv });
        }
      }
    }
    tray.classList.toggle('is-picking-floor', pickState.active);
    if (pickBar) pickBar.hidden = !pickState.active;
    if (pickTextEl) {
      pickTextEl.textContent = text || 'Click the floor in a feed.';
    }
    if (btnPickApply) {
      btnPickApply.hidden = !showApply;
      btnPickApply.disabled = !canApply;
    }
    for (const [sid, entry] of tiles.entries()) {
      entry.tile.classList.toggle('is-picked', pickState.active && pickState.picks.has(sid));
    }
    invalidate();
  }

  for (const btn of channelButtons) {
    btn.addEventListener('click', () => {
      setChannel(btn.dataset.channel);
      if (onChannelChange) onChannelChange(channel);
    });
  }

  function setChannel(next) {
    const ch = String(next || '').toLowerCase();
    if (!FEED_CHANNELS.includes(ch) || ch === channel) return;
    channel = ch;
    for (const btn of channelButtons) {
      btn.setAttribute('aria-pressed', String(btn.dataset.channel === channel));
    }
    invalidate();
  }

  function getChannel() {
    return channel;
  }

  function isOpen() {
    return open;
  }

  function contains(node) {
    return Boolean(node && tray.contains(node));
  }

  function invalidate() {
    lastDemoKey = '';
    lastLiveRenderMs = 0;
    for (const entry of tiles.values()) {
      entry.lastKey = '';
    }
  }

  function setOpen(next) {
    open = Boolean(next);
    tray.hidden = !open;
    if (open) {
      invalidate();
    }
  }

  function setSensors(list = []) {
    sensors = Array.isArray(list) ? list.slice() : [];
    const seen = new Set();

    for (let i = 0; i < sensors.length; i++) {
      const s = sensors[i];
      if (!s || !Number.isFinite(Number(s.sensorId))) continue;
      const sid = Number(s.sensorId);
      seen.add(sid);

      const hex = s.hex || getSensorStyle(s.slotIndex ?? sid).hex;
      const label = s.label || `K${sid}`;
      let metaLabel = label;
      if (Number.isFinite(s.syncDelayUsec)) {
        metaLabel = `${label} \u00b7 ${formatSyncOffset(s.syncDelayUsec)}`;
      } else if (s.width > 0 && s.height > 0) {
        metaLabel = `${label} \u00b7 ${s.width}\u00d7${s.height}`;
      }

      let entry = tiles.get(sid);
      if (!entry) {
        const tile = document.createElement('div');
        tile.className = 'feed-tile';
        tile.dataset.sensorId = String(sid);

        const meta = document.createElement('div');
        meta.className = 'feed-tile__meta';

        const name = document.createElement('span');
        name.className = 'feed-tile__name';

        const dot = document.createElement('span');
        dot.className = 'sensor-dot';
        dot.setAttribute('aria-hidden', 'true');

        const labelEl = document.createElement('span');
        labelEl.className = 'feed-tile__label';
        name.append(dot, labelEl);

        const countEl = document.createElement('span');
        countEl.className = 'feed-tile__count';
        countEl.textContent = '--';

        meta.append(name, countEl);

        const rotRow = document.createElement('div');
        rotRow.className = 'feed-tile__rot';
        rotRow.setAttribute('role', 'group');
        rotRow.setAttribute('aria-label', `${label} rotation`);
        rotRow.hidden = !liveControlsVisible;

        const btnCcw = document.createElement('button');
        btnCcw.type = 'button';
        btnCcw.className = 'feed-rot-btn';
        btnCcw.title = 'Rotate 90\u00b0 counter-clockwise';
        btnCcw.setAttribute('aria-label', `Rotate ${label} 90 degrees counter-clockwise`);
        btnCcw.appendChild(makeRotateIcon(false));

        const rotValEl = document.createElement('span');
        rotValEl.className = 'feed-rot-val';
        rotValEl.textContent = '0\u00b0';

        const btnCw = document.createElement('button');
        btnCw.type = 'button';
        btnCw.className = 'feed-rot-btn';
        btnCw.title = 'Rotate 90\u00b0 clockwise';
        btnCw.setAttribute('aria-label', `Rotate ${label} 90 degrees clockwise`);
        btnCw.appendChild(makeRotateIcon(true));

        const btnAuto = document.createElement('button');
        btnAuto.type = 'button';
        btnAuto.className = 'feed-rot-auto';
        btnAuto.textContent = 'Auto';
        btnAuto.title = 'Follow camera IMU gravity automatically (click to refresh)';
        btnAuto.setAttribute('aria-pressed', 'true');

        rotRow.append(btnCcw, rotValEl, btnCw, btnAuto);

        const frameBox = document.createElement('div');
        frameBox.className = 'feed-tile__frame';

        const canvas = document.createElement('canvas');
        canvas.width = 320;
        canvas.height = 288;
        canvas.setAttribute('aria-label', `${label} 2D sensor feed`);
        frameBox.appendChild(canvas);

        tile.append(meta, rotRow, frameBox);
        entry = {
          tile,
          labelEl,
          countEl,
          rotRow,
          rotValEl,
          btnAuto,
          frameBox,
          canvas,
          rotation: 0,
          rotationMode: 'auto',
          lastViewport: null,
          lastKey: '',
        };
        const tileEntry = entry;
        btnCcw.addEventListener('click', () => {
          if (typeof onRotateSensor === 'function') {
            onRotateSensor(sid, (tileEntry.rotation + 270) % 360);
          }
        });
        btnCw.addEventListener('click', () => {
          if (typeof onRotateSensor === 'function') {
            onRotateSensor(sid, (tileEntry.rotation + 90) % 360);
          }
        });
        btnAuto.addEventListener('click', () => {
          if (typeof onRotateSensor === 'function') {
            onRotateSensor(sid, 'auto');
          }
        });
        canvas.addEventListener('click', (e) => {
          if (!pickState.active || typeof onPickFloorPoint !== 'function') return;
          if (!tileEntry.lastViewport) return;
          const rect = canvas.getBoundingClientRect();
          if (!(rect.width > 0 && rect.height > 0)) return;
          const cx = ((e.clientX - rect.left) / rect.width) * canvas.width;
          const cy = ((e.clientY - rect.top) / rect.height) * canvas.height;
          const pt = feedCanvasPointToGrid(cx, cy, tileEntry.lastViewport);
          if (pt) onPickFloorPoint(sid, pt);
        });
        tiles.set(sid, entry);
      }

      if (entry.tile.style.getPropertyValue('--sensor-color') !== hex) {
        entry.tile.style.setProperty('--sensor-color', hex);
      }
      if (entry.labelEl.textContent !== metaLabel) {
        entry.labelEl.textContent = metaLabel;
      }
      entry.tile.classList.toggle('is-disabled', s.visible === false);
      entry.tile.classList.toggle('is-picked', pickState.active && pickState.picks.has(sid));
      entry.rotRow.hidden = !liveControlsVisible;

      const rotCw = normalizeRotationCw(s.rotation);
      const rotMode = s.rotationMode === undefined || s.rotationMode === null ? 'auto' : s.rotationMode;
      entry.rotation = rotCw;
      entry.rotationMode = rotMode;
      const rotText = `${rotCw}\u00b0`;
      if (entry.rotValEl.textContent !== rotText) {
        entry.rotValEl.textContent = rotText;
      }
      const isAuto = rotMode === 'auto';
      if (entry.btnAuto.getAttribute('aria-pressed') !== String(isAuto)) {
        entry.btnAuto.setAttribute('aria-pressed', String(isAuto));
      }
      const isPortrait = rotCw === 90 || rotCw === 270;
      entry.frameBox.classList.toggle('is-portrait', isPortrait);
      const wantW = isPortrait ? 288 : 320;
      const wantH = isPortrait ? 320 : 288;
      if (entry.canvas.width !== wantW || entry.canvas.height !== wantH) {
        entry.canvas.width = wantW;
        entry.canvas.height = wantH;
        entry.lastKey = '';
        entry.lastViewport = null;
      }

      const curAtIdx = grid.children[i];
      if (curAtIdx !== entry.tile) {
        grid.insertBefore(entry.tile, curAtIdx || null);
      }
    }

    for (const [sid, entry] of Array.from(tiles.entries())) {
      if (!seen.has(sid)) {
        entry.tile.remove();
        tiles.delete(sid);
      }
    }

    const count = tiles.size;
    const cols = String(chooseDesktopCols(count));
    if (grid.dataset.cols !== cols) grid.dataset.cols = cols;
    if (tray.dataset.cols !== cols) tray.dataset.cols = cols;
    emptyEl.hidden = count > 0;
    grid.hidden = count === 0;
    if (count === 0) {
      setNote('');
    }
  }

  function setNote(text) {
    if (!text) {
      noteEl.hidden = true;
      noteEl.textContent = '';
      return;
    }
    if (noteEl.textContent !== text) {
      noteEl.textContent = text;
    }
    noteEl.hidden = false;
  }

  function renderIfNeeded({
    source = 'demo',
    getFrame,
    getCalib = null,
    dataset = null,
    mode = 'NFOV_UNBINNED',
    frameIndex = 0,
    noiseScale = 1.0,
    flyingPixels = true,
    irMode = false,
    depthMinM = undefined,
    depthMaxM = undefined,
    nowMs = performance.now(),
    force = false,
  } = {}) {
    if (!open || tray.hidden || typeof getFrame !== 'function') return;
    if (sensors.length === 0) {
      setNote('');
      return;
    }

    const isLive = source === 'live';
    if (isLive) {
      if (!force && nowMs - lastLiveRenderMs < LIVE_MIN_INTERVAL_MS) return;
      lastLiveRenderMs = nowMs;
    } else {
      const demoKey = [
        mode,
        frameIndex,
        channel,
        Number(noiseScale).toFixed(4),
        flyingPixels ? 1 : 0,
        sensors.length,
      ].join('|');
      if (!force && demoKey === lastDemoKey) return;
      lastDemoKey = demoKey;
    }

    let sawNonNativeIr = false;
    let sawNoGrid = false;
    let sawNoRgb = false;
    let anyRendered = false;

    for (let i = 0; i < sensors.length; i++) {
      const s = sensors[i];
      const sid = Number(s.sensorId);
      const entry = tiles.get(sid);
      if (!entry) continue;

      const frame = getFrame(sid);
      const fKey = frame ? String(frame.frameKey ?? `${frame.frameId}:${frame.count}`) : 'none';
      const depthTag =
        isLive && channel === 'depth' && Number.isFinite(depthMinM) && Number.isFinite(depthMaxM)
          ? `${depthMinM.toFixed(2)}-${depthMaxM.toFixed(2)}`
          : '';
      const rotCw = isLive ? (entry.rotation || 0) : 0;
      const pick = isLive && pickState.active ? pickState.picks.get(sid) : null;
      const pickTag = pick ? `${pick.nu.toFixed(4)},${pick.nv.toFixed(4)}` : '';
      const tileKey = `${source}|${channel}|${mode}|${fKey}|${irMode ? 1 : 0}|${Number(noiseScale).toFixed(3)}|${flyingPixels ? 1 : 0}|${depthTag}|r${rotCw}|p${pickTag}`;

      if (!force && isLive && tileKey === entry.lastKey) {
        if (entry.lastRes) {
          if (entry.lastRes.rendered) anyRendered = true;
          if (channel === 'ir' && !entry.lastRes.hasNativeIr && entry.lastRes.rendered) {
            sawNonNativeIr = true;
          }
          if (entry.lastRes.note === 'no-grid') sawNoGrid = true;
          if (entry.lastRes.note === 'no-rgb') sawNoRgb = true;
        }
        continue;
      }

      const calib = typeof getCalib === 'function' ? getCalib(sid) : null;
      const opts = {
        dataset: isLive ? null : dataset,
        mode,
        noiseScale,
        flyingPixels,
        irMode,
        calib,
        rotation: rotCw,
      };
      if (isLive && Number.isFinite(depthMinM) && Number.isFinite(depthMaxM)) {
        opts.depthMinM = depthMinM;
        opts.depthMaxM = depthMaxM;
      }

      const res = renderNormalizedFrameFeed(entry.canvas, frame, channel, opts);
      entry.lastKey = tileKey;
      entry.lastRes = res;
      entry.lastViewport = res && res.viewport ? res.viewport : null;
      if (pick && entry.lastViewport) {
        drawPickMarker(entry.canvas, feedGridToCanvasPoint(pick.nu, pick.nv, entry.lastViewport));
      }

      if (res && res.rendered) {
        anyRendered = true;
        if (isLive && channel === 'ir' && !res.hasNativeIr) {
          sawNonNativeIr = true;
        }
      }
      if (res && res.note === 'no-grid') sawNoGrid = true;
      if (res && res.note === 'no-rgb') sawNoRgb = true;

      let countVal = frame && Number.isFinite(frame.count) ? frame.count : NaN;
      if (!isLive && dataset && !flyingPixels && frame && typeof dataset.getFrame === 'function') {
        try {
          const raw = dataset.getFrame(mode, frame.frameId, sid);
          if (raw) countVal = Math.max(0, raw.count - (raw.flyingCount || 0));
        } catch {
          // Keep frame.count fallback.
        }
      }
      const countText = formatPointsShort(countVal);
      if (entry.countEl.textContent !== countText) {
        entry.countEl.textContent = countText;
        entry.countEl.title = Number.isFinite(countVal)
          ? `${Math.round(countVal).toLocaleString('en-US')} valid points`
          : '';
      }
    }

    if (isLive && channel === 'ir' && sawNonNativeIr) {
      setNote(irMode ? 'Active IR via RGB' : 'RGB luminance');
    } else if (isLive && sawNoGrid && !anyRendered) {
      setNote('No grid data in stream for 2D preview');
    } else if (isLive && channel === 'rgb' && sawNoRgb) {
      setNote('No RGB channel in stream');
    } else {
      setNote('');
    }
  }

  return {
    setOpen,
    isOpen,
    contains,
    setChannel,
    getChannel,
    setSensors,
    setExposureVisible,
    setColorControls,
    setPickFloorState,
    invalidate,
    renderIfNeeded,
  };
}
