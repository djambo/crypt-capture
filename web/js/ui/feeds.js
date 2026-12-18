// Dynamic 1..N 2D sensor feeds tray (Depth / IR / RGB).
// Completely skipped while hidden; throttled to ~15 Hz in live mode and
// rendered only on frame/state changes in demo mode.

import { getSensorStyle } from '../engine/palette.js';
import { renderNormalizedFrameFeed } from '../protocol/k4a_data.js';
import { formatPointsShort, formatSyncOffset } from './hud.js';

const FEED_CHANNELS = ['depth', 'ir', 'rgb'];
const LIVE_MIN_INTERVAL_MS = 66; // ~15 Hz

function chooseDesktopCols(count) {
  if (count <= 1) return 1;
  if (count === 2 || count === 4) return 2;
  return 3;
}

export function createFeedsTray({ onClose, onChannelChange, onColorControlsChange } = {}) {
  const $ = (id) => document.getElementById(id);

  const tray = $('feedsTray');
  const grid = $('feedsGrid');
  const noteEl = $('feedsNote');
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

  function setExposureVisible(visible) {
    if (!expSection) return;
    expSection.hidden = !visible;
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

        const frameBox = document.createElement('div');
        frameBox.className = 'feed-tile__frame';

        const canvas = document.createElement('canvas');
        canvas.width = 320;
        canvas.height = 288;
        canvas.setAttribute('aria-label', `${label} 2D sensor feed`);
        frameBox.appendChild(canvas);

        tile.append(meta, frameBox);
        entry = { tile, labelEl, countEl, canvas, lastKey: '' };
        tiles.set(sid, entry);
      }

      if (entry.tile.style.getPropertyValue('--sensor-color') !== hex) {
        entry.tile.style.setProperty('--sensor-color', hex);
      }
      if (entry.labelEl.textContent !== metaLabel) {
        entry.labelEl.textContent = metaLabel;
      }
      entry.tile.classList.toggle('is-disabled', s.visible === false);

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
      const tileKey = `${source}|${channel}|${mode}|${fKey}|${irMode ? 1 : 0}|${Number(noiseScale).toFixed(3)}|${flyingPixels ? 1 : 0}|${depthTag}`;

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
      };
      if (isLive && Number.isFinite(depthMinM) && Number.isFinite(depthMaxM)) {
        opts.depthMinM = depthMinM;
        opts.depthMaxM = depthMaxM;
      }

      const res = renderNormalizedFrameFeed(entry.canvas, frame, channel, opts);
      entry.lastKey = tileKey;
      entry.lastRes = res;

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
    invalidate,
    renderIfNeeded,
  };
}
