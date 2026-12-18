// Pinned bottom playback / recording transport bar.
// Supports three layouts without vertical drift:
//   1. Demo mode: Play/Pause, Prev, frame scrubber, 01 / 32, Next, speed, Re-beam.
//   2. Live (no take loaded): Live + wire status, Record/Stop Rec, REC readout, Re-beam.
//   3. Live (CPR1 take loaded): Record/Stop Rec + take Play/Pause, Stop, Prev,
//      time scrubber, 00:04 / 00:12, Next, Loop, speed, Re-beam.

export const PLAYBACK_SPEEDS = [0.25, 0.5, 1, 1.5, 2];

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

export function updateRangeFill(input) {
  if (!input) return;
  const min = parseFloat(input.min);
  const max = parseFloat(input.max);
  const val = parseFloat(input.value);
  const pct =
    max > min && Number.isFinite(val) ? clamp(((val - min) / (max - min)) * 100, 0, 100) : 0;
  input.style.setProperty('--pct', `${pct.toFixed(2)}%`);
}

export function formatDurationMmSs(seconds) {
  if (!Number.isFinite(seconds) || seconds < 0) return '00:00';
  const total = Math.floor(seconds);
  const hrs = Math.floor(total / 3600);
  const mins = Math.floor((total % 3600) / 60);
  const secs = total % 60;
  const mm = String(mins).padStart(2, '0');
  const ss = String(secs).padStart(2, '0');
  return hrs > 0 ? `${hrs}:${mm}:${ss}` : `${mm}:${ss}`;
}

export function formatBytesMb(bytes) {
  if (!Number.isFinite(bytes) || bytes < 0) return '0.0 MB';
  return `${(bytes / 1e6).toFixed(1)} MB`;
}

export function formatSpeed(speed) {
  const s = Number.isFinite(speed) ? speed : 1;
  return `${Number(s.toFixed(2))}\u00d7`;
}

export function formatFrameReadout(frameIdx, nFrames) {
  const total = Math.max(1, nFrames || 32);
  const digits = Math.max(2, String(total).length);
  const cur = String(clamp(Math.round(frameIdx || 0), 0, total - 1) + 1).padStart(digits, '0');
  const tot = String(total).padStart(digits, '0');
  return `${cur} / ${tot}`;
}

export function formatRecordReadout(rec) {
  if (!rec || rec.state !== 'recording') return '';
  const time = formatDurationMmSs(rec.seconds ?? 0);
  const frames = Number.isFinite(rec.frames) ? `${rec.frames}f` : '0f';
  const size = formatBytesMb(rec.bytes ?? 0);
  const dropped = rec.dropped > 0 ? ` \u00b7 ${rec.dropped} dropped` : '';
  return `REC ${time} \u00b7 ${frames} \u00b7 ${size}${dropped}`;
}

export function createTransport({
  onPlayPause,
  onStopTake,
  onStep,
  onScrubDemo,
  onScrubTake,
  onToggleLoop,
  onCycleSpeed,
  onToggleRecord,
  onRebeam,
} = {}) {
  const $ = (id) => document.getElementById(id);

  const bar = $('playbackBar');
  const liveGroup = $('transportLiveGroup');
  const connDot = $('transportConnDot');
  const liveLabel = $('transportLiveLabel');
  const btnRecord = $('btnTransportRecord');
  const btnRecordLabel = $('btnTransportRecordLabel');
  const recReadout = $('transportRecReadout');
  const liveDivider = $('transportLiveDivider');
  const playGroup = $('transportPlayGroup');
  const btnPlayPause = $('btnPlayPause');
  const btnStopTake = $('btnStopTake');
  const btnPrev = $('btnPrevFrame');
  const scrubber = $('frameScrubber');
  const readout = $('frameReadout');
  const btnNext = $('btnNextFrame');
  const btnLoop = $('btnTransportLoop');
  const speedDivider = $('transportSpeedDivider');
  const btnSpeed = $('btnSpeed');
  const endDivider = $('transportEndDivider');
  const btnRebeam = $('btnRebeam');

  let currentMode = 'demo'; // 'demo' | 'live' | 'live-take'
  let scrubbing = false;
  let lastTakeDuration = 0;

  btnPlayPause.addEventListener('click', () => {
    if (onPlayPause) onPlayPause();
  });
  btnStopTake.addEventListener('click', () => {
    if (onStopTake) onStopTake();
  });
  btnPrev.addEventListener('click', () => {
    if (onStep) onStep(-1);
  });
  btnNext.addEventListener('click', () => {
    if (onStep) onStep(1);
  });
  btnLoop.addEventListener('click', () => {
    if (onToggleLoop) onToggleLoop();
  });
  btnSpeed.addEventListener('click', () => {
    if (onCycleSpeed) onCycleSpeed();
  });
  btnRecord.addEventListener('click', () => {
    if (!btnRecord.disabled && onToggleRecord) onToggleRecord();
  });
  btnRebeam.addEventListener('click', () => {
    if (onRebeam) onRebeam();
  });

  scrubber.addEventListener('pointerdown', () => {
    scrubbing = true;
  });
  const endScrub = () => {
    scrubbing = false;
  };
  scrubber.addEventListener('pointerup', endScrub);
  scrubber.addEventListener('pointercancel', endScrub);
  scrubber.addEventListener('change', endScrub);
  window.addEventListener('pointerup', endScrub);
  window.addEventListener('pointercancel', endScrub);

  scrubber.addEventListener('input', () => {
    updateRangeFill(scrubber);
    if (currentMode === 'demo') {
      const fi = Number.parseInt(scrubber.value, 10);
      if (Number.isFinite(fi) && onScrubDemo) onScrubDemo(fi);
    } else if (currentMode === 'live-take') {
      const t = Number.parseFloat(scrubber.value);
      if (Number.isFinite(t)) {
        readout.textContent = `${formatDurationMmSs(t)} / ${formatDurationMmSs(lastTakeDuration)}`;
        if (onScrubTake) onScrubTake(t);
      }
    }
  });

  function sync({
    source = 'demo',
    connState = 'disconnected',
    wireFormat = '',
    recordStatus = null,
    demoPlaying = true,
    demoFrameIndex = 0,
    demoFrameCount = 32,
    demoSpeed = 1,
    takeState = null,
  } = {}) {
    const isLive = source === 'live';
    const hasTake = Boolean(isLive && takeState && takeState.loaded);
    const isRecording = Boolean(recordStatus && recordStatus.state === 'recording');
    currentMode = !isLive ? 'demo' : hasTake ? 'live-take' : 'live';

    bar.classList.toggle('is-demo', !isLive);
    bar.classList.toggle('is-live-take', hasTake);
    bar.classList.toggle('is-recording', isLive && isRecording);

    liveGroup.hidden = !isLive;
    playGroup.hidden = isLive && !hasTake;
    liveDivider.hidden = !hasTake;
    endDivider.hidden = !isLive || hasTake;
    btnStopTake.hidden = !hasTake;
    btnLoop.hidden = !hasTake;
    speedDivider.hidden = false;

    if (isLive) {
      if (connDot.dataset.state !== connState) {
        connDot.dataset.state = connState;
      }
      const wire = wireFormat ? ` \u00b7 ${String(wireFormat).toUpperCase()}` : '';
      const statusText =
        connState === 'connected'
          ? `Live${wire}`
          : connState === 'connecting'
            ? 'Connecting'
            : connState === 'reconnecting'
              ? 'Reconnecting'
              : 'Offline';
      if (liveLabel.textContent !== statusText) {
        liveLabel.textContent = statusText;
      }

      btnRecord.disabled = connState !== 'connected';
      btnRecord.dataset.recording = String(isRecording);
      const recBtnText = isRecording ? 'Stop Rec' : 'Record';
      if (btnRecordLabel.textContent !== recBtnText) {
        btnRecordLabel.textContent = recBtnText;
      }
      btnRecord.title =
        connState !== 'connected'
          ? 'Connect to a relay to record'
          : isRecording
            ? 'Stop recording at the relay'
            : 'Start recording at the relay';

      const recText = isRecording ? formatRecordReadout(recordStatus) : '';
      recReadout.hidden = !recText;
      if (recText && recReadout.textContent !== recText) {
        recReadout.textContent = recText;
      }
    }

    if (!isLive) {
      readout.classList.remove('is-time');
      const nFrames = Math.max(1, demoFrameCount || 32);
      const fi = clamp(Math.round(demoFrameIndex || 0), 0, nFrames - 1);
      btnPlayPause.dataset.playing = String(Boolean(demoPlaying));
      const playLabel = demoPlaying ? 'Pause' : 'Play';
      btnPlayPause.setAttribute('aria-label', playLabel);
      btnPlayPause.title = `${playLabel} (Space)`;

      const maxStr = String(nFrames - 1);
      if (scrubber.min !== '0') scrubber.min = '0';
      if (scrubber.max !== maxStr) scrubber.max = maxStr;
      if (scrubber.step !== '1') scrubber.step = '1';
      if (!scrubbing && scrubber.value !== String(fi)) {
        scrubber.value = String(fi);
      }
      updateRangeFill(scrubber);

      const text = formatFrameReadout(fi, nFrames);
      if (readout.textContent !== text) readout.textContent = text;

      const speedText = formatSpeed(demoSpeed);
      if (btnSpeed.textContent !== speedText) {
        btnSpeed.textContent = speedText;
        btnSpeed.setAttribute('aria-label', `Playback speed ${speedText}`);
      }
    } else if (hasTake) {
      readout.classList.add('is-time');
      const isPlaying = Boolean(takeState.playing && !takeState.paused);
      btnPlayPause.dataset.playing = String(isPlaying);
      const playLabel = isPlaying ? 'Pause take' : 'Play take';
      btnPlayPause.setAttribute('aria-label', playLabel);
      btnPlayPause.title = `${playLabel} (Space)`;

      const dur = Math.max(0, Number(takeState.duration) || 0);
      const t = clamp(Number(takeState.time) || 0, 0, dur);
      lastTakeDuration = dur;

      const maxStr = dur > 0 ? dur.toFixed(3) : '1';
      if (scrubber.min !== '0') scrubber.min = '0';
      if (scrubber.max !== maxStr) scrubber.max = maxStr;
      if (scrubber.step !== '0.01') scrubber.step = '0.01';
      scrubber.disabled = !(dur > 0);
      if (!scrubbing) {
        scrubber.value = t.toFixed(3);
        const text = `${formatDurationMmSs(t)} / ${formatDurationMmSs(dur)}`;
        if (readout.textContent !== text) readout.textContent = text;
      }
      updateRangeFill(scrubber);

      btnLoop.setAttribute('aria-pressed', String(Boolean(takeState.loop)));

      const speedText = formatSpeed(takeState.speed);
      if (btnSpeed.textContent !== speedText) {
        btnSpeed.textContent = speedText;
        btnSpeed.setAttribute('aria-label', `Playback speed ${speedText}`);
      }
    }

    if (!hasTake && scrubber.disabled) {
      scrubber.disabled = false;
    }
  }

  return {
    sync,
    isScrubbing: () => scrubbing,
  };
}
