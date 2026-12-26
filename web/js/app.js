// Crypt Studio application controller.
// Wires CryptEngine (WebGL2 + WebXR), RelayClient (CPV1/2/3 WS + HTTP),
// CprPlayer (simultaneous CPR1 overlay replay), K4aDataset (offline demo),
// and the modular UI shell (hud, drawer, feeds, transport).

import { CryptEngine, DEFAULT_STATE, resolveAvatarTier } from './engine/engine.js';
import { AvatarCaptureGuide } from './engine/avatar_capture_guide.js';
import { parseRotationMode } from './engine/math3d.js';
import { getSensorStyle } from './engine/palette.js';
import { SUBJECT_PARTICLE_DEFAULTS, ENV_PARTICLE_DEFAULTS } from './engine/particles.js';
import {
  loadK4aDataset,
  normalizeSensorCalib,
  ensureCalibXyTable,
  sampleFrameRawViewPoint,
  exportPointsToPly,
  MODE_UNBINNED,
  MODE_BINNED,
} from './protocol/k4a_data.js';
import { parseFrame } from './protocol/cpv.js';
import { parseCpg1 } from './protocol/cpg.js';
import { CprPlayer } from './protocol/cpr.js';
import { getDecodeWorker } from './protocol/decode_worker.js';
import { RelayClient, defaultWsUrl, wsUrlToHttpBase } from './protocol/relay_client.js';
import { createHud, formatPointsShort } from './ui/hud.js';
import { createFeedsTray } from './ui/feeds.js';
import {
  createTransport,
  PLAYBACK_SPEEDS,
  formatBytesMb,
  formatRecordReadout,
} from './ui/transport.js';
import {
  createDrawer,
  ROUGH_ALIGN_SECONDS,
  FINE_ALIGN_SECONDS,
  formatReprojErr,
} from './ui/drawer.js';

const RENDER_MODES = ['points', 'mesh', 'splats', 'voxels', 'persist'];
const COLOR_MODES = ['sensor', 'hologram', 'rgb', 'depth', 'ir'];
const BEAM_STYLES = ['both', 'points', 'rays', 'off'];

const STORAGE_MESH_TEXTURE = 'crypt_mesh_texture';
const STORAGE_IR_GAMMA = 'crypt_ir_gamma';
const STORAGE_XR_USE_SKELETON = 'crypt_xr_use_skeleton';
const STORAGE_XR_USE_SKELETON_LEGACY = 'crypt_xr_skeleton';

const HEALTH_TIMEOUT_MS = 3500;
const BG_GRACE_SECONDS = 3;
const BG_CAPTURE_FRAMES = 60;
const BG_ACK_HINT_MS = 3500;
const ENV_CAPTURE_MIN_MS = 1000;
const ENV_CAPTURE_TIMEOUT_MS = 45000;
const FLOOR_SNAP_MIN_MS = 150;
const FLOOR_SNAP_MAX_MS = 1200;
const ADMIN_RECOVERED_CLEAR_MS = 10000;
const TRANSPORT_TICK_MS = 66;
const IR_SYNC_FALLBACK_MS = 300;
const MOBILE_QUERY = '(max-width: 760px)';
const REDUCED_MOTION_QUERY = '(prefers-reduced-motion: reduce)';

const DEMO_DEPTH_MIN_M = 1.55;
const DEMO_DEPTH_MAX_M = 2.75;
const LIVE_DEPTH_MIN_M = 0.6;
const LIVE_DEPTH_MAX_M = 4.0;

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function isMobileViewport() {
  return window.matchMedia(MOBILE_QUERY).matches;
}

function prefersReducedMotion() {
  return window.matchMedia(REDUCED_MOTION_QUERY).matches;
}

function storageGet(key) {
  try {
    return window.localStorage.getItem(key);
  } catch {
    return null;
  }
}

function storageSet(key, value) {
  try {
    window.localStorage.setItem(key, value);
  } catch {
    // Ignore storage errors in restricted or private browsing contexts.
  }
}

function extractHostKey(wsUrl) {
  try {
    return new URL(wsUrl).host || '';
  } catch {
    return window.location.host || '';
  }
}

function parseUrlParams(search = window.location.search) {
  const p = new URLSearchParams(search);
  const ws = (p.get('ws') || '').trim();
  const rawSource = (p.get('source') || '').trim().toLowerCase();
  const source = rawSource === 'demo' || rawSource === 'live' ? rawSource : null;

  const rawRender = (p.get('render') || '').trim().toLowerCase();
  const renderMode = RENDER_MODES.includes(rawRender) ? rawRender : null;

  const rawColor = (p.get('color') || '').trim().toLowerCase();
  const colorMode = COLOR_MODES.includes(rawColor) ? rawColor : null;

  const rawBeams = (p.get('beams') || '').trim().toLowerCase();
  const beamStyle = BEAM_STYLES.includes(rawBeams) ? rawBeams : null;

  const texRaw = p.get('tex');
  const meshTexture = texRaw === null ? null : texRaw !== '0';

  const preset = (p.get('preset') || '').trim() || null;

  return {
    ws,
    source,
    renderMode,
    colorMode,
    beamStyle,
    fusion: p.get('fusion') === '1',
    ir: p.get('ir') === '1',
    meshTexture,
    cloudParticles: p.get('cloudparticles') === '1',
    skeleton: p.get('skeleton') === '1',
    preset,
  };
}

function triggerBlobDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 10000);
}

// --- Initial config --------------------------------------------------------
const urlParams = parseUrlParams();
const initialWsUrl = defaultWsUrl(window.location);

const storedGamma = Number.parseFloat(storageGet(STORAGE_IR_GAMMA));
let irGamma = Number.isFinite(storedGamma) ? clamp(storedGamma, 0.2, 2.0) : 0.7;

const storedTex = storageGet(STORAGE_MESH_TEXTURE);
const initialMeshTexture =
  urlParams.meshTexture !== null ? urlParams.meshTexture : storedTex !== '0';

const storedXrSkel =
  storageGet(STORAGE_XR_USE_SKELETON) ?? storageGet(STORAGE_XR_USE_SKELETON_LEGACY);
const initialXrUseSkeleton = storedXrSkel === '1';

let userPickedColorMode = urlParams.colorMode !== null;
let userPickedDepthRamp = false;
let userEnabledIr = urlParams.ir;

let state = {
  ...DEFAULT_STATE,
  ...(urlParams.renderMode ? { renderMode: urlParams.renderMode } : {}),
  ...(urlParams.colorMode ? { colorMode: urlParams.colorMode } : {}),
  ...(urlParams.beamStyle ? { beamStyle: urlParams.beamStyle } : {}),
  ...(urlParams.fusion ? { fusionEnabled: true } : {}),
  ...(urlParams.ir ? { irMode: true } : {}),
  ...(urlParams.cloudParticles ? { cloudAsParticles: true } : {}),
  ...(urlParams.skeleton ? { showSkeleton: true } : {}),
  meshTextureEnabled: initialMeshTexture,
  xrUseSkeleton: initialXrUseSkeleton,
};

// --- DOM refs for root elements -------------------------------------------
const viewport = document.getElementById('viewport');
const loadingOverlay = document.getElementById('loadingOverlay');
const loadingBarFill = document.getElementById('loadingBarFill');
const loadingText = document.getElementById('loadingText');
let loadingHideTimer = null;

// --- Runtime state ---------------------------------------------------------
let engine = null;
let dataset = null;
let demoLoadPromise = null;
let hasDemo = true;
let sourceSwitchSeq = 0;

let activeSensors = []; // from engine.onSensorsChange / engine.getSensors()
let activePreset = 'hero';
let lastEngineStats = null;
let lastDemoErrorKey = '';
let lastDemoError = null;
let lastDemoErrorMs = 0;

let subjectParticleOpts = { ...SUBJECT_PARTICLE_DEFAULTS };
let envParticleOpts = { ...ENV_PARTICLE_DEFAULTS };
let floatFboSupported = true;

let xrSupported = false;
let xrPresenting = false;
let xrAlignStatusText = '';

// Live relay & node state
let wsUrl = initialWsUrl;
let connState = 'disconnected';
let reconnectAttempt = 0;
let relayWire = '';
let lastWireMagic = '';
let relayStats = null;
let receivedInitialRelayState = false;
let irSyncTimer = null;
let lastRelayTextureEnabled = null;
let activeHealthSignal = null;

const sensorCalibs = new Map(); // sid -> normalized SensorCalib (with xyTable)
const rawSensorCalibs = new Map(); // sid -> raw sensor_calib JSON
const relayConnectedSensors = new Set(); // sids from relay_state / node_status
const seenLiveSensors = new Set(); // sids that delivered live frames
const bgAcked = new Set(); // sids that acked node_status bg_captured
const adminState = new Map(); // sid -> { phase, label, detail, tone, expand, timer }
const sensorSyncRoles = new Map(); // sid -> 'master' | 'sub' | 'standalone'
const sensorTransports = new Map(); // sid -> 'usb' | 'lan'
let syncRestartBusy = false;
let syncRestartText = '';
let syncRestartTone = '';

let liveSettings = {
  bgMargin: 60,
  denoise: 2,
  erode: 1,
  camera: {
    depth_mode: MODE_UNBINNED,
    align: 'color_to_depth',
    color_resolution: '',
    fps: null,
  },
};

let bgRequested = false;
let bgCapturing = false;
let bgCountdownSec = 0;
let bgCountdownTimer = null;
let bgAckHintTimer = null;
let bgAckTimedOut = false;
let bgOverrideText = '';
let envStatusOverride = '';
let envStatusTone = '';
let envCapture = null; // Map<sid, ArrayBuffer>
let envExpected = null; // Set<sid>
let envCaptureStartMs = 0;
let envMinTimer = null;
let envTimeoutTimer = null;

// Calibration & floor state
let lastRigPoses = null;
let rigCalibrated = false;
let rigTier = null;
let calibCollecting = false;
const lockedCalibSensors = new Set();
let awaitingFloorSnapFrame = false;
let floorSnapMinMs = 0;
let floorSnapMaxMs = 0;
let floorSnapSeenSensors = new Set();
let hasFloorSnap = false;
const manualRotations = new Map(); // sid -> 0|90|180|270 (absent = 'auto')
let pickFloorActive = false;
const floorPicks = new Map(); // sid -> { nu, nv, rawPt }

// Recording & CPR1 playback state
let recordStatus = { state: 'idle' };
let recordNote = '';
let recordNoteTone = '';
let recordings = [];
let takesEmptyText = 'No recordings yet.';
let takesFetchedInDemo = false;
let playbackLoop = true;
let overlayLiveDuringPlayback = false;
let savedShowSubjectBeforeSolo = null;
let playbackSpeed = 1;
let activeTakeId = null;
let loadingTakeId = null;
let playbackLoadSeq = 0;
let pendingScrubTime = null;
let scrubRafId = 0;
const calibBuildGen = new Map();
let liveCpv4BundleSeq = 0;
let liveCpv4CommittedSeq = 0;
let playbackBundleSeq = 0;
let playbackCommittedSeq = 0;
let playbackSkeletonFrames = null;
let pendingPlaybackBatch = [];
let playbackBatchScheduled = false;
let lastPlaybackTimeSec = -1;

function cancelPendingScrub() {
  pendingScrubTime = null;
  if (scrubRafId && typeof cancelAnimationFrame === 'function') {
    cancelAnimationFrame(scrubRafId);
  }
  scrubRafId = 0;
}

function scheduleTakeScrub(tSec) {
  pendingScrubTime = tSec;
  if (scrubRafId) return;
  const flush = () => {
    scrubRafId = 0;
    if (pendingScrubTime === null) return;
    const targetT = pendingScrubTime;
    pendingScrubTime = null;
    if (engine && typeof engine.resetPlaybackVolumeMemory === 'function') {
      engine.resetPlaybackVolumeMemory();
    }
    player.seek(targetT, handlePlaybackFrame);
    syncTransport();
  };
  if (typeof requestAnimationFrame === 'function') {
    scrubRafId = requestAnimationFrame(flush);
  } else {
    flush();
  }
}
let lastTransportTickMs = 0;
const recordingParticleIds = new Set();

// 3DGS rigged avatar state (Demo lazy-load + Live relay APIs + frame-locked pose ring)
const DEMO_AVATAR_ID = 'demo-mannequin';
const LIVE_SKEL_RING_MAX = 128;
const LIVE_SKEL_DIRECT_SILENCE_MS = 1500;
let liveAvatars = [];
let latchedLiveAvatarId = '';
let selectedLiveAvatarId = '';
let avatarLoadSeq = 0;
let avatarAbortCtrl = null;
let avatarLoadedKey = '';
let avatarLoadingKey = '';
let avatarLoading = false;
let avatarErrorText = '';
let avatarFitState = { fitting: false, note: '', tone: '' };
let lastSentClientTier = '';
let demoWalkSkelLoaded = false;
let demoWalkSkelPromise = null;
let demoAvatarUnavailable = false;
const liveFusedSkelRing = [];
let lastLiveRawFrameMs = 0;
let hasAppliedLiveAvatarPose = false;

// --- Loading overlay -------------------------------------------------------
function setLoadingProgress(label, frac) {
  if (label) loadingText.textContent = label;
  if (Number.isFinite(frac)) {
    const p = clamp(frac, 0.02, 1);
    loadingBarFill.style.transform = `scaleX(${p.toFixed(4)})`;
  }
}

function showLoadingOverlay(label, frac = 0.05) {
  if (loadingHideTimer !== null) {
    window.clearTimeout(loadingHideTimer);
    loadingHideTimer = null;
  }
  loadingOverlay.classList.remove('is-fading');
  loadingOverlay.hidden = false;
  setLoadingProgress(label, frac);
}

function hideLoadingOverlay() {
  if (loadingHideTimer !== null) {
    window.clearTimeout(loadingHideTimer);
    loadingHideTimer = null;
  }
  if (loadingOverlay.hidden) return;
  if (prefersReducedMotion()) {
    loadingOverlay.hidden = true;
    return;
  }
  loadingOverlay.classList.add('is-fading');
  loadingHideTimer = window.setTimeout(() => {
    loadingOverlay.hidden = true;
    loadingOverlay.classList.remove('is-fading');
    loadingHideTimer = null;
  }, 240);
}

// --- Helpers ---------------------------------------------------------------
function getActiveWireFormat() {
  return (lastWireMagic || relayWire || '').toUpperCase();
}

function isBgSubtracted() {
  return bgAcked.size > 0 || bgRequested;
}

function getKnownLiveSensorIds() {
  const ids = new Set();
  for (const sid of relayConnectedSensors) ids.add(sid);
  for (const sid of seenLiveSensors) ids.add(sid);
  if (state.source === 'live') {
    for (const s of activeSensors) ids.add(Number(s.sensorId));
  }
  return Array.from(ids).sort((a, b) => a - b);
}

function getLiveResolutionText() {
  if (state.source !== 'live' || activeSensors.length === 0) return '';
  const first = activeSensors.find((s) => s.width > 0 && s.height > 0);
  if (!first) return '';
  return `${first.width}\u00d7${first.height}`;
}

function getSensorHex(sid) {
  const found = activeSensors.find((s) => Number(s.sensorId) === sid);
  if (found && found.hex) return found.hex;
  return getSensorStyle(sid).hex;
}

function getSensorLabel(sid) {
  const found = activeSensors.find((s) => Number(s.sensorId) === sid);
  return (found && found.label) || `K${sid}`;
}

function getDemoActiveCams() {
  const n = dataset ? dataset.nCams : 3;
  const out = new Array(n).fill(true);
  for (const s of activeSensors) {
    const idx = Number(s.sensorId);
    if (idx >= 0 && idx < n) out[idx] = s.visible !== false;
  }
  return out;
}

// --- UI instances ----------------------------------------------------------
const hud = createHud({
  onSelectSource: (src) => {
    void setSource(src);
  },
  onToggleSensor: (sid) => toggleSensor(sid),
  onSelectPreset: (presetId) => setCameraPreset(presetId),
  onToggleFeeds: () => setFeedsOpen(!feeds.isOpen()),
  onToggleControls: () => setDrawerOpen(!drawer.isOpen()),
  onToggleVr: () => {
    void toggleVr();
  },
});

const feeds = createFeedsTray({
  onClose: () => setFeedsOpen(false, { restoreFocus: true }),
  onChannelChange: () => renderFeeds(true),
  onColorControlsChange: (payload, opts) => handleColorControlsChange(payload, opts),
  onRotateSensor: (sid, mode) => handleRotateSensor(sid, mode),
  onPickFloorPoint: (sid, pt) => handlePickFloorPoint(sid, pt),
  onPickFloorApply: () => applyPickFloor(),
  onPickFloorCancel: () => cancelPickFloor(),
});

const transport = createTransport({
  onPlayPause: () => handlePlayPause(),
  onStopTake: () => stopPlayback(),
  onStep: (delta) => handleStep(delta),
  onScrubDemo: (fi) => setState({ playing: false, frameIndex: fi }),
  onScrubTake: (tSec) => {
    scheduleTakeScrub(tSec);
  },
  onToggleLoop: () => togglePlaybackLoop(),
  onCycleSpeed: () => cycleSpeed(),
  onToggleRecord: () => toggleRecord(drawer.getTakeName()),
  onRebeam: () => {
    if (engine) engine.triggerRebeam();
  },
});

const drawer = createDrawer({
  onClose: ({ restoreFocus } = {}) => setDrawerOpen(false, { restoreFocus }),
  onOpenChange: (isOpen, { restoreFocus } = {}) => {
    hud.setControlsExpanded(isOpen);
    if (!isOpen && restoreFocus) hud.focusControlsButton();
  },
  onTabChange: (tab) => {
    if (tab === 'rig' && state.source === 'demo') {
      updateDemoLutReproj();
      updateDemoAccuracy({ force: true });
    } else if (tab === 'align') {
      syncIntrinsics();
    } else if (tab === 'takes') {
      if (state.source === 'demo' && !takesFetchedInDemo && connState !== 'connected') {
        takesFetchedInDemo = true;
        void refreshRecordings({ quiet: true });
      }
    }
  },
  onStateChange: (partial) => {
    if ('colorMode' in partial) userPickedColorMode = true;
    if ('depthMinM' in partial || 'depthMaxM' in partial) userPickedDepthRamp = true;
    setState(partial, { fromUser: true });
  },
  onParticleChange: (target, partial) => updateParticleOptions(target, partial),
  onParticlePulse: () => {
    if (engine) engine.hitParticles(1.6, 1.6);
  },
  onReset4dMemory: () => {
    if (engine) engine.resetLiveVolumeMemory();
    hud.showToast('4D volumetric memory reset', 1800);
  },
  onRelayConnectToggle: (url) => handleRelayConnectToggle(url),
  onRelayConnect: (url) => connectRelay(url, { switchToLive: true }),
  onToggleSensor: (sid) => toggleSensor(sid),
  onNodeAdmin: (sid, action) => sendNodeAdmin(sid, action),
  onSyncRestartRig: (action) => sendSyncRestartRig(action),
  onCaptureBg: () => handleCaptureBgClick(),
  onClearBg: () => clearBackground(),
  onBgMarginChange: (mm) => {
    liveSettings.bgMargin = mm;
    relay.setBgMargin(mm);
  },
  onDenoiseChange: (n) => {
    liveSettings.denoise = n;
    relay.setDenoise(n);
  },
  onErodeChange: (px) => {
    liveSettings.erode = px;
    relay.setErode(px);
  },
  onCameraModeChange: (cam, changedKey) => handleCameraModeChange(cam, changedKey),
  onToggleIrMode: (enabled) => handleUserToggleIr(enabled),
  onIrGammaChange: (g) => handleUserIrGamma(g),
  onRoughAlign: () => startRoughAlign(),
  onFineAlign: (radiusM) => startFineAlign(radiusM),
  onToggleCalibLock: (sid) => toggleCalibLock(sid),
  onDetectFloor: () => detectFloorAndAlign(),
  onTogglePickFloor: () => togglePickFloor(),
  onResetAlign: () => resetAlignment(),
  onResetFloorSnap: () => resetFloorSnap(),
  onExportPly: () => exportPly(),
  onExportCalib: () => exportCalibrationJson(),
  onToggleRecord: (name) => toggleRecord(name),
  onToggleLoop: () => togglePlaybackLoop(),
  onToggleOverlayLive: () => toggleOverlayLiveDuringPlayback(),
  onRefreshTakes: () => {
    void refreshRecordings({ quiet: false });
  },
  onPlayTake: (item) => {
    void playRecording(item);
  },
  onPauseTake: () => pausePlayback(),
  onResumeTake: () => resumePlayback(),
  onStopTake: () => stopPlayback(),
  onToggleTakeParticles: (item, on) => setRecordingParticles(item, on),
  onDeleteTake: (item) => deleteRecording(item),
  onSelectPreset: (presetId) => setCameraPreset(presetId),
  onResetCamera: () => resetCamera(),
  onToggleVr: () => {
    void toggleVr();
  },
  onXrAlign: () => {
    if (!engine) return;
    engine.startOrFinishXrAlign();
    syncXrUi();
  },
  onXrAlignCancel: () => {
    if (!engine) return;
    engine.cancelXrAlign();
    syncXrUi();
  },
  onXrOffsetInput: (offset) => {
    if (engine) engine.setXrOffset(offset, true);
  },
  onXrOffsetReset: () => {
    if (!engine) return;
    engine.resetXrOffset();
    drawer.setXrOffset(engine.getXrOffset());
  },
  onFlashlightToggle: (on) => {
    if (engine) engine.setFlashlightOn(on);
  },
  onFlashlightOptions: (opts) => {
    if (engine) engine.setFlashlightOptions(opts);
  },
  onPcDepthEnhance: (enabled) => {
    if (relay.getState() === 'connected') {
      relay.setEnhance({ enabled: Boolean(enabled), hole_fill_px: 2, smooth_sigma: 25.0 });
    }
    drawer.setPcDepthEnhance(Boolean(enabled));
  },
  onSelectAvatar: (avatarId) => handleSelectAvatar(avatarId),
  onFitAvatar: (takeId) => handleFitAvatar(takeId),
  onToggleAvatarGuide: () => toggleAvatarGuide(),
  onExportAvatarPly: (avatarId) => handleExportAvatarPly(avatarId),
  onAddEcho: () => {
    void triggerAddEcho();
  },
  onClearEchoes: () => {
    if (engine) engine.clearEchoes();
    drawer.setEchoStatus(0);
  },
  onForkClones: () => {
    triggerForkParallelPaths();
  },
  onClearClones: () => {
    if (relay.getState() === 'connected') relay.clearBranches();
    if (engine) engine.clearParallelPaths();
    drawer.setParallelPathsStatus(0);
  },
});

// --- CPR1 player -----------------------------------------------------------
const player = new CprPlayer({
  loop: playbackLoop,
  speed: playbackSpeed,
  onEnded: () => {
    syncTakesUi();
    syncTransport();
  },
});

function lookupPlaybackSkeleton(tSec) {
  const frames = playbackSkeletonFrames;
  if (!frames || frames.length === 0 || !Number.isFinite(tSec)) return null;
  let lo = 0;
  let hi = frames.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (frames[mid].t < tSec) lo = mid + 1;
    else hi = mid;
  }
  let best = frames[lo];
  let bestDt = Math.abs(best.t - tSec);
  if (lo > 0) {
    const prev = frames[lo - 1];
    const dt = Math.abs(prev.t - tSec);
    if (dt < bestDt) {
      best = prev;
      bestDt = dt;
    }
  }
  return bestDt <= 0.35 ? best.joints : null;
}

function closeBundleBitmaps(decoded) {
  for (let i = 0; i < decoded.length; i++) {
    const d = decoded[i];
    if (!d) continue;
    if (d.colBmp && typeof d.colBmp.close === 'function') d.colBmp.close();
    if (d.texBmp && typeof d.texBmp.close === 'function') d.texBmp.close();
  }
}

function commitPlaybackBatchAtomic(items, bundleTimeSec) {
  if (!engine || !items || items.length === 0) return;
  if (lastPlaybackTimeSec >= 0 && Number.isFinite(bundleTimeSec) &&
      (bundleTimeSec + 0.15 < lastPlaybackTimeSec || bundleTimeSec - lastPlaybackTimeSec > 0.6)) {
    if (typeof engine.resetPlaybackVolumeMemory === 'function') {
      engine.resetPlaybackVolumeMemory();
    }
  }
  if (Number.isFinite(bundleTimeSec)) lastPlaybackTimeSec = bundleTimeSec;
  for (let i = 0; i < items.length; i++) {
    const it = items[i];
    if (!it || !it.frame) continue;
    engine.pushPlaybackFrame(it.frame.sensorId, it.frame, it.calib || null);
  }
  const skel = lookupPlaybackSkeleton(bundleTimeSec);
  if (skel && typeof engine.setPlaybackSkeleton === 'function') {
    engine.setPlaybackSkeleton(skel, performance.now());
  }
}

function flushPlaybackBatch() {
  playbackBatchScheduled = false;
  if (pendingPlaybackBatch.length === 0) return;
  const batch = pendingPlaybackBatch;
  pendingPlaybackBatch = [];
  if (!engine) return;

  // Deduplicate by sensorId (keep latest entry per sensor in this atomic tick).
  const bySid = new Map();
  let bundleTimeSec = NaN;
  for (let i = 0; i < batch.length; i++) {
    const it = batch[i];
    if (!it || !it.frame) continue;
    if (it.calib && !it.calib.xyTable) ensureCalibXyTable(it.calib);
    bySid.set(it.frame.sensorId, it);
    if (it.entry && Number.isFinite(it.entry.t)) {
      bundleTimeSec = Number.isFinite(bundleTimeSec) ? Math.max(bundleTimeSec, it.entry.t) : it.entry.t;
    }
  }
  const items = Array.from(bySid.values());
  if (items.length === 0) return;
  if (!Number.isFinite(bundleTimeSec)) {
    bundleTimeSec = player.getState().time;
  }

  const needsDecode = items.some(
    (it) => it.frame.magic === 'CPV4' &&
      ((it.frame.colorJpeg && !it.frame.colorBitmap) ||
       (it.frame.texture && it.frame.texture.data && !it.frame.texture.bitmap))
  );
  if (!needsDecode) {
    commitPlaybackBatchAtomic(items, bundleTimeSec);
    return;
  }

  const seq = ++playbackBundleSeq;
  const loadSeq = playbackLoadSeq;
  const dw = getDecodeWorker();
  Promise.all(
    items.map((it) => {
      const f = it.frame;
      const colJob = (f.magic === 'CPV4' && f.colorJpeg && !f.colorBitmap)
        ? dw.decodeJpegAsync(f.colorJpeg)
            .then((res) => (res && res.bitmap ? res.bitmap : null))
            .catch(() => null)
        : Promise.resolve(null);
      const texJob = (f.magic === 'CPV4' && f.texture && f.texture.data && !f.texture.bitmap)
        ? dw.decodeJpegAsync(f.texture.data)
            .then((res) => (res && res.bitmap ? res.bitmap : null))
            .catch(() => null)
        : Promise.resolve(null);
      return Promise.all([colJob, texJob]).then(([colBmp, texBmp]) => ({ colBmp, texBmp }));
    })
  ).then((decoded) => {
    if (loadSeq !== playbackLoadSeq || seq < playbackCommittedSeq) {
      closeBundleBitmaps(decoded);
      return;
    }
    playbackCommittedSeq = seq;
    for (let i = 0; i < items.length; i++) {
      const f = items[i].frame;
      const d = decoded[i];
      if (d && d.colBmp) f.colorBitmap = d.colBmp;
      if (d && d.texBmp && f.texture) f.texture.bitmap = d.texBmp;
    }
    commitPlaybackBatchAtomic(items, bundleTimeSec);
  }).catch(() => {});
}

function handlePlaybackFrame(frame, calib, entry = null) {
  if (!engine || !frame) return;
  pendingPlaybackBatch.push({ frame, calib: calib || null, entry: entry || null });
  if (!playbackBatchScheduled) {
    playbackBatchScheduled = true;
    if (typeof queueMicrotask === 'function') {
      queueMicrotask(flushPlaybackBatch);
    } else {
      Promise.resolve().then(flushPlaybackBatch);
    }
  }
}

// --- Relay client ----------------------------------------------------------
const relay = new RelayClient(
  {
    onStateChange: handleRelayStateChange,
    onRawFrame: handleRawFrame,
    onSensorCalib: handleSensorCalib,
    onRigPoses: handleRigPoses,
    onCalibStatus: handleCalibStatus,
    onSkeleton: handleSkeleton,
    onRecordStatus: handleRecordStatus,
    onRecordings: handleRecordings,
    onAvatars: handleAvatars,
    onAvatarStatus: handleAvatarStatus,
    onNodeStatus: handleNodeStatus,
    onSyncRestartStatus: handleSyncRestartStatus,
    onRelayState: handleRelayStateMsg,
    onXrPose: handleXrPose,
    onMotionBranch: handleMotionBranch,
    onCmdError: handleCmdError,
    onWatchdogTimeout: handleWatchdogTimeout,
    onStats: handleRelayStats,
  },
  {
    autoParse: false,
    httpBase: wsUrlToHttpBase(initialWsUrl),
    fetchImpl: (url, init) => {
      if (activeHealthSignal && typeof url === 'string' && url.endsWith('/api/health')) {
        return window.fetch(url, { ...(init || {}), signal: activeHealthSignal, cache: 'no-store' });
      }
      return window.fetch(url, init);
    },
  }
);

async function fetchHealthWithTimeout(timeoutMs = HEALTH_TIMEOUT_MS) {
  const controller = new AbortController();
  const prevSignal = activeHealthSignal;
  activeHealthSignal = controller.signal;
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await relay.fetchHealth();
  } catch {
    return null;
  } finally {
    window.clearTimeout(timer);
    if (activeHealthSignal === controller.signal) {
      activeHealthSignal = prevSignal;
    }
  }
}

// --- UI sync helpers -------------------------------------------------------
function syncHudMeta() {
  const isLive = state.source === 'live';
  const activePts = lastEngineStats && Number.isFinite(lastEngineStats.activePoints)
    ? lastEngineStats.activePoints
    : null;
  const renderFps = lastEngineStats && Number.isFinite(lastEngineStats.fps)
    ? lastEngineStats.fps
    : null;
  const recvFps = isLive && relayStats && Number.isFinite(relayStats.fps)
    ? relayStats.fps
    : null;

  hud.setMeta({
    source: state.source,
    depthMode: state.depthMode,
    connState,
    wireFormat: getActiveWireFormat(),
    resolutionText: getLiveResolutionText(),
    activePoints: activePts,
    renderFps,
    recvFps,
  });
}

function syncRelayUi() {
  drawer.setRelayStatus({
    url: wsUrl,
    connState,
    wireFormat: getActiveWireFormat(),
    attempt: reconnectAttempt,
    kbps: relayStats ? relayStats.kbps : null,
    isLive: state.source === 'live',
  });
}

function syncTransport() {
  const takeState = player.getState();
  transport.sync({
    source: state.source,
    connState,
    wireFormat: getActiveWireFormat(),
    recordStatus,
    demoPlaying: state.playing,
    demoFrameIndex: state.frameIndex,
    demoFrameCount: dataset ? dataset.nFrames : 32,
    demoSpeed: state.speed,
    takeState,
  });
}

function syncRecordUi() {
  const isRecording = recordStatus && recordStatus.state === 'recording';
  const canRecord = state.source === 'live' && connState === 'connected';
  let statusText = recordNote;
  let statusTone = recordNoteTone;
  if (isRecording) {
    statusText = formatRecordReadout(recordStatus);
    statusTone = recordStatus.dropped > 0 ? 'warn' : '';
  }
  drawer.setRecordUi({
    recording: isRecording,
    canRecord,
    statusText,
    statusTone,
    loop: playbackLoop,
    overlayLive: overlayLiveDuringPlayback,
  });
}

function syncTakesUi() {
  const pState = player.getState();
  drawer.setRecordings(
    recordings,
    {
      activeId: pState.loaded ? activeTakeId : null,
      loadingId: loadingTakeId,
      playing: pState.playing,
      paused: pState.paused,
      particleIds: recordingParticleIds,
      canDelete: connState === 'connected',
    },
    takesEmptyText
  );
}

function syncXrUi() {
  const alignState = engine ? engine.getXrAlignState() : null;
  const alignActive = Boolean(alignState && alignState.active);
  const statusText = xrAlignStatusText || (alignState && alignState.status) || null;
  hud.setXrState({ supported: xrSupported, presenting: xrPresenting });
  drawer.setXrState({
    supported: xrSupported,
    presenting: xrPresenting,
    alignActive,
    statusText,
  });
}

function syncBackgroundUi() {
  const envInfo = engine
    ? engine.getEnvironmentInfo()
    : { hasContent: false, hasMesh: false, pointCount: 0 };
  drawer.setEnvInfo(envInfo);

  const knownIds = getKnownLiveSensorIds();
  const total = Math.max(knownIds.length, bgAcked.size);

  let bgText = 'No background plate set.';
  let bgTone = '';
  if (bgCountdownSec > 0) {
    bgText = `Step out of frame. Capturing in ${bgCountdownSec}s...`;
    bgTone = 'warn';
  } else if (bgOverrideText) {
    bgText = bgOverrideText;
  } else if (bgAcked.size > 0) {
    const waiting = knownIds.filter((id) => !bgAcked.has(id));
    if (bgCapturing && waiting.length > 0) {
      bgText =
        `Background set on ${bgAcked.size}/${total} cameras ` +
        `(averaging ${waiting.map((id) => `K${id}`).join(', ')}...).`;
      bgTone = 'warn';
    } else {
      bgText = `Background set on ${bgAcked.size}/${total} ${total === 1 ? 'camera' : 'cameras'}.`;
      bgTone = bgAcked.size >= total ? 'ok' : 'warn';
    }
  } else if (bgCapturing) {
    bgText = bgAckTimedOut
      ? 'Capture sent (awaiting node confirmation).'
      : `Capturing background (${BG_CAPTURE_FRAMES} frames)...`;
    bgTone = 'warn';
  }

  let envText = envStatusOverride;
  let envTone = envStatusTone;
  if (!envText && envInfo.hasContent) {
    envText = `Env plate: ${formatPointsShort(envInfo.pointCount)} pts`;
    envTone = '';
  }

  drawer.setBackgroundStatus({
    countdownSec: bgCountdownSec,
    bgText,
    bgTone,
    envText,
    envTone,
  });
}

function syncCamerasUi() {
  const isLive = state.source === 'live';
  if (!isLive) {
    const demoFps = dataset ? dataset.fps : null;
    const items = activeSensors.map((s) => ({
      sensorId: s.sensorId,
      slotIndex: s.slotIndex,
      label: s.label || `K${s.sensorId}`,
      hex: s.hex,
      visible: s.visible !== false,
      width: s.width || (state.depthMode === MODE_BINNED ? 320 : 640),
      height: s.height || (state.depthMode === MODE_BINNED ? 288 : 576),
      syncDelayUsec: s.syncDelayUsec,
      role: s.role || 'Demo',
      statusText: s.role || 'Demo',
      statusTone: 'muted',
      fps: demoFps,
      offline: false,
    }));
    drawer.setCameras(items, { isLive: false, connected: false });
    drawer.setSyncRestartState({ visible: false, connected: false, busy: false });
    syncCalibLocksUi();
    return;
  }

  const byId = new Map();
  for (const s of activeSensors) {
    byId.set(Number(s.sensorId), s);
  }
  const allIds = new Set(byId.keys());
  for (const sid of relayConnectedSensors) allIds.add(sid);
  for (const sid of adminState.keys()) allIds.add(sid);
  const sortedIds = Array.from(allIds).sort((a, b) => a - b);

  const items = sortedIds.map((sid) => {
    const s = byId.get(sid);
    const rStat = relayStats && relayStats.sensors ? relayStats.sensors[sid] : null;
    const calib = sensorCalibs.get(sid);
    const adm = adminState.get(sid);
    const isConnected = relayConnectedSensors.has(sid) || Boolean(s);
    const offline = !s && !relayConnectedSensors.has(sid);

    let statusText = bgAcked.has(sid) ? 'BG set' : 'Raw';
    let statusTone = bgAcked.has(sid) ? 'ok' : 'muted';
    if (adm && adm.label) {
      statusText = adm.label;
      statusTone = adm.tone || 'warn';
    } else if (!isConnected) {
      statusText = 'Offline';
      statusTone = 'muted';
    }

    const expandAdmin = Boolean(adm && adm.expand);
    if (adm && adm.expand) adm.expand = false;

    const syncRole = sensorSyncRoles.get(sid) || '';
    const transport = sensorTransports.get(sid) || '';
    const syncRoleLabel = syncRole === 'master'
      ? 'Master'
      : syncRole === 'sub'
        ? 'Sync Sub'
        : syncRole === 'standalone'
          ? 'Standalone'
          : '';

    return {
      sensorId: sid,
      slotIndex: s ? s.slotIndex : sid,
      label: (s && s.label) || `K${sid}`,
      hex: (s && s.hex) || getSensorStyle(sid).hex,
      visible: s ? s.visible !== false : true,
      width: (s && s.width) || (calib && calib.depth.w) || 0,
      height: (s && s.height) || (calib && calib.depth.h) || 0,
      transport,
      syncRoleLabel,
      magic: rStat ? rStat.lastMagic : '',
      fps: rStat ? rStat.fps : 0,
      statusText,
      statusTone,
      offline,
      expandAdmin,
      adminDetail: adm ? adm.detail : '',
      adminTone: adm ? adm.tone : '',
    };
  });

  drawer.setCameras(items, { isLive: true, connected: connState === 'connected' });
  drawer.setSyncRestartState({
    visible: isLive && (sortedIds.length > 0 || syncRestartBusy),
    connected: connState === 'connected',
    busy: syncRestartBusy,
    text: syncRestartText,
    tone: syncRestartTone,
  });
  syncCalibLocksUi();
}

function syncIntrinsics() {
  if (state.source === 'demo') {
    const cams = dataset?.calibration?.cameras;
    if (!Array.isArray(cams) || cams.length === 0) {
      drawer.setIntrinsicsEntries([], { canExportCalib: false });
      return;
    }
    const mode = state.depthMode === MODE_BINNED ? MODE_BINNED : MODE_UNBINNED;
    const entries = cams.map((cam, i) => {
      const modeCal = cam.modes?.[mode] || cam.modes?.[MODE_UNBINNED];
      const p = modeCal?.parameters || {};
      const xy = dataset.xyTables?.[mode]?.[i];
      const ext = cam.extrinsics;
      const rig = ext && ext.depth_to_world_R && ext.depth_to_world_t_m
        ? { R: ext.depth_to_world_R, t: ext.depth_to_world_t_m }
        : null;
      return {
        sensorId: i,
        label: cam.id || `K${i}`,
        hex: getSensorStyle(i, cam).hex,
        serial: cam.serial || '',
        depth: {
          w: modeCal?.resolution_width ?? modeCal?.width ?? 0,
          h: modeCal?.resolution_height ?? modeCal?.height ?? 0,
          fx: p.fx,
          fy: p.fy,
          cx: p.cx,
          cy: p.cy,
          dist: [p.k1, p.k2, p.p1, p.p2, p.k3, p.k4, p.k5, p.k6],
          metricRadius: modeCal?.metric_radius,
        },
        maxReprojErrPx: xy ? xy.maxReprojErrPx : NaN,
        extrinsic: null,
        rig,
        color: null,
        signature: `demo:${mode}:${i}`,
      };
    });
    drawer.setIntrinsicsEntries(entries, { canExportCalib: true });
    return;
  }

  const sids = Array.from(sensorCalibs.keys()).sort((a, b) => a - b);
  const entries = sids.map((sid) => {
    const c = sensorCalibs.get(sid);
    const rigSig = c.rig && c.rig.t ? c.rig.t.map((v) => v.toFixed(4)).join(',') : 'id';
    const extSig = c.extrinsic && c.extrinsic.t ? c.extrinsic.t.map((v) => v.toFixed(4)).join(',') : 'id';
    const colSig = c.color ? `${c.color.w}x${c.color.h}` : '';
    return {
      sensorId: sid,
      label: getSensorLabel(sid),
      hex: getSensorHex(sid),
      depth: c.depth,
      maxReprojErrPx: c.xyTable ? c.xyTable.maxReprojErrPx : NaN,
      extrinsic: c.extrinsic,
      rig: c.rig,
      color: c.color,
      signature: `live:${c.key}|${extSig}|${rigSig}|${colSig}`,
    };
  });
  const canExport = entries.length > 0 || Boolean(lastRigPoses);
  drawer.setIntrinsicsEntries(entries, { canExportCalib: canExport });
}

function syncCameraPresets() {
  if (!engine) return;
  const presets = engine.getCameraPresets();
  drawer.setCameraPresets(presets, activePreset);
}

function renderFeeds(force = false, nowMs = performance.now()) {
  if (!engine || !feeds.isOpen()) return;
  feeds.renderIfNeeded({
    source: state.source,
    getFrame: (sid) => engine.getLatestFrame(sid),
    getCalib: (sid) => (state.source === 'live' ? sensorCalibs.get(sid) || null : null),
    dataset,
    mode: state.depthMode,
    frameIndex: state.frameIndex,
    noiseScale: state.noiseScale,
    flyingPixels: state.flyingPixels,
    irMode: state.irMode,
    depthMinM: state.depthMinM,
    depthMaxM: state.depthMaxM,
    nowMs,
    force,
  });
}

// --- Demo accuracy helpers -------------------------------------------------
function populateDemoStaticMeta() {
  const cams = dataset?.calibration?.cameras;
  if (!Array.isArray(cams) || cams.length === 0) return;

  const delays = cams.map((c) => Math.round(c.sync_delay_usec || 0)).join(' / ');
  const tilt = cams[0].internal_depth_tilt_deg;
  const tMm = cams[0].extrinsics?.depth_to_color_t_mm;

  drawer.setDemoAccuracy({
    syncDelay: `${delays} \u00b5s`,
    opticalTilt: Number.isFinite(tilt) ? `${tilt.toFixed(1)}\u00b0 down` : undefined,
    rgbBaseline:
      Array.isArray(tMm) && Number.isFinite(tMm[0])
        ? `${Math.abs(tMm[0]).toFixed(1)} mm`
        : undefined,
  });
  updateDemoLutReproj();
}

function updateDemoLutReproj() {
  if (!dataset || !dataset.xyTables) return;
  const tables = dataset.xyTables[state.depthMode];
  if (!Array.isArray(tables) || tables.length === 0) return;
  let maxErr = 0;
  let found = false;
  for (const t of tables) {
    if (t && Number.isFinite(t.maxReprojErrPx)) {
      if (t.maxReprojErrPx > maxErr) maxErr = t.maxReprojErrPx;
      found = true;
    }
  }
  drawer.setDemoAccuracy({
    lutReproj: found ? formatReprojErr(maxErr) : '--',
    lutReprojTitle: found ? `Max across ${tables.length} sensors: ${maxErr.toExponential(2)} px` : '',
  });
}

function updateDemoAccuracy({ force = false } = {}) {
  if (state.source !== 'demo' || !dataset || typeof dataset.computeFrameErrorMm !== 'function') {
    return;
  }
  const visible = drawer.isOpen() && drawer.getTab() === 'rig';
  if (!force && !visible) return;
  if (!force && state.playing && performance.now() - lastDemoErrorMs < 120) return;

  const activeCams = getDemoActiveCams();
  const key = [
    state.depthMode,
    state.frameIndex,
    state.unprojection,
    Number(state.noiseScale).toFixed(4),
    state.flyingPixels ? 1 : 0,
    activeCams.map((v) => (v ? 1 : 0)).join(''),
  ].join('|');

  let res = lastDemoError;
  if (key !== lastDemoErrorKey || !res) {
    res = dataset.computeFrameErrorMm(state.depthMode, state.frameIndex, {
      unprojection: state.unprojection,
      noiseScale: state.noiseScale,
      flyingPixels: state.flyingPixels,
      activeCams,
    });
    lastDemoErrorKey = key;
    lastDemoError = res;
    lastDemoErrorMs = performance.now();
  }
  if (!res) return;

  const surface = Number.isFinite(res.rmsSurfaceMm) ? res.rmsSurfaceMm : res.rmsMm;
  drawer.setDemoAccuracy({
    surfaceRms: surface,
    totalRms: res.rmsMm,
    maxErr: res.maxMm,
    activePoints: res.activePoints,
  });
}

// --- Core state & source management ----------------------------------------
function getState() {
  return { ...state };
}

function setState(partial, { fromUser = false, skipTextureSync = false } = {}) {
  if (!partial || typeof partial !== 'object') return getState();
  const prev = state;
  const nextPartial = { ...partial };

  if (fromUser && 'meshTextureEnabled' in nextPartial) {
    storageSet(STORAGE_MESH_TEXTURE, nextPartial.meshTextureEnabled ? '1' : '0');
  }
  if (fromUser && 'xrUseSkeleton' in nextPartial) {
    storageSet(STORAGE_XR_USE_SKELETON, nextPartial.xrUseSkeleton ? '1' : '0');
  }

  state = { ...state, ...nextPartial };
  if (engine) {
    engine.setState(nextPartial);
    const fromEngine = engine.getState();
    if (fromEngine) state = { ...state, ...fromEngine };
  }

  if (!state.showLabels) {
    hud.updateLabels([], false);
  }

  const irTurnedOn = !prev.irMode && state.irMode;
  const texTurnedOff = prev.meshTextureEnabled && !state.meshTextureEnabled;
  if (engine && (irTurnedOn || texTurnedOff)) {
    engine.clearLiveTextures();
  }

  const texInputsChanged =
    prev.renderMode !== state.renderMode ||
    prev.colorMode !== state.colorMode ||
    prev.irMode !== state.irMode ||
    prev.meshTextureEnabled !== state.meshTextureEnabled ||
    prev.liveGapFill !== state.liveGapFill ||
    prev.liveGapRadiusPx !== state.liveGapRadiusPx ||
    prev.cloudAsParticles !== state.cloudAsParticles ||
    prev.shellSeparation !== state.shellSeparation;
  if (!skipTextureSync && texInputsChanged) {
    syncTexture();
  }

  drawer.syncState(state);
  syncHudMeta();
  syncTransport();

  const avatarInputsChanged =
    prev.avatarMode !== state.avatarMode ||
    prev.avatarTier !== state.avatarTier ||
    prev.avatarId !== state.avatarId;
  if (avatarInputsChanged) {
    if (state.source === 'live' && 'avatarId' in nextPartial) {
      selectedLiveAvatarId = state.avatarId || '';
    }
    void ensureActiveAvatarLoaded();
  }

  if (state.source === 'demo') {
    if (prev.depthMode !== state.depthMode) {
      updateDemoLutReproj();
      syncIntrinsics();
      syncCamerasUi();
    }
    if (
      prev.depthMode !== state.depthMode ||
      prev.unprojection !== state.unprojection ||
      prev.noiseScale !== state.noiseScale ||
      prev.flyingPixels !== state.flyingPixels ||
      prev.frameIndex !== state.frameIndex
    ) {
      updateDemoAccuracy({ force: drawer.isOpen() && drawer.getTab() === 'rig' });
    }
  }

  renderFeeds(
    prev.depthMode !== state.depthMode ||
      prev.noiseScale !== state.noiseScale ||
      prev.flyingPixels !== state.flyingPixels ||
      prev.irMode !== state.irMode ||
      prev.depthMinM !== state.depthMinM ||
      prev.depthMaxM !== state.depthMaxM
  );

  return getState();
}

function updateParticleOptions(target, partial) {
  if (target === 'env') {
    envParticleOpts = { ...envParticleOpts, ...partial };
    if (engine) {
      engine.setEnvParticleOptions(partial);
      const cur = engine.getEnvParticleOptions();
      if (cur) envParticleOpts = { ...envParticleOpts, ...cur };
    }
  } else {
    subjectParticleOpts = { ...subjectParticleOpts, ...partial };
    if (engine) {
      engine.setSubjectParticleOptions(partial);
      const cur = engine.getSubjectParticleOptions();
      if (cur) subjectParticleOpts = { ...subjectParticleOpts, ...cur };
    }
  }
  drawer.setParticleOptions(subjectParticleOpts, envParticleOpts, {
    supported: floatFboSupported,
  });
}

function setDrawerOpen(open, { restoreFocus = false } = {}) {
  const next = typeof open === 'boolean' ? open : !drawer.isOpen();
  if (next && isMobileViewport() && feeds.isOpen()) {
    setFeedsOpen(false);
  }
  drawer.setOpen(next);
  hud.setControlsExpanded(next);
  if (next) {
    const tab = drawer.getTab();
    if (tab === 'rig' && state.source === 'demo') {
      updateDemoLutReproj();
      updateDemoAccuracy({ force: true });
    } else if (tab === 'align') {
      syncIntrinsics();
    } else if (tab === 'takes' && state.source === 'demo' && !takesFetchedInDemo && connState !== 'connected') {
      takesFetchedInDemo = true;
      void refreshRecordings({ quiet: true });
    }
  } else if (restoreFocus) {
    hud.focusControlsButton();
  }
}

function setFeedsOpen(open, { restoreFocus = false } = {}) {
  const next = typeof open === 'boolean' ? open : !feeds.isOpen();
  if (next && isMobileViewport() && drawer.isOpen()) {
    setDrawerOpen(false);
  }
  feeds.setOpen(next);
  hud.setFeedsExpanded(next);
  if (next) {
    renderFeeds(true);
  } else {
    if (pickFloorActive) cancelPickFloor({ quiet: true });
    if (restoreFocus) hud.focusFeedsButton();
  }
}

function openTab(tabId) {
  const ok = drawer.setTab(tabId);
  if (ok && !drawer.isOpen()) {
    setDrawerOpen(true);
  }
  return ok;
}

function toggleSensor(sensorId) {
  if (!engine) return;
  const cur = activeSensors.find((s) => Number(s.sensorId) === Number(sensorId));
  if (!cur) return;
  const next = cur.visible === false;
  engine.setSensorVisible(Number(sensorId), next);
  const refreshed = engine.getSensors();
  if (Array.isArray(refreshed)) {
    handleSensorsChange(refreshed);
  }
  if (state.source === 'demo') {
    updateDemoAccuracy({ force: drawer.isOpen() && drawer.getTab() === 'rig' });
  }
}

function setCameraPreset(presetId, opts = {}) {
  if (!presetId) return;
  activePreset = presetId;
  drawer.setActivePreset(presetId);
  if (engine) engine.setCameraPreset(presetId, opts);
}

function resetCamera() {
  if (engine) engine.resetCamera();
  activePreset = 'hero';
  drawer.setActivePreset('hero');
}

async function ensureDemoDataset({ showOverlay = true } = {}) {
  if (dataset) return dataset;
  if (demoLoadPromise) return demoLoadPromise;

  if (showOverlay) {
    showLoadingOverlay('Loading calibration...', 0.08);
  }
  demoLoadPromise = loadK4aDataset({
    calibrationUrl: 'data/calibration.json',
    datasetUrl: 'data/walk_nfov_unbinned.k4as.gz',
    decodeWorker: getDecodeWorker(),
    onProgress: (label, frac) => {
      if (!showOverlay) return;
      const f = Number.isFinite(frac) ? 0.08 + 0.82 * clamp(frac, 0, 1) : NaN;
      setLoadingProgress(label, f);
    },
  })
    .then((loaded) => {
      dataset = loaded;
      hasDemo = true;
      if (engine) {
        if (showOverlay) setLoadingProgress('Uploading calibration and pointclouds...', 0.94);
        engine.setDataset(loaded);
      }
      populateDemoStaticMeta();
      return loaded;
    })
    .finally(() => {
      demoLoadPromise = null;
    });

  return demoLoadPromise;
}

async function setSource(nextSource, { connect = true, fallbackToLive = false, showOverlay = true } = {}) {
  const target = nextSource === 'live' ? 'live' : 'demo';
  const seq = ++sourceSwitchSeq;

  if (target === 'demo') {
    if (!hasDemo) {
      hud.showToast('Demo dataset is not available on this server.');
      return false;
    }
    try {
      await ensureDemoDataset({ showOverlay });
    } catch (err) {
      if (seq !== sourceSwitchSeq) return false;
      hasDemo = false;
      hud.setSource(state.source, { hasDemo });
      if (fallbackToLive) {
        return setSource('live', { connect: true, showOverlay: false });
      }
      hud.showError(err);
      hideLoadingOverlay();
      return false;
    }
    if (seq !== sourceSwitchSeq) return false;

    // Stop any active live take playback (restores showSubject if soloed) & pause live socket.
    if (activeTakeId || savedShowSubjectBeforeSolo !== null) {
      stopPlayback();
    }
    cancelBgCountdown();
    cancelPickFloor({ quiet: true });
    if (relay.getState() !== 'disconnected') {
      relay.disconnect();
    }
    if (engine) {
      engine.setPlaybackVisible(false);
      engine.setSource('demo');
      engine.setXrHostKey(window.location.host || 'demo');
      drawer.setXrOffset(engine.getXrOffset());
    }

    const patch = { source: 'demo', avatarId: DEMO_AVATAR_ID };
    avatarErrorText = '';
    if (!userPickedColorMode) patch.colorMode = 'sensor';
    if (!userPickedDepthRamp) {
      patch.depthMinM = DEMO_DEPTH_MIN_M;
      patch.depthMaxM = DEMO_DEPTH_MAX_M;
    }
    state = { ...state, ...patch };
    if (engine) {
      engine.setState(patch);
      const es = engine.getState();
      if (es) state = { ...state, ...es };
      handleSensorsChange(engine.getSensors());
    }

    hud.setSource('demo', { hasDemo });
    drawer.syncState(state);
    drawer.setHasFloorSnap(false, false);
    drawer.setFloorStatus('');
    drawer.setCalibDisplay({
      text: 'Demo rig uses factory-aligned synthetic calibration.',
      rows: [],
      unsolvedNote: '',
    });
    syncRelayUi();
    syncRecordUi();
    syncTakesUi();
    void ensureActiveAvatarLoaded();
    syncIntrinsics();
    syncCameraPresets();
    syncHudMeta();
    syncTransport();
    updateDemoLutReproj();
    updateDemoAccuracy({ force: true });
    feeds.setExposureVisible(false);
    feeds.invalidate();
    renderFeeds(true);
    if (showOverlay) {
      setLoadingProgress('Ready', 1);
      hideLoadingOverlay();
    }
    return true;
  }

  // target === 'live'
  if (engine) {
    engine.setSource('live');
    engine.setPlaybackVisible(player.getState().loaded);
    engine.setXrHostKey(extractHostKey(wsUrl));
    drawer.setXrOffset(engine.getXrOffset());
  }

  const patch = { source: 'live', avatarId: selectedLiveAvatarId };
  avatarErrorText = '';
  if (!userPickedColorMode) patch.colorMode = 'rgb';
  if (!userPickedDepthRamp) {
    patch.depthMinM = LIVE_DEPTH_MIN_M;
    patch.depthMaxM = LIVE_DEPTH_MAX_M;
  }
  state = { ...state, ...patch };
  if (engine) {
    engine.setState(patch);
    const es = engine.getState();
    if (es) state = { ...state, ...es };
    handleSensorsChange(engine.getSensors());
  }

  hud.setSource('live', { hasDemo });
  drawer.syncState(state);
  drawer.setHasFloorSnap(hasFloorSnap, true);
  drawer.setLiveSettings({ ...liveSettings, irGamma, irMode: state.irMode });
  renderRigPosesDisplay();
  syncBackgroundUi();
  syncRelayUi();
  syncRecordUi();
  syncTakesUi();
  void ensureActiveAvatarLoaded();
  syncIntrinsics();
  syncCameraPresets();
  syncHudMeta();
  syncTransport();
  feeds.setExposureVisible(true);
  feeds.invalidate();

  if (connect && relay.getState() === 'disconnected') {
    relay.connect(wsUrl);
  } else if (relay.getState() === 'connected') {
    syncTexture({ force: true });
    lastSentClientTier = '';
    syncClientTier({ force: true });
    void refreshAvatars();
  }
  return true;
}

// --- Relay connection & command logic --------------------------------------
function clearLiveSessionCaches() {
  sensorCalibs.clear();
  rawSensorCalibs.clear();
  relayConnectedSensors.clear();
  seenLiveSensors.clear();
  bgAcked.clear();
  for (const adm of adminState.values()) {
    if (adm.timer) window.clearTimeout(adm.timer);
  }
  adminState.clear();
  relayWire = '';
  lastWireMagic = '';
  relayStats = null;
  lastRelayTextureEnabled = null;
  lastRigPoses = null;
  rigCalibrated = false;
  rigTier = null;
  calibCollecting = false;
  awaitingFloorSnapFrame = false;
  hasFloorSnap = false;
  manualRotations.clear();
  cancelPickFloor({ quiet: true });
  bgRequested = false;
  bgCapturing = false;
  bgAckTimedOut = false;
  bgOverrideText = '';
  envStatusOverride = '';
  envStatusTone = '';
  cancelBgCountdown();
  cancelEnvCapture();
  if (engine) {
    engine.clearLive();
    engine.clearLiveSkeletons();
    engine.clearEnvironment();
    engine.setCalibBalls(null, drawer.getBallRadiusMeters(), performance.now());
    engine.resetFloorSnap();
  }
}

function connectRelay(nextUrl, { switchToLive = false } = {}) {
  const cleaned = (nextUrl || '').trim() || defaultWsUrl(window.location);
  const changed = cleaned !== wsUrl;
  wsUrl = cleaned;
  if (changed) {
    clearLiveSessionCaches();
    if (engine && state.source === 'live') {
      engine.setXrHostKey(extractHostKey(wsUrl));
      drawer.setXrOffset(engine.getXrOffset());
    }
  }
  if (switchToLive && state.source !== 'live') {
    void setSource('live', { connect: false }).then(() => {
      relay.connect(wsUrl);
    });
    return;
  }
  relay.connect(wsUrl);
}

function handleRelayConnectToggle(inputUrl) {
  const active = connState === 'connected' || connState === 'connecting' || connState === 'reconnecting';
  if (active) {
    relay.disconnect();
  } else {
    connectRelay(inputUrl, { switchToLive: true });
  }
}

function syncTexture({ force = false } = {}) {
  if (state.source !== 'live' || relay.getState() !== 'connected') return;
  const liveVolActive = Boolean(
    state.liveGapFill &&
    (state.liveGapRadiusPx ?? 16) > 0 &&
    (state.shellSeparation ?? 0) <= 0.001 &&
    (state.renderMode === 'mesh' || state.renderMode === 'splats' ||
      (state.renderMode === 'points' && !state.cloudAsParticles))
  );
  const want =
    (state.renderMode === 'mesh' || liveVolActive) &&
    state.colorMode === 'rgb' &&
    !state.irMode &&
    Boolean(state.meshTextureEnabled);
  if (!force && lastRelayTextureEnabled === want) return;
  lastRelayTextureEnabled = want;
  relay.setTexture(want);
}

function clearIrSyncTimer() {
  if (irSyncTimer !== null) {
    window.clearTimeout(irSyncTimer);
    irSyncTimer = null;
  }
}

function handleUserToggleIr(enabled) {
  const on = Boolean(enabled);
  userEnabledIr = on;
  setState({ irMode: on }, { fromUser: true, skipTextureSync: true });
  if (relay.getState() === 'connected') {
    relay.setIr(on, irGamma);
  }
  if (on && engine) {
    engine.clearLiveTextures();
  }
  syncTexture({ force: true });
}

function handleUserIrGamma(gamma) {
  irGamma = clamp(gamma, 0.2, 2.0);
  storageSet(STORAGE_IR_GAMMA, String(irGamma));
  if (state.irMode && relay.getState() === 'connected') {
    relay.setIr(true, irGamma);
  }
}

let colorControlsTimer = null;
let pendingColorControls = null;

function flushColorControls() {
  if (colorControlsTimer !== null) {
    window.clearTimeout(colorControlsTimer);
    colorControlsTimer = null;
  }
  const payload = pendingColorControls;
  pendingColorControls = null;
  if (payload && relay.getState() === 'connected') {
    relay.setColorControls(payload);
  }
}

function handleColorControlsChange(payload, { immediate = false } = {}) {
  if (!payload || typeof payload !== 'object') return;
  pendingColorControls = { ...(pendingColorControls || {}), ...payload };
  if (immediate) {
    flushColorControls();
    return;
  }
  if (colorControlsTimer === null) {
    colorControlsTimer = window.setTimeout(flushColorControls, 90);
  }
}

function handleCameraModeChange(cam, changedKey) {
  liveSettings.camera = {
    depth_mode: cam.depth_mode || MODE_UNBINNED,
    align: cam.align || 'color_to_depth',
    color_resolution: cam.color_resolution || '',
    fps: Number.isFinite(cam.fps) ? cam.fps : null,
  };

  // Selecting "Node default" leaves the node's configured value alone; there
  // is no wire command to clear an override, so avoid sending an empty field.
  if (changedKey === 'color_resolution' && !liveSettings.camera.color_resolution) return;
  if (changedKey === 'fps' && !liveSettings.camera.fps) return;

  const payload = {
    depth_mode: liveSettings.camera.depth_mode,
    align: liveSettings.camera.align,
  };
  if (liveSettings.camera.color_resolution) {
    payload.color_resolution = liveSettings.camera.color_resolution;
  }
  if (Number.isFinite(liveSettings.camera.fps)) {
    payload.fps = liveSettings.camera.fps;
  }

  if (changedKey === 'depth_mode' || changedKey === 'align' || changedKey === 'color_resolution') {
    bgAcked.clear();
    bgRequested = false;
    bgCapturing = false;
    bgAckTimedOut = false;
    bgOverrideText = 'Camera mode changed; re-capture background if needed.';
    syncBackgroundUi();
    syncCamerasUi();
  }

  relay.setCamera(payload);
}

function sendNodeAdmin(sid, action) {
  if (relay.getState() !== 'connected') return;
  const sent = relay.nodeAdmin(sid, action);
  if (!sent) return;
  setAdminEntry(sid, {
    phase: 'sent',
    label: action === 'reboot' ? 'Rebooting...' : 'Restarting...',
    detail: `${action === 'reboot' ? 'Reboot' : 'Restart'} command sent...`,
    tone: 'warn',
    expand: true,
  });
  syncCamerasUi();
}

function sendSyncRestartRig(action = 'restart') {
  if (relay.getState() !== 'connected' || syncRestartBusy) return;
  const sent = relay.syncRestartRig(action);
  if (!sent) return;
  syncRestartBusy = true;
  syncRestartText = action === 'reboot'
    ? 'Starting smart sync reboot (subordinates first, master last)...'
    : 'Starting smart sync restart (subordinates first, master last)...';
  syncRestartTone = 'warn';
  syncCamerasUi();
}

function handleSyncRestartStatus(msg) {
  if (!msg || typeof msg !== 'object') return;
  const st = String(msg.state || '');
  if (msg.roles && typeof msg.roles === 'object') {
    for (const [k, v] of Object.entries(msg.roles)) {
      const sid = Number(k);
      if (Number.isFinite(sid) && typeof v === 'string' && v) {
        sensorSyncRoles.set(sid, v);
      }
    }
  }
  if (st === 'restarting_subs' || st === 'arming_subs' || st === 'restarting_master' || st === 'busy') {
    syncRestartBusy = true;
    syncRestartText = msg.message || 'Sync restart in progress...';
    syncRestartTone = 'warn';
  } else if (st === 'done') {
    syncRestartBusy = false;
    syncRestartText = msg.message || 'Sync restart complete.';
    syncRestartTone = msg.locked ? 'ok' : 'warn';
  } else if (st === 'error') {
    syncRestartBusy = false;
    syncRestartText = msg.message || 'Sync restart failed.';
    syncRestartTone = 'warn';
  }
  syncCamerasUi();
}

function setAdminEntry(sid, entry) {
  const prev = adminState.get(sid);
  if (prev && prev.timer) window.clearTimeout(prev.timer);
  adminState.set(sid, { ...entry, timer: entry.timer || null });
}

// --- Background + arrival-driven environment capture -----------------------
function cancelBgCountdown() {
  if (bgCountdownTimer !== null) {
    window.clearTimeout(bgCountdownTimer);
    bgCountdownTimer = null;
  }
  bgCountdownSec = 0;
}

function clearBgAckHintTimer() {
  if (bgAckHintTimer !== null) {
    window.clearTimeout(bgAckHintTimer);
    bgAckHintTimer = null;
  }
}

function cancelEnvCapture() {
  if (envMinTimer !== null) {
    window.clearTimeout(envMinTimer);
    envMinTimer = null;
  }
  if (envTimeoutTimer !== null) {
    window.clearTimeout(envTimeoutTimer);
    envTimeoutTimer = null;
  }
  envCapture = null;
  envExpected = null;
}

function handleCaptureBgClick() {
  if (bgCountdownSec > 0) {
    cancelBgCountdown();
    bgOverrideText = 'Background capture cancelled.';
    syncBackgroundUi();
    return;
  }
  if (relay.getState() !== 'connected') return;

  bgOverrideText = '';
  envStatusOverride = '';
  envStatusTone = '';
  bgCountdownSec = BG_GRACE_SECONDS;
  const bgDeadlineMs = performance.now() + BG_GRACE_SECONDS * 1000;
  syncBackgroundUi();

  const tick = () => {
    const remMs = bgDeadlineMs - performance.now();
    bgCountdownSec = remMs > 50 ? Math.ceil(remMs / 1000) : 0;
    if (bgCountdownSec > 0) {
      syncBackgroundUi();
      bgCountdownTimer = window.setTimeout(tick, Math.min(1000, Math.max(50, remMs - (bgCountdownSec - 1) * 1000)));
      return;
    }
    bgCountdownTimer = null;
    if (relay.getState() !== 'connected') {
      bgOverrideText = 'Disconnected before capture started.';
      syncBackgroundUi();
      return;
    }
    bgAcked.clear();
    bgRequested = true;
    bgCapturing = true;
    bgAckTimedOut = false;
    bgOverrideText = '';
    clearBgAckHintTimer();
    bgAckHintTimer = window.setTimeout(() => {
      bgAckHintTimer = null;
      if (bgCapturing && bgAcked.size === 0) {
        bgAckTimedOut = true;
        syncBackgroundUi();
      }
    }, BG_ACK_HINT_MS);

    relay.captureBg(BG_CAPTURE_FRAMES);
    beginEnvironmentCapture();
    syncBackgroundUi();
    syncCamerasUi();
  };

  bgCountdownTimer = window.setTimeout(tick, 1000);
}

function clearBackground() {
  cancelBgCountdown();
  clearBgAckHintTimer();
  cancelEnvCapture();
  bgAcked.clear();
  bgRequested = false;
  bgCapturing = false;
  bgAckTimedOut = false;
  bgOverrideText = '';
  envStatusOverride = '';
  envStatusTone = '';
  if (relay.getState() === 'connected') {
    relay.clearBg();
  }
  if (engine) engine.clearEnvironment();
  syncBackgroundUi();
  syncCamerasUi();
}

function beginEnvironmentCapture() {
  cancelEnvCapture();
  envCapture = new Map();
  envExpected = new Set(seenLiveSensors);
  envCaptureStartMs = performance.now();

  envMinTimer = window.setTimeout(() => {
    envMinTimer = null;
    maybeFinalizeEnvCapture();
  }, ENV_CAPTURE_MIN_MS);

  envTimeoutTimer = window.setTimeout(() => {
    envTimeoutTimer = null;
    finalizeEnvironmentCapture(true);
  }, ENV_CAPTURE_TIMEOUT_MS);

  reportEnvCaptureProgress();
}

function collectEnvFrame(sid, arrayBuffer, header) {
  if (!envCapture) return;
  const alreadyHas = envCapture.has(sid);
  // Once a fast node acks bg_captured, keep its last pre-subtraction raw frame
  // so an empty subtracted frame cannot overwrite the frozen room plate.
  if (alreadyHas && (bgAcked.has(sid) || (header && header.count === 0))) {
    return;
  }
  envExpected.add(sid);
  envCapture.set(sid, arrayBuffer);
  if (!alreadyHas && !maybeFinalizeEnvCapture()) {
    reportEnvCaptureProgress();
  }
}

function maybeFinalizeEnvCapture() {
  if (!envCapture || !envExpected || envExpected.size === 0) return false;
  if (performance.now() - envCaptureStartMs < ENV_CAPTURE_MIN_MS) return false;
  for (const sid of envExpected) {
    if (!envCapture.has(sid)) return false;
  }
  finalizeEnvironmentCapture(false);
  return true;
}

function reportEnvCaptureProgress() {
  if (!envCapture || !envExpected) return;
  if (envExpected.size === 0) {
    envStatusOverride = 'Freezing env plate: waiting for frames...';
    envStatusTone = '';
  } else {
    const waiting = Array.from(envExpected)
      .filter((id) => !envCapture.has(id))
      .sort((a, b) => a - b);
    envStatusOverride =
      `Freezing env plate: ${envCapture.size}/${envExpected.size} cameras` +
      (waiting.length ? ` (waiting for ${waiting.map((id) => `K${id}`).join(', ')})` : '');
    envStatusTone = '';
  }
  syncBackgroundUi();
}

function finalizeEnvironmentCapture(timedOut = false) {
  const captured = envCapture;
  const expected = envExpected || new Set();
  cancelEnvCapture();

  if (!captured || captured.size === 0) {
    envStatusOverride = timedOut
      ? `Env plate timed out after ${ENV_CAPTURE_TIMEOUT_MS / 1000}s with no frames.`
      : 'No frames captured for env plate.';
    envStatusTone = 'warn';
    syncBackgroundUi();
    return;
  }

  const missing = Array.from(expected)
    .filter((id) => !captured.has(id))
    .sort((a, b) => a - b);

  const rigMap = engine ? engine.getLiveRigPoses() : null;
  const entries = [];
  for (const [sid, buf] of captured.entries()) {
    const frame = parseFrame(buf, 0, undefined, { copy: true });
    if (!frame || frame.count === 0) continue;
    const calib = sensorCalibs.get(sid) || (engine ? engine.getLiveSensorCalib(sid) : null);
    if (frame.kind === 'depth' && calib) {
      ensureCalibXyTable(calib);
    }
    const rigAtCapture =
      (engine ? engine.getLiveSensorDisplayRig(sid) : null) ||
      (rigMap instanceof Map ? rigMap.get(sid) : null) ||
      (calib && calib.rig) ||
      null;
    entries.push({ sensorId: sid, frame, calib, rigAtCapture });
  }

  if (entries.length === 0) {
    envStatusOverride = 'No points captured for env plate.';
    envStatusTone = 'warn';
    syncBackgroundUi();
    return;
  }

  if (engine) {
    engine.setEnvironmentSnapshots(entries);
  }
  const info = engine
    ? engine.getEnvironmentInfo()
    : { hasContent: true, hasMesh: false, pointCount: 0 };
  if (missing.length > 0) {
    envStatusOverride =
      `Env plate: ${formatPointsShort(info.pointCount)} pts ` +
      `(missing ${missing.map((id) => `K${id}`).join(', ')})`;
    envStatusTone = 'warn';
  } else {
    envStatusOverride = '';
    envStatusTone = '';
  }
  syncBackgroundUi();
}

// --- Calibration & floor detection -----------------------------------------
function getCalibratedSensorIds() {
  const sensors = lastRigPoses && lastRigPoses.sensors;
  if (!sensors || typeof sensors !== 'object') return [];
  return Object.keys(sensors)
    .map(Number)
    .filter(Number.isFinite)
    .sort((a, b) => a - b);
}

function getEffectiveLockedSensors() {
  const calibSet = new Set(getCalibratedSensorIds());
  return Array.from(lockedCalibSensors)
    .filter((sid) => calibSet.has(sid))
    .sort((a, b) => a - b);
}

function syncCalibLocksUi() {
  const isLive = state.source === 'live';
  const calibIds = getCalibratedSensorIds();
  const calibSet = new Set(calibIds);
  for (const sid of Array.from(lockedCalibSensors)) {
    if (!calibSet.has(sid)) lockedCalibSensors.delete(sid);
  }
  const idSet = new Set(getKnownLiveSensorIds());
  for (const sid of calibIds) idSet.add(sid);
  const sortedIds = Array.from(idSet)
    .filter(Number.isFinite)
    .sort((a, b) => a - b);
  const sensors = sortedIds.map((sid) => ({
    sensorId: sid,
    label: getSensorLabel(sid),
    hex: getSensorHex(sid),
  }));
  drawer.setCalibLocks({
    isLive,
    sensors,
    lockedIds: getEffectiveLockedSensors(),
    calibratedIds: calibIds,
    disabled: !isLive || connState !== 'connected' || calibCollecting,
  });
}

function toggleCalibLock(sid) {
  const id = Number(sid);
  if (!Number.isFinite(id) || calibCollecting) return;
  const calibIds = getCalibratedSensorIds();
  if (!calibIds.includes(id)) return;
  if (lockedCalibSensors.has(id)) {
    lockedCalibSensors.delete(id);
  } else {
    const idSet = new Set(getKnownLiveSensorIds());
    for (const cId of calibIds) idSet.add(cId);
    const nextLockedCount = getEffectiveLockedSensors().length + 1;
    if (nextLockedCount >= idSet.size) {
      drawer.setCalibDisplay({
        text: 'Keep at least 1 camera unlocked so alignment has a target to solve.',
        tone: 'warn',
        rows: rigCalibrated && lastRigPoses
          ? buildResidualRows(lastRigPoses.sensors, lastRigPoses.ref ?? null, [], [], getEffectiveLockedSensors())
          : [],
      });
      return;
    }
    lockedCalibSensors.add(id);
  }
  syncCalibLocksUi();
  renderRigPosesDisplay();
}

function startRoughAlign() {
  if (relay.getState() !== 'connected') {
    drawer.setCalibDisplay({ text: 'Not connected to relay.', tone: 'warn' });
    return;
  }
  const lockedIds = getEffectiveLockedSensors();
  const knownIds = getKnownLiveSensorIds();
  const unlockedIds = knownIds.filter((sid) => !lockedIds.includes(sid));
  if (lockedIds.length > 0 && unlockedIds.length === 0) {
    drawer.setCalibDisplay({
      text: 'Unlock at least 1 camera to run Rough Align.',
      tone: 'warn',
    });
    return;
  }
  const extra = lockedIds.length > 0 ? { locked_sensors: lockedIds } : {};
  relay.calibrateRough(ROUGH_ALIGN_SECONDS, extra);
  const note = lockedIds.length > 0
    ? `Rough align (${unlockedIds.map((s) => `K${s}`).join(', ')} -> locked ${lockedIds.map((s) => `K${s}`).join(', ')}, ${ROUGH_ALIGN_SECONDS}s): walk where an unlocked camera and a locked camera both see you.`
    : `Rough align started (${ROUGH_ALIGN_SECONDS}s): have one person walk a slow L visible to every camera.`;
  drawer.setCalibDisplay({ text: note, rows: [] });
}

function startFineAlign(radiusM) {
  if (relay.getState() !== 'connected') {
    drawer.setCalibDisplay({ text: 'Not connected to relay.', tone: 'warn' });
    return;
  }
  if (!isBgSubtracted()) {
    drawer.setCalibDisplay({
      text: 'Capture Background first (empty scene). Fine Align detects the ball in the subtracted foreground.',
      tone: 'warn',
    });
    return;
  }
  const lockedIds = getEffectiveLockedSensors();
  const knownIds = getKnownLiveSensorIds();
  const unlockedIds = knownIds.filter((sid) => !lockedIds.includes(sid));
  if (lockedIds.length > 0 && unlockedIds.length === 0) {
    drawer.setCalibDisplay({
      text: 'Unlock at least 1 camera to run Fine Align.',
      tone: 'warn',
    });
    return;
  }
  const r = Number.isFinite(radiusM) && radiusM > 0 ? radiusM : 0.1;
  const extra = { mode: 'stationary' };
  if (lockedIds.length > 0) extra.locked_sensors = lockedIds;
  relay.calibrateFine(FINE_ALIGN_SECONDS, r, extra);
  const count = knownIds.length;
  const note = count < 2
    ? `Fine align started (r=${(r * 100).toFixed(1)} cm). Only ${count} camera active; 2 or more are needed to solve.`
    : lockedIds.length > 0
      ? `Fine align (${unlockedIds.map((s) => `K${s}`).join(', ')} -> locked ${lockedIds.map((s) => `K${s}`).join(', ')}, ${FINE_ALIGN_SECONDS}s): hold the ball still where ${unlockedIds.map((s) => `K${s}`).join('/')} and at least one locked camera see it.`
      : `Fine align started (${FINE_ALIGN_SECONDS}s, r=${(r * 100).toFixed(1)} cm): hold the ball still at each spot until visible cameras show Captured.`;
  drawer.setCalibDisplay({ text: note, tone: count < 2 ? 'warn' : '', rows: [] });
}

function resetAlignment() {
  if (relay.getState() !== 'connected') {
    drawer.setCalibDisplay({ text: 'Not connected to relay.', tone: 'warn' });
    return;
  }
  relay.clearRigCalib();
  calibCollecting = false;
  lockedCalibSensors.clear();
  awaitingFloorSnapFrame = false;
  cancelPickFloor({ quiet: true });
  if (engine) {
    engine.setCalibBalls(null, drawer.getBallRadiusMeters(), performance.now());
    engine.cancelXrAlign();
    engine.resetFloorSnap();
  }
  hasFloorSnap = false;
  drawer.setHasFloorSnap(false, state.source === 'live');
  drawer.setFloorStatus('');
  syncCalibLocksUi();
  drawer.setCalibDisplay({
    text: 'Clearing rig calibration...',
    rows: [],
    unsolvedNote: '',
  });
  syncXrUi();
}

function runLocalFloorSnap() {
  awaitingFloorSnapFrame = false;
  floorSnapSeenSensors.clear();
  if (!engine) return;
  const res = engine.detectAndSnapFloor();
  if (!res || !res.ok) {
    drawer.setFloorStatus(
      (res && res.message) || 'No floor plane found. Ensure the floor is visible.',
      'warn'
    );
    return;
  }
  hasFloorSnap = true;
  drawer.setHasFloorSnap(true, state.source === 'live');
  const parts = [];
  if (Number.isFinite(res.tiltDeg)) parts.push(`tilt ${res.tiltDeg.toFixed(1)}\u00b0`);
  if (Number.isFinite(res.shiftY)) parts.push(`shift ${res.shiftY.toFixed(2)} m`);
  const fallbackMsg = parts.length > 0 ? `Floor snapped (${parts.join(', ')}).` : 'Floor snapped to y = 0.';
  drawer.setFloorStatus(res.message || fallbackMsg, 'ok');
}

function detectFloorAndAlign() {
  if (state.source !== 'live' || !engine) return;
  const sensorCount = Math.max(activeSensors.length, seenLiveSensors.size);
  const envInfo = engine.getEnvironmentInfo();
  const hasEnv = Boolean(envInfo && envInfo.hasContent && envInfo.pointCount > 0);
  const bgSub = isBgSubtracted();

  if (bgSub && !hasEnv) {
    drawer.setFloorStatus('Clear background first so the floor is visible.', 'warn');
    return;
  }

  if (sensorCount >= 2 && rigTier !== 'fine') {
    if (!bgSub) {
      if (relay.getState() !== 'connected') {
        drawer.setFloorStatus('Not connected to relay for multi-camera floor leveling.', 'warn');
        return;
      }
      relay.calibrateFloor(3);
      drawer.setFloorStatus('Leveling each camera to its floor (3s)...');
      return;
    }
    // bgSub is active and hasEnv is true: skeleton/floor tiers already share a
    // coplanar frame and can snap directly on the frozen env plate; uncalibrated
    // or centroid-rough rigs need per-sensor live floor leveling.
    if (!rigCalibrated || rigTier === 'rough') {
      drawer.setFloorStatus(
        'Clear background first so the floor is visible for per-camera leveling.',
        'warn'
      );
      return;
    }
  }

  runLocalFloorSnap();
}

function resetFloorSnap() {
  if (!engine) return;
  awaitingFloorSnapFrame = false;
  engine.resetFloorSnap();
  hasFloorSnap = false;
  drawer.setHasFloorSnap(false, state.source === 'live');
  drawer.setFloorStatus('Floor snap cleared.');
}

function handleRotateSensor(sid, nextMode) {
  const sensorId = Number(sid);
  const parsed = parseRotationMode(nextMode);
  if (!Number.isFinite(sensorId) || parsed === null || state.source !== 'live') return;
  if (relay.getState() !== 'connected') {
    hud.showToast('Connect to the relay to change camera rotation.');
    return;
  }
  if (parsed === 'auto') {
    manualRotations.delete(sensorId);
  } else {
    manualRotations.set(sensorId, parsed);
  }
  const cached = sensorCalibs.get(sensorId);
  if (cached) {
    sensorCalibs.set(sensorId, {
      ...cached,
      rotationMode: parsed,
      ...(typeof parsed === 'number' ? { rotation: parsed } : {}),
    });
  }
  if (engine) {
    engine.setLiveSensorRotations(manualRotations);
  }
  renderFeeds(true);
  relay.setRotation(sensorId, parsed);
}

function isMultiCamFloorPick() {
  const sensorCount = Math.max(activeSensors.length, seenLiveSensors.size);
  return sensorCount >= 2 && rigTier !== 'fine';
}

function syncPickFloorUi(overrideText = '') {
  if (!pickFloorActive) {
    drawer.setPickFloorActive(false);
    feeds.setPickFloorState({ active: false });
    return;
  }
  const multi = isMultiCamFloorPick();
  const targetCount = Math.max(activeSensors.length, seenLiveSensors.size);
  const text = overrideText || (multi
    ? `Click the floor in each feed (${floorPicks.size}/${targetCount}).`
    : 'Click a visible patch of floor in a feed.');
  drawer.setPickFloorActive(true);
  feeds.setPickFloorState({
    active: true,
    text,
    showApply: multi,
    canApply: floorPicks.size > 0,
    picks: floorPicks,
  });
}

function cancelPickFloor({ quiet = false } = {}) {
  if (!pickFloorActive && floorPicks.size === 0) return;
  pickFloorActive = false;
  floorPicks.clear();
  syncPickFloorUi();
  renderFeeds(true);
  if (!quiet) {
    drawer.setFloorStatus('Floor pick cancelled.');
  }
}

function togglePickFloor() {
  if (pickFloorActive) {
    cancelPickFloor();
    return;
  }
  if (state.source !== 'live' || !engine) return;
  if (isBgSubtracted()) {
    const msg = 'Clear background first so the floor is visible in the feeds.';
    drawer.setFloorStatus(msg, 'warn');
    if (!drawer.isOpen()) hud.showToast(msg);
    return;
  }
  const multi = isMultiCamFloorPick();
  if (multi && relay.getState() !== 'connected') {
    drawer.setFloorStatus('Not connected to relay for multi-camera floor leveling.', 'warn');
    return;
  }
  pickFloorActive = true;
  floorPicks.clear();
  syncPickFloorUi();
  if (!feeds.isOpen()) {
    setFeedsOpen(true);
  } else {
    renderFeeds(true);
  }
  drawer.setFloorStatus(
    multi
      ? 'Click the floor in each camera feed, or click Apply after picking a subset.'
      : 'Click a visible patch of floor in the camera feed.'
  );
}

function applyPickFloor() {
  if (!pickFloorActive || floorPicks.size === 0) return;
  if (relay.getState() !== 'connected') {
    syncPickFloorUi('Not connected to relay. Reconnect and try again.');
    return;
  }
  const seeds = {};
  for (const [sid, p] of floorPicks.entries()) {
    seeds[String(sid)] = p.rawPt;
  }
  const count = floorPicks.size;
  cancelPickFloor({ quiet: true });
  relay.calibrateFloor(1.5, { seeds });
  const msg = `Leveling floor from ${count} picked ${count === 1 ? 'point' : 'points'}...`;
  drawer.setFloorStatus(msg);
  if (!drawer.isOpen()) hud.showToast(msg);
}

function handlePickFloorPoint(sid, pt) {
  if (!pickFloorActive || !engine || state.source !== 'live' || !pt) return;
  const sensorId = Number(sid);
  if (!Number.isFinite(sensorId)) return;
  const frame = engine.getLatestFrame(sensorId);
  const calib = sensorCalibs.get(sensorId) || engine.getLiveSensorCalib(sensorId);
  const displayRig = engine.getLiveSensorDisplayRig(sensorId);
  const rawPt = sampleFrameRawViewPoint(frame, calib, pt.nu, pt.nv, { displayRig });
  if (!rawPt) {
    syncPickFloorUi(`No depth at that spot on K${sensorId}. Click a visible floor patch.`);
    return;
  }

  if (!isMultiCamFloorPick()) {
    const res = engine.snapFloorAtSeed(sensorId, rawPt);
    if (!res || !res.ok) {
      const msg = (res && res.message) || 'No flat floor plane found at that spot. Try another spot.';
      syncPickFloorUi(msg);
      drawer.setFloorStatus(msg, 'warn');
      return;
    }
    cancelPickFloor({ quiet: true });
    hasFloorSnap = true;
    drawer.setHasFloorSnap(true, true);
    drawer.setFloorStatus(res.message, 'ok');
    if (!drawer.isOpen()) hud.showToast(res.message);
    return;
  }

  floorPicks.set(sensorId, { nu: pt.nu, nv: pt.nv, rawPt });
  const targetIds = activeSensors.map((s) => Number(s.sensorId)).filter(Number.isFinite);
  const allPicked = targetIds.length > 0 && targetIds.every((id) => floorPicks.has(id));
  if (allPicked) {
    applyPickFloor();
  } else {
    syncPickFloorUi();
    renderFeeds(true);
  }
}

function buildResidualRows(sensorsObj, refId = null, kept = [], unsolved = [], locked = []) {
  const keptSet = new Set((kept || []).map(Number));
  const unsolvedSet = new Set((unsolved || []).map(Number));
  const lockedSet = new Set((locked || []).map(Number));
  const ids = new Set();
  if (sensorsObj && typeof sensorsObj === 'object') {
    for (const k of Object.keys(sensorsObj)) ids.add(Number(k));
  }
  for (const id of keptSet) ids.add(id);
  for (const id of unsolvedSet) ids.add(id);
  for (const id of lockedSet) ids.add(id);

  return Array.from(ids)
    .filter(Number.isFinite)
    .sort((a, b) => a - b)
    .map((sid) => {
      const v = sensorsObj ? sensorsObj[String(sid)] : null;
      let text = '--';
      let kind = '';
      if (unsolvedSet.has(sid)) {
        text = 'Unsolved';
        kind = 'warn';
      } else if (lockedSet.has(sid)) {
        const mm = v && Number.isFinite(v.rms) && v.rms > 0 ? ` (${(v.rms * 1000).toFixed(1)} mm)` : '';
        text = `Locked anchor${mm}`;
        kind = 'captured';
      } else if (keptSet.has(sid)) {
        text = 'Kept prior';
        kind = 'warn';
      } else if (v && Number.isFinite(v.rms)) {
        const mm = `${(v.rms * 1000).toFixed(1)} mm`;
        const pairs = Number.isFinite(v.pairs) ? ` \u00b7 ${v.pairs} pairs` : '';
        text = `${mm}${pairs}`;
      } else if (refId !== null && Number(refId) === sid) {
        text = 'Reference';
      } else if (v) {
        text = 'Aligned';
      }
      return {
        sensorId: sid,
        label: getSensorLabel(sid),
        hex: getSensorHex(sid),
        text,
        kind,
      };
    });
}

function renderRigPosesDisplay() {
  if (state.source !== 'live' || calibCollecting) return;
  syncCalibLocksUi();
  if (!rigCalibrated || !lastRigPoses) {
    drawer.setCalibDisplay({
      text: 'No rig calibration active (raw camera frames).',
      rows: [],
      unsolvedNote: '',
    });
    return;
  }
  const tierLabel = drawer.formatTierLabel(rigTier);
  const rows = buildResidualRows(
    lastRigPoses.sensors,
    lastRigPoses.ref ?? null,
    [],
    [],
    getEffectiveLockedSensors()
  );
  drawer.setCalibDisplay({
    text: `Active: ${tierLabel} (${rows.length} ${rows.length === 1 ? 'camera' : 'cameras'}).`,
    tone: 'ok',
    rows,
    unsolvedNote: '',
  });
}

// --- Relay event handlers --------------------------------------------------
function handleRelayStateChange(next, info = {}) {
  connState = next;
  reconnectAttempt = info.attempt || 0;

  if (next === 'connected') {
    receivedInitialRelayState = false;
    lastRelayTextureEnabled = null;
    bgAcked.clear();
    relayConnectedSensors.clear();
    // Relay immediately replays record_status if a recording is active.
    if (recordStatus.state === 'recording') {
      recordStatus = { state: 'idle' };
    }
    syncTexture({ force: true });
    lastSentClientTier = '';
    syncClientTier({ force: true });
    void refreshAvatars();
    clearIrSyncTimer();
    irSyncTimer = window.setTimeout(() => {
      irSyncTimer = null;
      if (relay.getState() === 'connected' && !receivedInitialRelayState && userEnabledIr) {
        relay.setIr(true, irGamma);
      }
    }, IR_SYNC_FALLBACK_MS);
  } else {
    clearIrSyncTimer();
    if (next === 'disconnected' || next === 'reconnecting') {
      if (bgCountdownSec > 0) {
        cancelBgCountdown();
        bgOverrideText = 'Disconnected; capture cancelled.';
      }
      if (next === 'disconnected') {
        relayStats = null;
        lastSentClientTier = '';
        liveFusedSkelRing.length = 0;
        lastLiveRawFrameMs = 0;
        hasAppliedLiveAvatarPose = false;
        if (avatarFitState.fitting) {
          avatarFitState = { fitting: false, note: 'Disconnected while fitting avatar.', tone: 'warn' };
        }
      }
    }
  }

  syncHudMeta();
  syncRelayUi();
  syncCamerasUi();
  syncBackgroundUi();
  syncRecordUi();
  syncTakesUi();
  syncAvatarUi();
  syncTransport();
}

function handleRawFrame(sid, arrayBuffer, header) {
  lastLiveRawFrameMs = performance.now();
  if (envCapture) {
    collectEnvFrame(sid, arrayBuffer, header);
  }
}

function handleSensorCalib(msg) {
  const sid = Number(msg.sensor ?? msg.sensorId);
  if (!Number.isFinite(sid)) return;
  const prev = sensorCalibs.get(sid) || null;
  const norm = normalizeSensorCalib(msg, prev);
  if (!norm) return;
  rawSensorCalibs.set(sid, msg);
  const rawRotMode = msg.rotation_mode !== undefined ? msg.rotation_mode : msg.rotationMode;
  const parsedRotMode = parseRotationMode(rawRotMode);
  if (parsedRotMode === 'auto') {
    manualRotations.delete(sid);
  } else if (typeof parsedRotMode === 'number') {
    manualRotations.set(sid, parsedRotMode);
  }
  const gen = (calibBuildGen.get(sid) || 0) + 1;
  calibBuildGen.set(sid, gen);

  const commitCalib = (ready) => {
    const rigSensors = lastRigPoses && lastRigPoses.sensors ? lastRigPoses.sensors : null;
    const latestRig = rigSensors && rigSensors[String(sid)] ? rigSensors[String(sid)] : null;
    let finalCalib =
      latestRig && !ready.rig
        ? (normalizeSensorCalib({ ...ready, rig: latestRig }, ready) || ready)
        : ready;
    if (manualRotations.has(sid)) {
      const mRot = manualRotations.get(sid);
      if (finalCalib.rotationMode !== mRot || finalCalib.rotation !== mRot) {
        finalCalib = { ...finalCalib, rotationMode: mRot, rotation: mRot };
      }
    }
    sensorCalibs.set(sid, finalCalib);
    if (engine) {
      engine.setLiveSensorCalib(sid, finalCalib);
    }
    if (state.source === 'live') {
      syncIntrinsics();
      syncCamerasUi();
    }
  };

  if (norm.xyTable || !norm.depth) {
    ensureCalibXyTable(norm);
    commitCalib(norm);
    return;
  }

  getDecodeWorker()
    .buildXyTableFromDepthAsync(norm.depth)
    .then((xyTable) => {
      if (calibBuildGen.get(sid) !== gen) return;
      if (xyTable) {
        norm.xyTable = xyTable;
      } else {
        ensureCalibXyTable(norm);
      }
      commitCalib(norm);
    })
    .catch(() => {
      if (calibBuildGen.get(sid) !== gen) return;
      ensureCalibXyTable(norm);
      commitCalib(norm);
    });
}

function handleRigPoses(msg) {
  lastRigPoses = msg && typeof msg === 'object' ? msg : null;
  const sensors = (lastRigPoses && lastRigPoses.sensors) || {};
  rigCalibrated = Object.keys(sensors).length > 0;
  rigTier = rigCalibrated ? lastRigPoses.tier || null : null;

  // Keep cached SensorCalib.rig in sync without recomputing xyTable.
  for (const [sid, calib] of Array.from(sensorCalibs.entries())) {
    const pose = sensors[String(sid)] || null;
    const updated = normalizeSensorCalib({ ...calib, rig: pose }, calib);
    if (updated) sensorCalibs.set(sid, updated);
  }

  if (engine) {
    engine.setLiveRigPoses(msg);
  }
  if (state.source === 'live') {
    renderRigPosesDisplay();
    syncIntrinsics();
    syncBackgroundUi();
  }
}

function handleCalibStatus(msg) {
  if (!msg || typeof msg !== 'object') return;
  const tierLabel = drawer.formatTierLabel(msg.tier);
  const nowMs = performance.now();
  const radiusM = drawer.getBallRadiusMeters();

  if (msg.state === 'collecting') {
    if (msg.balls && typeof msg.balls === 'object' && engine) {
      engine.setCalibBalls(msg.balls, radiusM, nowMs);
    }
    const secs = Number.isFinite(msg.seconds_left) ? `${Math.max(0, Math.ceil(msg.seconds_left))}s left` : '';
    if (msg.tier === 'floor') {
      drawer.setFloorStatus(`${tierLabel}: collecting${secs ? ` (${secs})` : ''}...`);
      return;
    }

    calibCollecting = true;
    syncCalibLocksUi();
    const stationary = msg.mode === 'stationary' || msg.captures !== undefined;
    const balls = msg.balls || {};
    const centers = msg.centers || {};
    const joints = msg.joints || {};
    const lockedSet = new Set((Array.isArray(msg.locked) ? msg.locked : []).map(Number));

    const idSet = new Set(getKnownLiveSensorIds());
    for (const k of Object.keys(centers)) idSet.add(Number(k));
    for (const k of Object.keys(balls)) idSet.add(Number(k));
    for (const k of Object.keys(joints)) idSet.add(Number(k));
    for (const sid of lockedSet) idSet.add(sid);

    const rows = Array.from(idSet)
      .filter(Number.isFinite)
      .sort((a, b) => a - b)
      .map((sid) => {
        const key = String(sid);
        const b = balls[key];
        const cnt = centers[key];
        const jCnt = joints[key];
        const roleTag = lockedSet.has(sid) ? ' (anchor)' : '';
        if (msg.tier === 'fine' || b) {
          if (b && b.cap) {
            return {
              sensorId: sid,
              label: `${getSensorLabel(sid)}${roleTag}`,
              hex: getSensorHex(sid),
              text: 'Captured',
              kind: 'captured',
              dotState: 'captured',
            };
          }
          if (b && b.mismatch) {
            return {
              sensorId: sid,
              label: `${getSensorLabel(sid)}${roleTag}`,
              hex: getSensorHex(sid),
              text: 'Mismatch (adjust)',
              kind: 'warn',
              dotState: 'error',
            };
          }
          if (b && b.still) {
            const rms = Number.isFinite(b.rms) ? ` ${(b.rms * 1000).toFixed(1)} mm` : '';
            return {
              sensorId: sid,
              label: `${getSensorLabel(sid)}${roleTag}`,
              hex: getSensorHex(sid),
              text: `Still${rms}`,
              kind: 'still',
              dotState: 'still',
            };
          }
          if (b) {
            const rms = Number.isFinite(b.rms) ? ` ${(b.rms * 1000).toFixed(1)} mm` : '';
            return {
              sensorId: sid,
              label: `${getSensorLabel(sid)}${roleTag}`,
              hex: getSensorHex(sid),
              text: `Locked${rms}`,
              kind: 'locked',
              dotState: 'locked',
            };
          }
          return {
            sensorId: sid,
            label: `${getSensorLabel(sid)}${roleTag}`,
            hex: getSensorHex(sid),
            text: 'Searching',
            kind: '',
            dotState: 'searching',
          };
        }
        const parts = [`${Number.isFinite(cnt) ? cnt : 0} samples`];
        if (Number.isFinite(jCnt) && jCnt > 0) parts.push(`${jCnt} joints`);
        return {
          sensorId: sid,
          label: `${getSensorLabel(sid)}${roleTag}`,
          hex: getSensorHex(sid),
          text: parts.join(' \u00b7 '),
          kind: '',
        };
      });

    let headline = `${tierLabel}: collecting`;
    if (stationary) {
      const cap = msg.captures || 0;
      const target = msg.target_captures ? `/${msg.target_captures}` : '';
      headline = `${tierLabel}: ${cap}${target} captured`;
      if (secs) headline += ` \u00b7 ${secs}`;
      if (msg.capturing) {
        if (lockedSet.size > 0) {
          const unlockedWaiting = rows.filter((r) => !lockedSet.has(r.sensorId) && r.kind !== 'captured');
          if (unlockedWaiting.length === 0) {
            headline += '. Target captured - move to a new spot.';
          } else {
            headline += `. Hold still for ${unlockedWaiting.map((r) => getSensorLabel(r.sensorId)).join(', ')}, or move.`;
          }
        } else {
          const capCount = rows.filter((r) => r.kind === 'captured').length;
          const waiting = rows.filter((r) => r.kind !== 'captured').map((r) => r.label);
          if (waiting.length === 0 && rows.length >= 2) {
            headline += '. All cameras captured - move to a new spot.';
          } else if (waiting.length > 0 && capCount >= 2) {
            headline += `. ${capCount}/${rows.length} captured (hold still for ${waiting.join(', ')}, or move).`;
          } else {
            headline += '. Move to a new spot.';
          }
        }
      } else {
        const mismatched = rows.filter((r) => r.kind === 'warn').map((r) => getSensorLabel(r.sensorId));
        if (mismatched.length > 0) {
          headline += `. ${mismatched.join(', ')} mismatch - hold ball clear & steady.`;
        }
      }
    } else if (secs) {
      headline += ` \u00b7 ${secs}`;
    }

    drawer.setCalibDisplay({ text: headline, rows, unsolvedNote: '' });
    return;
  }

  if (msg.state === 'done') {
    if (engine) engine.setCalibBalls(null, radiusM, nowMs);
    if (msg.tier === 'floor') {
      if (Number.isFinite(msg.floor_y)) {
        awaitingFloorSnapFrame = false;
        floorSnapSeenSensors.clear();
        if (engine) engine.resetFloorSnap();
        hasFloorSnap = false;
        drawer.setHasFloorSnap(false, state.source === 'live');
        const unsolved = Array.isArray(msg.unsolved) ? msg.unsolved : [];
        const yLabel = Math.abs(msg.floor_y) < 1e-3 ? '0' : msg.floor_y.toFixed(2);
        const text = unsolved.length > 0
          ? `Floor leveled to y = ${yLabel} (unsolved: ${unsolved.map((s) => `K${s}`).join(', ')}).`
          : `Floor leveled to y = ${yLabel}.`;
        drawer.setFloorStatus(text, unsolved.length > 0 ? 'warn' : 'ok');
        if (!drawer.isOpen()) hud.showToast(text);
        return;
      }
      drawer.setFloorStatus('Per-camera floor level done. Snapping to y = 0...');
      awaitingFloorSnapFrame = true;
      floorSnapMinMs = nowMs + FLOOR_SNAP_MIN_MS;
      floorSnapMaxMs = nowMs + FLOOR_SNAP_MAX_MS;
      floorSnapSeenSensors.clear();
      return;
    }
    calibCollecting = false;
    syncCalibLocksUi();
    if (Number.isFinite(msg.floor_y)) {
      awaitingFloorSnapFrame = false;
      floorSnapSeenSensors.clear();
      if (engine) engine.resetFloorSnap();
      hasFloorSnap = false;
      drawer.setHasFloorSnap(false, state.source === 'live');
    }
    const kept = Array.isArray(msg.kept) ? msg.kept : [];
    const locked = Array.isArray(msg.locked) ? msg.locked : [];
    const unsolved = Array.isArray(msg.unsolved) ? msg.unsolved : [];
    const rows = buildResidualRows(msg.sensors || {}, msg.ref ?? null, kept, unsolved, locked);
    const notes = [];
    if (locked.length > 0) {
      notes.push(`Kept locked: ${locked.map((s) => `K${s}`).join(', ')}.`);
    }
    if (kept.length > 0) {
      notes.push(`Kept prior alignment for ${kept.map((s) => `K${s}`).join(', ')}.`);
    }
    if (unsolved.length > 0) {
      notes.push(`Unsolved: ${unsolved.map((s) => `K${s}`).join(', ')}.`);
    }
    drawer.setCalibDisplay({
      text: `${tierLabel} complete.`,
      tone: 'ok',
      rows,
      unsolvedNote: notes.join(' '),
    });
    return;
  }

  if (msg.state === 'failed') {
    if (engine) engine.setCalibBalls(null, radiusM, nowMs);
    const text = `${tierLabel} failed${msg.reason ? `: ${msg.reason}` : '.'}`;
    if (msg.tier === 'floor') {
      awaitingFloorSnapFrame = false;
      drawer.setFloorStatus(text, 'error');
      if (!drawer.isOpen()) hud.showToast(text, 4000);
    } else {
      calibCollecting = false;
      syncCalibLocksUi();
      drawer.setCalibDisplay({ text, tone: 'error', rows: [] });
    }
    return;
  }

  if (msg.state === 'cancelled') {
    if (engine) engine.setCalibBalls(null, radiusM, nowMs);
    calibCollecting = false;
    syncCalibLocksUi();
    awaitingFloorSnapFrame = false;
    if (msg.tier === 'floor') {
      drawer.setFloorStatus('Floor leveling cancelled.');
    } else {
      drawer.setCalibDisplay({ text: `${tierLabel} cancelled.`, rows: [] });
    }
    return;
  }

  if (msg.state === 'busy') {
    const text = 'A calibration run is already in progress.';
    if (msg.tier === 'floor') drawer.setFloorStatus(text, 'warn');
    else drawer.setCalibDisplay({ text, tone: 'warn' });
  }
}

function handleSkeleton(msg) {
  if (!engine || !msg) return;
  const key = msg.sensor === 'fused' ? 'fused' : Number(msg.sensor);
  if (key !== 'fused' && !Number.isFinite(key)) return;
  const now = performance.now();
  const joints = msg.joints && typeof msg.joints === 'object' ? msg.joints : {};
  engine.updateLiveSkeleton(key, joints, now);
  if (key === 'fused' && Object.keys(joints).length > 0) {
    liveFusedSkelRing.push({ t: now, joints });
    if (liveFusedSkelRing.length > LIVE_SKEL_RING_MAX) {
      liveFusedSkelRing.shift();
    }
    if (
      state.source === 'live' &&
      !(state.timeFreeze && hasAppliedLiveAvatarPose) &&
      (!hasAppliedLiveAvatarPose || now - lastLiveRawFrameMs > LIVE_SKEL_DIRECT_SILENCE_MS)
    ) {
      engine.setAvatarPose(joints);
      hasAppliedLiveAvatarPose = true;
    }
    if (state.source === 'live' && avatarGuide.isActive()) {
      avatarGuide.update(joints, now);
    }
  }
}

function handleRecordStatus(msg) {
  if (!msg || typeof msg !== 'object') return;
  if (msg.state === 'recording') {
    recordStatus = { ...msg };
    recordNote = '';
    recordNoteTone = '';
  } else if (msg.state === 'saved') {
    recordStatus = { state: 'idle' };
    const rec = msg.recording || {};
    const name = rec.name || rec.id || 'take';
    const dur = Number.isFinite(rec.duration) ? `${rec.duration.toFixed(1)}s` : '0.0s';
    recordNote = `Saved ${name} (${dur} \u00b7 ${formatBytesMb(rec.bytes || 0)}).`;
    recordNoteTone = 'ok';
    drawer.clearTakeName();
    if (avatarGuide.isWaitingForSavedTake() && rec.id) {
      avatarGuide.markFitting();
      handleFitAvatar(String(rec.id));
    } else if (!drawer.isOpen()) {
      hud.showToast(`Saved ${name}`);
    }
  } else {
    recordStatus = { state: 'idle' };
    if (recordNote === 'Starting recording...' || recordNote === 'Stopping recording...') {
      recordNote = '';
      recordNoteTone = '';
    }
  }
  syncRecordUi();
  syncTransport();
}

function handleRecordings(msg) {
  recordings = Array.isArray(msg) ? msg : Array.isArray(msg?.items) ? msg.items : [];
  takesEmptyText = 'No recordings yet.';
  syncTakesUi();
}

function handleNodeStatus(msg) {
  if (!msg || typeof msg !== 'object') return;
  const sid = Number(msg.sensor);
  if (!Number.isFinite(sid)) return;

  if (msg.event === 'bg_captured') {
    bgAcked.add(sid);
    bgRequested = true;
    bgOverrideText = '';
    const known = getKnownLiveSensorIds();
    if (known.length > 0 && known.every((id) => bgAcked.has(id))) {
      bgCapturing = false;
      bgAckTimedOut = false;
      clearBgAckHintTimer();
    }
    syncBackgroundUi();
    syncCamerasUi();
  } else if (msg.event === 'restarting' || msg.event === 'rebooting') {
    const isReboot = msg.event === 'rebooting';
    setAdminEntry(sid, {
      phase: 'sent',
      label: isReboot ? 'Rebooting...' : 'Restarting...',
      detail: isReboot
        ? 'Node rebooting; pulls latest code, back in ~1-2 min.'
        : 'Node restarting; pulls latest code, back in ~10-20 s.',
      tone: 'warn',
      expand: true,
    });
    syncCamerasUi();
  } else if (msg.event === 'sync_master' || msg.event === 'sync_sub' || msg.event === 'sync_standalone') {
    sensorSyncRoles.set(sid, msg.event.slice(5));
    syncCamerasUi();
  } else if (msg.event === 'connected') {
    relayConnectedSensors.add(sid);
    syncCamerasUi();
    syncBackgroundUi();
  } else if (msg.event === 'disconnected') {
    relayConnectedSensors.delete(sid);
    seenLiveSensors.delete(sid);
    sensorSyncRoles.delete(sid);
    sensorTransports.delete(sid);
    const adm = adminState.get(sid);
    if (adm && adm.phase === 'sent') {
      adm.phase = 'down';
    } else if (!adm) {
      bgAcked.delete(sid);
    }
    if (engine) engine.removeLiveSensor(sid);
    syncCamerasUi();
    syncBackgroundUi();
  }
}

function handleRelayStateMsg(msg) {
  if (!msg || typeof msg !== 'object') return;
  const isInitial = !receivedInitialRelayState;
  receivedInitialRelayState = true;
  clearIrSyncTimer();

  if (typeof msg.wire === 'string' && msg.wire) {
    relayWire = msg.wire;
  }
  if (Array.isArray(msg.sensors)) {
    relayConnectedSensors.clear();
    for (const s of msg.sensors) {
      const sid = Number(s);
      if (Number.isFinite(sid)) relayConnectedSensors.add(sid);
    }
  }
  if (msg.sync_roles && typeof msg.sync_roles === 'object') {
    sensorSyncRoles.clear();
    for (const [k, v] of Object.entries(msg.sync_roles)) {
      const sid = Number(k);
      if (Number.isFinite(sid) && typeof v === 'string' && v) {
        sensorSyncRoles.set(sid, v);
      }
    }
  }
  if (msg.node_transports && typeof msg.node_transports === 'object') {
    sensorTransports.clear();
    for (const [k, v] of Object.entries(msg.node_transports)) {
      const sid = Number(k);
      if (Number.isFinite(sid) && typeof v === 'string' && v) {
        sensorTransports.set(sid, v);
      }
    }
  }
  if (typeof msg.sync_restart_active === 'boolean') {
    syncRestartBusy = msg.sync_restart_active;
  }

  const settings = msg.settings && typeof msg.settings === 'object' ? msg.settings : {};
  if (Number.isFinite(settings.bg_margin_mm)) liveSettings.bgMargin = settings.bg_margin_mm;
  if (Number.isFinite(settings.denoise)) liveSettings.denoise = settings.denoise;
  if (Number.isFinite(settings.erode_px)) liveSettings.erode = settings.erode_px;
  if (settings.enhance && typeof settings.enhance === 'object') {
    drawer.setPcDepthEnhance(Boolean(settings.enhance.enabled));
  }
  if ('avatar_id' in settings) {
    latchedLiveAvatarId = typeof settings.avatar_id === 'string' ? settings.avatar_id : '';
    if (
      latchedLiveAvatarId &&
      (isInitial || !selectedLiveAvatarId) &&
      liveAvatars.some((a) => String(a.id) === latchedLiveAvatarId) &&
      selectedLiveAvatarId !== latchedLiveAvatarId
    ) {
      selectedLiveAvatarId = latchedLiveAvatarId;
      if (state.source === 'live') {
        state = { ...state, avatarId: selectedLiveAvatarId };
        if (engine) engine.setState({ avatarId: selectedLiveAvatarId });
        void ensureActiveAvatarLoaded();
      }
    }
  }

  if (settings.camera && typeof settings.camera === 'object') {
    const prevCam = liveSettings.camera;
    const c = settings.camera;
    const nextCam = { ...prevCam };
    if (typeof c.depth_mode === 'string') nextCam.depth_mode = c.depth_mode;
    if (typeof c.align === 'string') nextCam.align = c.align;
    if (typeof c.color_resolution === 'string') nextCam.color_resolution = c.color_resolution;
    if (Number.isFinite(c.fps)) nextCam.fps = c.fps;
    const gridChanged =
      !isInitial &&
      (nextCam.depth_mode !== prevCam.depth_mode ||
        nextCam.align !== prevCam.align ||
        nextCam.color_resolution !== prevCam.color_resolution);
    liveSettings.camera = nextCam;
    if (gridChanged) {
      bgAcked.clear();
      bgRequested = false;
      bgCapturing = false;
    }
  }

  if (settings.texture && typeof settings.texture.enabled === 'boolean') {
    lastRelayTextureEnabled = settings.texture.enabled;
  }

  // Adopt latched IR without echoing back. On initial connect/reconnect, only
  // re-send setIr(true, gamma) if this user enabled IR and the relay does not
  // already report it enabled.
  const relayIr = settings.ir && typeof settings.ir === 'object' ? settings.ir : null;
  if (isInitial && userEnabledIr && !(relayIr && relayIr.enabled === true)) {
    relay.setIr(true, irGamma);
  } else if (relayIr && typeof relayIr.enabled === 'boolean') {
    if (Number.isFinite(relayIr.gamma)) {
      irGamma = clamp(relayIr.gamma, 0.2, 2.0);
    }
    const nextIr = relayIr.enabled;
    if (!isInitial) userEnabledIr = nextIr;
    if (state.irMode !== nextIr) {
      setState({ irMode: nextIr }, { fromUser: false, skipTextureSync: true });
    }
    if (nextIr && lastRelayTextureEnabled === true) {
      syncTexture({ force: true });
    }
  }

  if (settings.color_controls && typeof settings.color_controls === 'object') {
    feeds.setColorControls(settings.color_controls);
  }

  manualRotations.clear();
  if (settings.rotations && typeof settings.rotations === 'object') {
    for (const [k, v] of Object.entries(settings.rotations)) {
      const sid = Number(k);
      const mode = parseRotationMode(v);
      if (Number.isFinite(sid) && typeof mode === 'number') {
        manualRotations.set(sid, mode);
      }
    }
  }
  if (engine) {
    engine.setLiveSensorRotations(manualRotations);
  }

  drawer.setLiveSettings({ ...liveSettings, irGamma, irMode: state.irMode });
  syncHudMeta();
  syncRelayUi();
  syncCamerasUi();
  syncBackgroundUi();
  syncTransport();
}

let branchFallbackTimer = null;

function handleMotionBranch(msg) {
  if (!msg || typeof msg !== 'object' || !engine) return;
  if (branchFallbackTimer !== null) {
    window.clearTimeout(branchFallbackTimer);
    branchFallbackTimer = null;
  }
  if (msg.action === 'clear') {
    engine.clearParallelPaths();
    drawer.setParallelPathsStatus(0);
    return;
  }
  const branches = Array.isArray(msg.branches) ? msg.branches : [];
  const n = engine.forkParallelPaths({
    branches: branches.length > 0 ? branches : null,
    cloneCount: state.parallelCloneCount,
    blendStyle: state.parallelCloneStyle,
  });
  drawer.setParallelPathsStatus(n);
}

function triggerForkParallelPaths() {
  if (!engine) return;
  if (branchFallbackTimer !== null) {
    window.clearTimeout(branchFallbackTimer);
    branchFallbackTimer = null;
  }
  if (state.source === 'live' && relay.getState() === 'connected') {
    const sent = relay.spawnBranch({
      count: state.parallelCloneCount ?? 2,
      style: 'diverge',
      horizon_s: 4.0,
    });
    if (sent) {
      branchFallbackTimer = window.setTimeout(() => {
        branchFallbackTimer = null;
        if (!engine) return;
        const n = engine.forkParallelPaths({
          cloneCount: state.parallelCloneCount,
          blendStyle: state.parallelCloneStyle,
        });
        drawer.setParallelPathsStatus(n);
      }, 350);
      return;
    }
  }
  const n = engine.forkParallelPaths({
    cloneCount: state.parallelCloneCount,
    blendStyle: state.parallelCloneStyle,
  });
  drawer.setParallelPathsStatus(n);
  if (n > 0) {
    hud.showToast(`Forked ${n} parallel path${n === 1 ? '' : 's'}`, 1400);
  }
}

async function triggerAddEcho() {
  if (!engine) return;
  if (state.source === 'live' && Array.isArray(recordings) && recordings.length > 0) {
    // Prefer layering a saved CPV1/XYZ take as a true multi-self echo if available.
    const xyzTake = recordings.find((r) => {
      const fmts = Array.isArray(r.wire_formats) ? r.wire_formats : [];
      return fmts.includes('CPV1') || fmts.includes('CPV2');
    });
    if (xyzTake && relay.getState() === 'connected') {
      try {
        const buf = await relay.fetchRecording(xyzTake.id);
        const echoPlayer = new CprPlayer({ loop: true, speed: state.echoSpeed ?? 1.0 });
        if (echoPlayer.load(buf)) {
          const added = engine.addEcho({ player: echoPlayer, name: xyzTake.name || xyzTake.id });
          if (added) {
            drawer.setEchoStatus(engine.getEchoCount());
            return;
          }
        }
      } catch {
        // Fall through to live-captured volumetric echo below.
      }
    }
  }
  const added = engine.addEcho();
  const count = engine.getEchoCount();
  drawer.setEchoStatus(count, added ? '' : 'No active cloud to echo yet.');
  if (added) {
    hud.showToast(`Echo ${count} added`, 1400);
  }
}

function handleXrPose(msg) {
  if (!engine || !msg) return;
  engine.updateRemoteXrPose(msg.sid ?? -1, msg, performance.now());
}

function handleCmdError(msg) {
  const cmd = msg && typeof msg.cmd === 'string' ? msg.cmd : 'command';
  const detail = msg && msg.error ? ` (${msg.error})` : '';
  const text =
    `Relay rejected "${cmd}"${detail}. Update crypt-capture and restart preview_server if it is outdated.`;

  if (cmd === 'calibrate_floor') {
    awaitingFloorSnapFrame = false;
    drawer.setFloorStatus(text, 'error');
  } else if (
    cmd.startsWith('record_') ||
    cmd.endsWith('_recording') ||
    cmd === 'list_recordings'
  ) {
    recordNote = text;
    recordNoteTone = 'error';
    syncRecordUi();
  } else if (
    cmd === 'fit_avatar' ||
    cmd === 'list_avatars' ||
    cmd === 'select_avatar' ||
    cmd === 'delete_avatar' ||
    cmd === 'set_client_tier'
  ) {
    if (cmd === 'fit_avatar') {
      avatarFitState = { fitting: false, note: text, tone: 'error' };
      syncAvatarUi();
    } else if (cmd !== 'set_client_tier') {
      hud.showToast(text, 4000);
    }
  } else if (cmd.startsWith('calibrate_') || cmd === 'clear_rig_calib' || cmd === 'reload_rig_calib') {
    calibCollecting = false;
    drawer.setCalibDisplay({ text, tone: 'error' });
  } else {
    hud.showToast(text, 4000);
  }
}

function handleWatchdogTimeout(key, cmdObj) {
  const cmd = (cmdObj && cmdObj.cmd) || key;
  const text = `No response from relay for "${cmd}". Check that preview_server is updated and running.`;
  if (key === 'record' || key === 'recordings') {
    recordNote = text;
    recordNoteTone = 'warn';
    syncRecordUi();
  } else if (key === 'avatar_status' || key === 'avatars') {
    if (key === 'avatar_status') {
      avatarFitState = { fitting: false, note: text, tone: 'warn' };
      syncAvatarUi();
    }
  } else if (cmd === 'calibrate_floor') {
    drawer.setFloorStatus(text, 'warn');
  } else {
    drawer.setCalibDisplay({ text, tone: 'warn' });
  }
}

function handleRelayStats(rStats) {
  relayStats = rStats;

  // Track 0 -> >0 fps recovery after node_admin restart/reboot.
  if (adminState.size > 0) {
    for (const [sid, adm] of Array.from(adminState.entries())) {
      const s = rStats && rStats.sensors ? rStats.sensors[sid] : null;
      const fps = s ? s.fps : 0;
      if (adm.phase === 'sent' && fps <= 0) {
        adm.phase = 'down';
      } else if (adm.phase === 'down' && fps > 0) {
        const timer = window.setTimeout(() => {
          const cur = adminState.get(sid);
          if (cur && cur.phase === 'recovered') {
            adminState.delete(sid);
            syncCamerasUi();
          }
        }, ADMIN_RECOVERED_CLEAR_MS);
        setAdminEntry(sid, {
          phase: 'recovered',
          label: 'Back online',
          detail: 'Node is back online and streaming.',
          tone: 'ok',
          expand: false,
          timer,
        });
      }
    }
  }

  if (state.source === 'live') {
    syncHudMeta();
    syncRelayUi();
    syncCamerasUi();
  }
}

// --- Recording & CPR1 playback ---------------------------------------------
function toggleRecord(name = '') {
  if (relay.getState() !== 'connected') {
    recordNote = 'Connect to a relay to record.';
    recordNoteTone = 'warn';
    syncRecordUi();
    return;
  }
  if (recordStatus.state === 'recording') {
    if (relay.recordStop()) {
      recordNote = 'Stopping recording...';
      recordNoteTone = '';
      syncRecordUi();
    }
  } else {
    const trimmed = typeof name === 'string' ? name.trim() : '';
    if (relay.recordStart(trimmed || undefined)) {
      recordNote = 'Starting recording...';
      recordNoteTone = '';
      syncRecordUi();
    }
  }
}

async function refreshRecordings({ quiet = false } = {}) {
  if (relay.getState() === 'connected') {
    relay.listRecordings();
    return;
  }
  try {
    const items = await relay.fetchRecordings();
    recordings = items;
    takesEmptyText = 'No recordings yet.';
    syncTakesUi();
  } catch (err) {
    if (recordings.length === 0) {
      takesEmptyText = 'Connect to a relay to record or browse takes.';
      syncTakesUi();
    }
    if (!quiet) {
      recordNote = err instanceof Error ? err.message : 'Could not fetch recordings.';
      recordNoteTone = 'warn';
      syncRecordUi();
    }
  }
}

async function playRecording(item) {
  if (!item || !item.id || !engine) return;
  const seq = ++playbackLoadSeq;
  cancelPendingScrub();
  const displayName = item.name || item.id;

  if (state.source !== 'live') {
    await setSource('live', { connect: true, showOverlay: false });
    if (seq !== playbackLoadSeq) return;
  }

  loadingTakeId = item.id;
  activeTakeId = null;
  playbackBundleSeq = 0;
  playbackCommittedSeq = 0;
  playbackSkeletonFrames = null;
  pendingPlaybackBatch = [];
  lastPlaybackTimeSec = -1;
  player.stop();
  engine.clearPlayback();
  setState({ playbackParticlesEnabled: false });
  if (recordStatus.state !== 'recording') {
    recordNote = `Loading ${displayName}...`;
    recordNoteTone = '';
  }
  syncRecordUi();
  syncTakesUi();
  syncTransport();

  try {
    let meta = item;
    if (!item.calibrations || !item.seek_index) {
      try {
        const fetched = await relay.fetchRecordingMeta(item.id);
        if (fetched && typeof fetched === 'object') {
          meta = { ...item, ...fetched };
        }
      } catch {
        // Older relays may not expose /recordings/<id>/meta; continue with item.
      }
    }
    if (seq !== playbackLoadSeq) return;

    const decodeWorker = getDecodeWorker();
    const isCpr2Streaming = Boolean(
      meta &&
      meta.format === 'CPR2' &&
      Array.isArray(meta.seek_index) &&
      meta.seek_index.length > 0
    );

    player.setFallbackCalibs(sensorCalibs);
    let buffer = null;
    let pState;
    if (isCpr2Streaming) {
      pState = await player.loadStreaming(
        meta,
        (startByte, endByte) => relay.fetchRecordingRange(item.id, startByte, endByte),
        { decodeWorker },
      );
      if (seq !== playbackLoadSeq) return;
    } else {
      buffer = await relay.fetchRecording(item.id, (frac) => {
        if (seq !== playbackLoadSeq || recordStatus.state === 'recording') return;
        if (Number.isFinite(frac)) {
          recordNote = `Loading ${displayName} (${Math.round(frac * 100)}%)...`;
          recordNoteTone = '';
          syncRecordUi();
        }
      });
      if (seq !== playbackLoadSeq) return;
      pState = player.load(buffer, meta);
    }

    const calibMap = player.getAllCalibs();
    const lutJobs = [];
    for (const [sid, calib] of calibMap.entries()) {
      const liveCal = sensorCalibs.get(sid);
      if (liveCal && liveCal.key === calib.key && liveCal.xyTable && !calib.xyTable) {
        calib.xyTable = liveCal.xyTable;
      } else if (!calib.xyTable && calib.depth) {
        lutJobs.push(
          decodeWorker.buildXyTableFromDepthAsync(calib.depth).then((xyTable) => {
            if (xyTable) calib.xyTable = xyTable;
            else ensureCalibXyTable(calib);
          }),
        );
      } else {
        ensureCalibXyTable(calib);
      }
    }
    if (lutJobs.length > 0) {
      await Promise.all(lutJobs);
      if (seq !== playbackLoadSeq) return;
    }

    engine.clearPlayback();
    engine.setPlaybackCalibs(calibMap);
    engine.setPlaybackVisible(state.source === 'live');
    setState({ playbackParticlesEnabled: recordingParticleIds.has(item.id) });

    // Non-blocking fetch of the take's companion fused skeleton track (if recorded)
    // so playback LiveVolume uses the exact same bone-warped temporal TSDF & 4D memory as live.
    if (meta && meta.has_skeleton && typeof relay.fetchRecordingSkeleton === 'function') {
      void relay.fetchRecordingSkeleton(item.id)
        .then((skelDoc) => {
          if (seq !== playbackLoadSeq || !skelDoc) return;
          const rawFrames = Array.isArray(skelDoc.frames) ? skelDoc.frames : (Array.isArray(skelDoc) ? skelDoc : null);
          if (!rawFrames || rawFrames.length === 0) return;
          const cleaned = rawFrames
            .filter((e) => e && Number.isFinite(Number(e.t)) && e.joints && typeof e.joints === 'object')
            .map((e) => ({ t: Number(e.t), joints: e.joints }))
            .sort((a, b) => a.t - b.t);
          if (cleaned.length > 0) playbackSkeletonFrames = cleaned;
        })
        .catch(() => {});
    }

    // Auto-center and ground uncalibrated single-camera CPV1/CPV2 takes (no
    // rig_poses / calibrations) onto the studio floor so they appear front and
    // center instead of 2-3 m behind origin in raw camera coordinates.
    let startTimeSec = 0;
    const isUncalibratedTake = !isCpr2Streaming && !meta.rig_poses && !pState.hasCalib &&
      Array.isArray(pState.wireFormats) &&
      !pState.wireFormats.includes('CPV3') && !pState.wireFormats.includes('CPV4');
    const takeFrames = !isCpr2Streaming && player._take && Array.isArray(player._take.frames)
      ? player._take.frames
      : null;
    if (takeFrames && takeFrames.length > 0) {
      let bestEntry = null;
      let bestCount = 0;
      let firstActiveT = null;
      for (let i = 0; i < takeFrames.length; i++) {
        const entry = takeFrames[i];
        const cnt = entry.count || 0;
        if (firstActiveT === null && cnt >= 500) firstActiveT = entry.t;
        if (cnt > bestCount) {
          bestCount = cnt;
          bestEntry = entry;
        }
      }
      // Skip empty lead-in frames (<200 pts at t=0) so playback starts with the subject visible.
      if ((takeFrames[0].count || 0) < 200 && firstActiveT !== null && firstActiveT > 0.25) {
        startTimeSec = firstActiveT;
      }
      const bestFrame =
        isUncalibratedTake && bestEntry && bestCount >= 200
          ? parseFrame(buffer, bestEntry.offset, bestEntry.length, { copy: false })
          : null;
      if (bestFrame && bestFrame.kind === 'xyz' && bestFrame.count >= 200) {
        const xs = [];
        const ys = [];
        const zs = [];
        const stride = Math.max(1, Math.floor(bestFrame.count / 4000));
        for (let i = 0; i < bestFrame.count; i += stride) {
          const i3 = i * 3;
          const x = bestFrame.positions[i3];
          const y = bestFrame.positions[i3 + 1];
          const z = bestFrame.positions[i3 + 2];
          if (Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z)) {
            xs.push(x);
            ys.push(y);
            zs.push(z);
          }
        }
        if (xs.length >= 64) {
          xs.sort((a, b) => a - b);
          ys.sort((a, b) => a - b);
          zs.sort((a, b) => a - b);
          const cx = xs[Math.floor(xs.length * 0.5)];
          const floorY = ys[Math.floor(ys.length * 0.02)];
          const cz = zs[Math.floor(zs.length * 0.5)];
          if (Math.abs(cx) > 0.5 || Math.abs(cz) > 0.5 || floorY < -0.15 || floorY > 0.35) {
            engine.setPlaybackOffset(-cx, -floorY, -cz);
          }
        }
      }
    }

    // Solo Take by default hides the live subject while playing so the take is
    // immediately clear and silky-smooth; Overlay Live restores side-by-side mode.
    if (!overlayLiveDuringPlayback) {
      if (savedShowSubjectBeforeSolo === null) {
        savedShowSubjectBeforeSolo = state.showSubject;
      }
      if (state.showSubject) {
        setState({ showSubject: false });
      }
    }

    player.setLoop(playbackLoop);
    player.setSpeed(playbackSpeed);
    player.play({ fromStart: true });
    if (startTimeSec > 0) {
      player.seek(startTimeSec, handlePlaybackFrame);
    } else {
      player.update(0, handlePlaybackFrame);
    }

    loadingTakeId = null;
    activeTakeId = item.id;
    if (recordStatus.state !== 'recording') {
      if (pState.missingCalib) {
        recordNote = `Playing ${displayName}: missing depth calibration for one or more sensors.`;
        recordNoteTone = 'warn';
      } else if (isCpr2Streaming) {
        recordNote = `Streaming ${displayName} (CPR2, ${pState.totalGops || 0} GOPs).`;
        recordNoteTone = '';
      } else {
        recordNote = `Playing ${displayName}.`;
        recordNoteTone = '';
      }
    }
  } catch (err) {
    if (seq !== playbackLoadSeq) return;
    loadingTakeId = null;
    activeTakeId = null;
    player.unload();
    if (recordStatus.state !== 'recording') {
      recordNote = err instanceof Error ? err.message : `Failed to load ${displayName}.`;
      recordNoteTone = 'error';
    }
  }

  syncRecordUi();
  syncTakesUi();
  syncTransport();
}

function pausePlayback() {
  player.pause();
  syncTakesUi();
  syncTransport();
}

function resumePlayback() {
  const st = player.getState();
  if (!st.loaded) return;
  if (st.playing && st.paused) {
    player.resume();
  } else {
    player.play({ fromStart: st.time >= st.duration });
  }
  syncTakesUi();
  syncTransport();
}

function stopPlayback() {
  playbackLoadSeq++;
  playbackBundleSeq = 0;
  playbackCommittedSeq = 0;
  playbackSkeletonFrames = null;
  pendingPlaybackBatch = [];
  lastPlaybackTimeSec = -1;
  cancelPendingScrub();
  loadingTakeId = null;
  activeTakeId = null;
  player.unload();
  if (engine) {
    engine.clearPlayback();
    engine.setPlaybackVisible(false);
  }
  if (savedShowSubjectBeforeSolo !== null) {
    const restore = savedShowSubjectBeforeSolo;
    savedShowSubjectBeforeSolo = null;
    if (state.showSubject !== restore) {
      setState({ showSubject: restore });
    }
  }
  if (state.playbackParticlesEnabled) {
    setState({ playbackParticlesEnabled: false });
  }
  if (recordStatus.state !== 'recording' && recordNote.startsWith('Playing ')) {
    recordNote = '';
    recordNoteTone = '';
  }
  syncRecordUi();
  syncTakesUi();
  syncTransport();
}

function togglePlaybackLoop() {
  playbackLoop = !playbackLoop;
  player.setLoop(playbackLoop);
  syncRecordUi();
  syncTransport();
}

function toggleOverlayLiveDuringPlayback() {
  overlayLiveDuringPlayback = !overlayLiveDuringPlayback;
  if (activeTakeId) {
    if (overlayLiveDuringPlayback) {
      const restore = savedShowSubjectBeforeSolo !== null ? savedShowSubjectBeforeSolo : true;
      savedShowSubjectBeforeSolo = null;
      if (state.showSubject !== restore) {
        setState({ showSubject: restore });
      }
    } else {
      if (savedShowSubjectBeforeSolo === null) {
        savedShowSubjectBeforeSolo = state.showSubject;
      }
      if (state.showSubject) {
        setState({ showSubject: false });
      }
    }
  }
  syncRecordUi();
}

function setRecordingParticles(item, on) {
  if (!item || !item.id) return;
  if (on) recordingParticleIds.add(item.id);
  else recordingParticleIds.delete(item.id);
  if (activeTakeId === item.id) {
    setState({ playbackParticlesEnabled: Boolean(on) });
  }
  syncTakesUi();
}

function deleteRecording(item) {
  if (!item || !item.id || relay.getState() !== 'connected') return;
  if (activeTakeId === item.id || loadingTakeId === item.id) {
    stopPlayback();
  }
  recordingParticleIds.delete(item.id);
  relay.deleteRecording(item.id);
}

// --- Shared transport actions ----------------------------------------------
function handlePlayPause() {
  if (state.source === 'demo') {
    setState({ playing: !state.playing });
    return;
  }
  const st = player.getState();
  if (!st.loaded) return;
  if (st.playing && !st.paused) pausePlayback();
  else resumePlayback();
}

function handleStep(delta) {
  if (state.source === 'demo') {
    if (!engine) return;
    engine.stepFrame(delta);
    const es = engine.getState();
    if (es) state = { ...state, ...es };
    syncTransport();
    updateDemoAccuracy({ force: drawer.isOpen() && drawer.getTab() === 'rig' });
    renderFeeds(true);
    return;
  }
  if (player.getState().loaded) {
    player.step(delta, handlePlaybackFrame);
    syncTakesUi();
    syncTransport();
  }
}

function cycleSpeed() {
  const cur = state.source === 'demo' ? state.speed : playbackSpeed;
  const idx = PLAYBACK_SPEEDS.findIndex((s) => Math.abs(s - cur) < 0.01);
  const next = PLAYBACK_SPEEDS[(idx + 1) % PLAYBACK_SPEEDS.length];
  if (state.source === 'demo') {
    setState({ speed: next });
  } else {
    playbackSpeed = next;
    player.setSpeed(next);
    syncTransport();
  }
}

// --- WebXR -----------------------------------------------------------------
async function toggleVr() {
  if (!engine) return;
  try {
    if (engine.isXrPresenting()) {
      await engine.exitXr();
    } else {
      await engine.enterXr();
    }
  } catch (err) {
    hud.showError(err);
  }
}

// --- Exports ---------------------------------------------------------------
function exportPly() {
  try {
    if (state.source === 'demo' && dataset && typeof dataset.exportFusedPly === 'function') {
      const blob = dataset.exportFusedPly(state.depthMode, state.frameIndex, {
        unprojection: state.unprojection,
        noiseScale: state.noiseScale,
        flyingPixels: state.flyingPixels,
        activeCams: getDemoActiveCams(),
        colorMode: state.colorMode,
      });
      const tag = String(state.frameIndex || 0).padStart(2, '0');
      triggerBlobDownload(blob, `crypt_demo_f${tag}.ply`);
      return;
    }
    if (!engine) return;
    const sample = engine.sampleActiveCloud(300000);
    if (!sample || !(sample.count > 0)) {
      hud.showToast('No active points to export.');
      return;
    }
    const blob = exportPointsToPly(sample.positions, sample.rgb, sample.count, {
      binary: true,
      comment: 'Crypt Studio pointcloud (meters, Y-up)',
    });
    const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
    triggerBlobDownload(blob, `crypt_live_${stamp}.ply`);
  } catch (err) {
    hud.showError(err);
  }
}

function exportCalibrationJson() {
  if (state.source === 'demo') {
    const a = document.createElement('a');
    a.href = 'data/calibration.json';
    a.download = 'calibration.json';
    document.body.appendChild(a);
    a.click();
    a.remove();
    return;
  }
  const calibsObj = {};
  for (const [sid, raw] of Array.from(rawSensorCalibs.entries()).sort((a, b) => a[0] - b[0])) {
    calibsObj[String(sid)] = raw;
  }
  const payload = {
    exported_at: new Date().toISOString(),
    wire: getActiveWireFormat() || null,
    rig_poses: lastRigPoses,
    sensor_calib: calibsObj,
  };
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
  triggerBlobDownload(blob, 'crypt_calibration.json');
}

// --- Engine callbacks ------------------------------------------------------
function handleFrameChange(frameIndex) {
  if (!Number.isFinite(frameIndex)) return;
  state.frameIndex = frameIndex;
  if (engine) {
    const es = engine.getState();
    if (es && typeof es.playing === 'boolean') state.playing = es.playing;
  }
  if (state.source === 'demo') {
    syncTransport();
    updateDemoAccuracy({ force: false });
    renderFeeds(false);
  }
}

function handleEngineStats(stats) {
  if (!stats || typeof stats !== 'object') return;
  lastEngineStats = stats;

  drawer.setRenderFallback(stats.fallbackReason || '');
  if (typeof stats.hasFloorSnap === 'boolean' && stats.hasFloorSnap !== hasFloorSnap) {
    hasFloorSnap = stats.hasFloorSnap;
    drawer.setHasFloorSnap(hasFloorSnap, state.source === 'live');
  }
  if (typeof stats.floatFboSupported === 'boolean' && stats.floatFboSupported !== floatFboSupported) {
    floatFboSupported = stats.floatFboSupported;
    drawer.setParticleOptions(subjectParticleOpts, envParticleOpts, {
      supported: floatFboSupported,
    });
  }
  if ('preset' in stats && stats.preset !== activePreset) {
    activePreset = stats.preset || null;
    drawer.setActivePreset(activePreset);
  }
  syncHudMeta();
}

function handleSensorsChange(sensors) {
  activeSensors = Array.isArray(sensors) ? sensors.slice() : [];
  hud.setSensors(activeSensors);
  feeds.setSensors(activeSensors);
  syncCamerasUi();
  syncCameraPresets();
  syncHudMeta();
  if (state.source === 'live') {
    syncBackgroundUi();
    if (pickFloorActive) {
      const activeIds = new Set(activeSensors.map((s) => Number(s.sensorId)));
      for (const sid of Array.from(floorPicks.keys())) {
        if (!activeIds.has(sid)) floorPicks.delete(sid);
      }
      syncPickFloorUi();
    }
  }
}

// --- 3DGS Avatar orchestration --------------------------------------------
function getResolvedAvatarTier() {
  return resolveAvatarTier(state.avatarTier || 'auto', {
    isXr: xrPresenting,
    viewportW: typeof window !== 'undefined' ? window.innerWidth : 1280,
  });
}

function syncClientTier({ force = false } = {}) {
  if (state.source !== 'live' || relay.getState() !== 'connected') return;
  const tier = getResolvedAvatarTier();
  if (!force && tier === lastSentClientTier) return;
  if (relay.setClientTier(tier)) {
    lastSentClientTier = tier;
  }
}

function abortAvatarFetch() {
  avatarLoadSeq++;
  if (avatarAbortCtrl) {
    try {
      avatarAbortCtrl.abort();
    } catch {
      // Ignore abort errors.
    }
    avatarAbortCtrl = null;
  }
  avatarLoading = false;
  avatarLoadingKey = '';
}

function clearLoadedAvatar() {
  avatarLoadedKey = '';
  if (engine) engine.clearAvatar();
}

function formatAvatarStatus(isLive, tier) {
  const tierLabel = tier === 'standalone' ? 'Standalone' : 'High';
  if (avatarLoading) {
    return { text: `Loading ${tierLabel.toLowerCase()} avatar...`, tone: '' };
  }
  if (avatarErrorText) {
    return { text: avatarErrorText, tone: 'warn' };
  }
  const info = engine ? engine.getAvatarInfo() : null;
  if (
    info &&
    info.loaded &&
    info.source === state.source &&
    info.tier === tier &&
    (!isLive || info.id === selectedLiveAvatarId)
  ) {
    const loadedTier = info.tier === 'standalone' ? 'Standalone' : 'High';
    const parts = [`${formatPointsShort(info.count)} splats`, loadedTier];
    if (info.backend) parts.push(info.backend);
    return { text: parts.join(' \u00b7 '), tone: '' };
  }
  if (isLive) {
    const meta = liveAvatars.find((a) => String(a.id) === selectedLiveAvatarId);
    if (meta) {
      const tierMeta = meta.tiers && meta.tiers[tier];
      const count = Number.isFinite(tierMeta?.num_gaussians)
        ? tierMeta.num_gaussians
        : (Number.isFinite(meta.num_gaussians) ? meta.num_gaussians : 0);
      const parts = [];
      if (count > 0) parts.push(`${formatPointsShort(count)} splats`);
      parts.push(tierLabel);
      if (meta.backend) parts.push(meta.backend);
      return { text: parts.join(' \u00b7 '), tone: '' };
    }
    if (connState !== 'connected') {
      return { text: 'Connect to relay to load or fit avatars.', tone: '' };
    }
    return { text: 'No avatar fitted yet. Fit one from a saved take below.', tone: '' };
  }
  if (demoAvatarUnavailable) {
    return { text: 'Demo avatar file is not available on this server.', tone: 'warn' };
  }
  return { text: `Ready (${tierLabel}). Pick Hybrid Fill or Avatar Only to load.`, tone: '' };
}

function syncAvatarUi() {
  const isLive = state.source === 'live';
  const tier = getResolvedAvatarTier();
  const info = engine ? engine.getAvatarInfo() : null;
  const loadedMatches = Boolean(
    info &&
    info.loaded &&
    info.source === state.source &&
    info.tier === tier &&
    (!isLive || info.id === selectedLiveAvatarId)
  );
  const items = isLive
    ? liveAvatars
    : (demoAvatarUnavailable ? [] : [{ id: DEMO_AVATAR_ID, name: 'Demo Mannequin' }]);
  const selectedId = isLive ? selectedLiveAvatarId : (demoAvatarUnavailable ? '' : DEMO_AVATAR_ID);
  const selectedMeta = isLive ? liveAvatars.find((a) => String(a.id) === selectedId) : null;
  const canExportPly = Boolean(isLive && selectedMeta && selectedMeta.has_ply !== false);
  const status = formatAvatarStatus(isLive, tier);

  drawer.setAvatarUi({
    items,
    selectedId,
    statusText: status.text,
    statusTone: status.tone,
    resolvedTier: tier,
    loadedCount: loadedMatches ? info.count : 0,
    loading: avatarLoading,
    canExportPly,
    canFit: isLive && connState === 'connected',
    fitting: avatarFitState.fitting,
    fitNote: avatarFitState.note,
    fitTone: avatarFitState.tone,
  });
}

async function ensureDemoWalkSkeletons() {
  if (demoWalkSkelLoaded) return;
  if (demoWalkSkelPromise) return demoWalkSkelPromise;
  demoWalkSkelPromise = (async () => {
    try {
      const res = await window.fetch('data/walk_skeletons.json');
      if (!res.ok) return;
      const doc = await res.json();
      if (doc && (Array.isArray(doc) || Array.isArray(doc.frames))) {
        demoWalkSkelLoaded = true;
        if (engine) engine.setDemoAvatarSkeletons(doc);
      }
    } catch {
      // Gracefully hold rest pose if walk_skeletons.json is absent.
    } finally {
      demoWalkSkelPromise = null;
    }
  })();
  return demoWalkSkelPromise;
}

async function ensureActiveAvatarLoaded({ force = false } = {}) {
  const isLive = state.source === 'live';
  const mode = state.avatarMode || 'off';
  const tier = getResolvedAvatarTier();
  const sourcePrefix = isLive ? 'live:' : 'demo:';

  syncClientTier();

  if (avatarLoadedKey && !avatarLoadedKey.startsWith(sourcePrefix)) {
    clearLoadedAvatar();
    avatarErrorText = '';
  }

  if (mode === 'off') {
    if (avatarLoading) abortAvatarFetch();
    syncAvatarUi();
    return;
  }
  if (!engine) {
    syncAvatarUi();
    return;
  }

  const targetId = isLive ? (selectedLiveAvatarId || state.avatarId || '') : DEMO_AVATAR_ID;
  if (!targetId) {
    if (avatarLoading) abortAvatarFetch();
    if (avatarLoadedKey) clearLoadedAvatar();
    syncAvatarUi();
    return;
  }

  const key = `${sourcePrefix}${targetId}:${tier}`;
  if (!force && (avatarLoadedKey === key || (avatarLoading && avatarLoadingKey === key))) {
    if (!isLive && !demoWalkSkelLoaded) void ensureDemoWalkSkeletons();
    syncAvatarUi();
    return;
  }

  abortAvatarFetch();
  const seq = avatarLoadSeq;
  const ctrl = typeof AbortController === 'function' ? new AbortController() : null;
  avatarAbortCtrl = ctrl;
  avatarLoading = true;
  avatarLoadingKey = key;
  avatarErrorText = '';
  syncAvatarUi();

  try {
    let buf;
    if (isLive) {
      buf = await relay.fetchAvatarCpg(targetId, tier, ctrl ? { signal: ctrl.signal } : {});
    } else {
      const [, res] = await Promise.all([
        ensureDemoWalkSkeletons(),
        window.fetch(`data/demo_avatar_${tier}.cpg1`, ctrl ? { signal: ctrl.signal } : undefined),
      ]);
      if (!res.ok) {
        if (res.status === 404 && seq === avatarLoadSeq) demoAvatarUnavailable = true;
        throw new Error(`Demo avatar unavailable (HTTP ${res.status})`);
      }
      buf = await res.arrayBuffer();
    }
    if (seq !== avatarLoadSeq) return;
    const parsed = parseCpg1(buf);
    if (seq !== avatarLoadSeq || !engine) return;

    const listMeta = isLive ? liveAvatars.find((a) => String(a.id) === targetId) : null;
    const ok = engine.loadAvatar(parsed, {
      id: targetId,
      name: listMeta?.name || parsed.meta?.name || (isLive ? targetId : 'Demo Mannequin'),
      tier,
      backend: parsed.meta?.backend || listMeta?.backend || '',
      source: isLive ? 'live' : 'demo',
    });
    if (seq !== avatarLoadSeq) return;
    avatarLoading = false;
    avatarLoadingKey = '';
    avatarAbortCtrl = null;
    if (ok) {
      avatarLoadedKey = key;
      if (!isLive) demoAvatarUnavailable = false;
      avatarErrorText = '';
    } else {
      avatarLoadedKey = '';
      avatarErrorText = 'Failed to upload 3DGS avatar to GPU.';
    }
    syncAvatarUi();
  } catch (err) {
    if (seq !== avatarLoadSeq || (err && err.name === 'AbortError')) return;
    avatarLoading = false;
    avatarLoadingKey = '';
    avatarAbortCtrl = null;
    avatarErrorText = err && err.message ? err.message : 'Failed to load 3DGS avatar.';
    syncAvatarUi();
  }
}

async function refreshAvatars() {
  try {
    const items = await relay.fetchAvatars();
    handleAvatars(items);
  } catch {
    // WS replays `avatars` on connect; ignore transient HTTP errors.
  }
}

function handleAvatars(msg) {
  const raw = Array.isArray(msg) ? msg : (Array.isArray(msg?.items) ? msg.items : []);
  liveAvatars = raw.filter((it) => it && typeof it === 'object' && it.id);

  const hasId = (id) => Boolean(id) && liveAvatars.some((a) => String(a.id) === id);
  if (!hasId(selectedLiveAvatarId)) {
    if (hasId(latchedLiveAvatarId)) {
      selectedLiveAvatarId = latchedLiveAvatarId;
    } else if (liveAvatars.length > 0) {
      selectedLiveAvatarId = String(liveAvatars[0].id);
    } else {
      selectedLiveAvatarId = '';
    }
  }

  if (state.source === 'live' && state.avatarId !== selectedLiveAvatarId) {
    state = { ...state, avatarId: selectedLiveAvatarId };
    if (engine) engine.setState({ avatarId: selectedLiveAvatarId });
  }

  if (state.source === 'live' && state.avatarMode !== 'off') {
    void ensureActiveAvatarLoaded();
  } else {
    syncAvatarUi();
  }
}

function handleAvatarStatus(msg) {
  if (!msg || typeof msg !== 'object') return;
  const st = typeof msg.state === 'string' ? msg.state : '';
  const pct = Number.isFinite(msg.progress) ? Math.round(clamp(msg.progress, 0, 1) * 100) : null;
  const detail = typeof msg.message === 'string' ? msg.message.trim() : '';

  if (st === 'fitting') {
    const note = pct !== null
      ? (detail ? `Fitting (${pct}%): ${detail}` : `Fitting avatar... ${pct}%`)
      : (detail || 'Fitting avatar...');
    avatarFitState = { fitting: true, note, tone: '' };
    syncAvatarUi();
    return;
  }

  if (st === 'done') {
    const av = msg.avatar && typeof msg.avatar === 'object' && msg.avatar.id ? msg.avatar : null;
    if (av) {
      const newId = String(av.id);
      const idx = liveAvatars.findIndex((a) => String(a.id) === newId);
      if (idx >= 0) liveAvatars[idx] = av;
      else liveAvatars = [av, ...liveAvatars];
      selectedLiveAvatarId = newId;
      latchedLiveAvatarId = newId;
      if (relay.getState() === 'connected') {
        relay.selectAvatar(newId);
      }
      if (state.source === 'live') {
        state = { ...state, avatarId: newId };
        if (engine) engine.setState({ avatarId: newId });
      }
    }
    const label = av ? (av.name || av.id) : 'avatar';
    avatarFitState = { fitting: false, note: detail || `Fitted ${label}.`, tone: 'ok' };
    const fromGuide = avatarGuide.isActive();
    if (fromGuide) avatarGuide.finish();
    if (fromGuide && state.source === 'live' && state.avatarMode === 'off') {
      setState({ avatarMode: 'hybrid' }, { fromUser: true });
    }
    if (!drawer.isOpen() || fromGuide) hud.showToast(`Fitted ${label}`);
    if (state.source === 'live' && state.avatarMode !== 'off') {
      void ensureActiveAvatarLoaded({ force: true });
    } else {
      syncAvatarUi();
    }
    return;
  }

  if (st === 'error') {
    if (avatarGuide.isActive()) avatarGuide.finish();
    avatarFitState = { fitting: false, note: detail || 'Avatar fit failed.', tone: 'error' };
    syncAvatarUi();
  }
}

let lastGuideToastStage = '';
let lastGuideToastMs = 0;

const avatarGuide = new AvatarCaptureGuide({
  onStartRecord: (takeName) => {
    if (relay.getState() === 'connected') {
      relay.recordStart(takeName);
    }
  },
  onStopRecord: () => {
    if (relay.getState() === 'connected') {
      relay.recordStop();
    }
  },
  onStateChange: ({ stage, hint, matched, overlay }) => {
    if (engine) engine.setAvatarGuide(overlay);
    const tone = stage === 'recording_hold' || stage === 'recording_turn' || matched ? 'ok' : '';
    drawer.setAvatarGuideState({ active: stage !== 'idle', text: hint, tone });
    const now = performance.now();
    if (hint && (stage !== lastGuideToastStage || now - lastGuideToastMs > 2200)) {
      lastGuideToastStage = stage;
      lastGuideToastMs = now;
      hud.showToast(hint, 2400);
    }
    if (stage === 'idle') {
      lastGuideToastStage = '';
    }
  },
});

function toggleAvatarGuide() {
  if (avatarGuide.isActive()) {
    avatarGuide.cancel();
    hud.showToast('Guided avatar capture cancelled.');
    return;
  }
  if (state.source !== 'live' || relay.getState() !== 'connected') {
    drawer.setAvatarGuideState({ active: false, text: 'Connect to the relay in Live mode first.', tone: 'warn' });
    return;
  }
  if (!isBgSubtracted()) {
    const msg = 'Capture Background (empty room) first so only your body is recorded.';
    drawer.setAvatarGuideState({ active: false, text: msg, tone: 'warn' });
    hud.showToast(msg, 3500);
    return;
  }
  if (recordStatus.state === 'recording' || avatarFitState.fitting) {
    drawer.setAvatarGuideState({ active: false, text: 'Finish current recording or fit first.', tone: 'warn' });
    return;
  }
  const sensorCount = Math.max(activeSensors.length, seenLiveSensors.size, 1);
  avatarGuide.start({ sensorCount });
}

function handleSelectAvatar(avatarId) {
  const chosen = avatarId ? String(avatarId) : '';
  avatarErrorText = '';
  if (state.source === 'live') {
    selectedLiveAvatarId = chosen;
    if (relay.getState() === 'connected') {
      relay.selectAvatar(chosen || null);
    }
  }
  setState({ avatarId: chosen }, { fromUser: true });
}

function handleFitAvatar(takeId) {
  if (!takeId) return;
  if (relay.getState() !== 'connected') {
    avatarFitState = { fitting: false, note: 'Connect to the relay to fit an avatar.', tone: 'warn' };
    syncAvatarUi();
    return;
  }
  avatarFitState = { fitting: true, note: 'Starting 3DGS avatar fit...', tone: '' };
  syncAvatarUi();
  const sent = relay.fitAvatar({ takeId, backend: 'auto' });
  if (!sent) {
    avatarFitState = { fitting: false, note: 'Failed to send fit request.', tone: 'error' };
    syncAvatarUi();
  }
}

function handleExportAvatarPly(avatarId) {
  if (state.source !== 'live') return;
  const targetId = avatarId || selectedLiveAvatarId;
  if (!targetId) return;
  const a = document.createElement('a');
  a.href = relay.avatarPlyUrl(targetId);
  a.download = `${targetId}.ply`;
  document.body.appendChild(a);
  a.click();
  a.remove();
}

function syncLiveAvatarPoseForBundle(bundleArrivedMs) {
  if (!engine || state.source !== 'live' || liveFusedSkelRing.length === 0) return;
  if (state.timeFreeze && hasAppliedLiveAvatarPose) return;
  let best = liveFusedSkelRing[liveFusedSkelRing.length - 1];
  if (Number.isFinite(bundleArrivedMs) && bundleArrivedMs > 0) {
    let bestDt = Math.abs(best.t - bundleArrivedMs);
    for (let i = liveFusedSkelRing.length - 2; i >= 0; i--) {
      const cur = liveFusedSkelRing[i];
      const dt = Math.abs(cur.t - bundleArrivedMs);
      if (dt < bestDt) {
        bestDt = dt;
        best = cur;
      }
    }
  }
  engine.setAvatarPose(best.joints);
  hasAppliedLiveAvatarPose = true;
}

function commitLiveFrameBundle(frames, bundleArrivedMs = 0) {
  if (!engine || !frames || frames.length === 0) return;
  let wireChanged = false;
  for (let i = 0; i < frames.length; i++) {
    const frame = frames[i];
    if (!frame) continue;
    const sid = frame.sensorId;
    seenLiveSensors.add(sid);
    if (frame.magic && frame.magic !== lastWireMagic) {
      lastWireMagic = frame.magic;
      wireChanged = true;
    }
    if (frame.kind === 'depth' && !engine.getLiveSensorCalib(sid)) {
      const cached = sensorCalibs.get(sid);
      if (cached) engine.setLiveSensorCalib(sid, cached);
    }
    engine.pushLiveFrame(sid, frame);
    if (awaitingFloorSnapFrame) {
      floorSnapSeenSensors.add(sid);
    }
  }
  syncLiveAvatarPoseForBundle(bundleArrivedMs);
  if (wireChanged) {
    syncHudMeta();
    syncRelayUi();
    syncTransport();
  }
}

function handleEngineTick(dt, nowMs) {
  if (state.source === 'live') {
    const soloingTake = Boolean(activeTakeId && !overlayLiveDuringPlayback && !state.showSubject);
    if (soloingTake) {
      // Drain live frames cheaply without GPU upload while soloing a recorded take.
      relay.clearMailbox();
    } else {
      const rawEntries = relay.drainCoherentFrames({ maxWaitMs: 90, raw: true });
      if (rawEntries.length > 0) {
        let bundleArrivedMs = 0;
        for (let i = 0; i < rawEntries.length; i++) {
          const t = rawEntries[i].arrivedMs;
          if (Number.isFinite(t) && t > bundleArrivedMs) bundleArrivedMs = t;
        }
        if (!(bundleArrivedMs > 0)) bundleArrivedMs = nowMs;
        const hasCpv4 = rawEntries.some((e) => e.header && e.header.magic === 'CPV4');
        if (hasCpv4) {
          const seq = ++liveCpv4BundleSeq;
          const dw = getDecodeWorker();
          Promise.all(
            rawEntries.map((e) =>
              e.header && e.header.magic === 'CPV4'
                ? dw.decodeCpv4Async(e.buffer)
                : Promise.resolve(e.parsed || parseFrame(e.buffer, 0, undefined, { copy: false }))
            )
          ).then((decoded) => {
            if (seq < liveCpv4CommittedSeq || state.source !== 'live') {
              for (let i = 0; i < decoded.length; i++) {
                const f = decoded[i];
                if (f && f.colorBitmap && typeof f.colorBitmap.close === 'function') f.colorBitmap.close();
                if (f && f.texture && f.texture.bitmap && typeof f.texture.bitmap.close === 'function') {
                  f.texture.bitmap.close();
                }
              }
              return;
            }
            liveCpv4CommittedSeq = seq;
            commitLiveFrameBundle(decoded, bundleArrivedMs);
          }).catch(() => {});
        } else {
          const frames = [];
          for (let i = 0; i < rawEntries.length; i++) {
            const e = rawEntries[i];
            const f = e.parsed || parseFrame(e.buffer, 0, undefined, { pool: relay._cpvPool });
            if (f) frames.push(f);
          }
          commitLiveFrameBundle(frames, bundleArrivedMs);
        }
      }
    }

    if (awaitingFloorSnapFrame) {
      const targetCount = Math.max(1, seenLiveSensors.size);
      const gotAll = floorSnapSeenSensors.size >= targetCount && nowMs >= floorSnapMinMs;
      if (gotAll || nowMs >= floorSnapMaxMs) {
        runLocalFloorSnap();
      }
    }

    const pState = player.getState();
    if (pState.loaded) {
      player.update(dt, handlePlaybackFrame);
      if (pState.playing && !pState.paused && nowMs - lastTransportTickMs >= TRANSPORT_TICK_MS) {
        lastTransportTickMs = nowMs;
        syncTransport();
      }
    }

    renderFeeds(false, nowMs);
  }
}

// --- Global events ---------------------------------------------------------
function bindGlobalEvents() {
  window.addEventListener('keydown', (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey || e.isComposing) return;

    if (e.key === 'Escape') {
      if (pickFloorActive) {
        e.preventDefault();
        cancelPickFloor();
      } else if (feeds.isOpen() && feeds.contains(document.activeElement)) {
        e.preventDefault();
        setFeedsOpen(false, { restoreFocus: true });
      } else if (drawer.isOpen()) {
        e.preventDefault();
        setDrawerOpen(false, { restoreFocus: true });
      } else if (feeds.isOpen()) {
        e.preventDefault();
        setFeedsOpen(false, { restoreFocus: true });
      }
      return;
    }

    const target = e.target instanceof Element ? e.target : null;
    const tag = target ? target.tagName : '';
    const isFormField =
      tag === 'INPUT' ||
      tag === 'TEXTAREA' ||
      tag === 'SELECT' ||
      Boolean(target && target.isContentEditable);
    if (isFormField) return;

    const isInteractive =
      tag === 'BUTTON' || tag === 'A' || Boolean(target && target.getAttribute('role') === 'tab');

    if (e.code === 'Space') {
      if (isInteractive) return;
      if (state.source === 'demo' || player.getState().loaded) {
        e.preventDefault();
        handlePlayPause();
      }
      return;
    }

    if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
      if (isInteractive) return;
      if (state.source === 'demo' || player.getState().loaded) {
        e.preventDefault();
        handleStep(e.key === 'ArrowLeft' ? -1 : 1);
      }
      return;
    }

    if (e.repeat) return;
    const key = e.key.toLowerCase();
    if (key >= '1' && key <= '8') {
      const idx = Number.parseInt(key, 10) - 1;
      if (idx < activeSensors.length) {
        toggleSensor(activeSensors[idx].sensorId);
      }
    } else if (key === 'm') {
      const idx = RENDER_MODES.indexOf(state.renderMode);
      const next = RENDER_MODES[(idx + 1) % RENDER_MODES.length];
      setState({ renderMode: next }, { fromUser: true });
      hud.showToast(`Render: ${next[0].toUpperCase()}${next.slice(1)}`, 1400);
    } else if (key === 's') {
      const next = !state.spotlight;
      setState({ spotlight: next }, { fromUser: true });
      hud.showToast(next ? 'Cursor spotlight on' : 'Cursor spotlight off', 1400);
    } else if (key === 'f') {
      setFeedsOpen(!feeds.isOpen());
    } else if (key === 'c') {
      setDrawerOpen(!drawer.isOpen());
    } else if (key === 'b') {
      triggerForkParallelPaths();
    } else if (key === 'r') {
      resetCamera();
    }
  });

  window.addEventListener('resize', () => {
    drawer.handleResize();
    if (engine) engine.resize();
    void ensureActiveAvatarLoaded();
  });

  window.addEventListener('beforeunload', () => {
    relay.disconnect();
  });
}

// --- Debug / verification handle -------------------------------------------
const cryptApi = {
  getState,
  setState: (partial) => setState(partial, { fromUser: true }),
  setSource: (src, opts) => setSource(src, opts),
  engine: null,
  relay,
  player,
  openTab,
  setDrawerOpen,
  setFeedsOpen,
};
window.__crypt = cryptApi;

// --- Boot ------------------------------------------------------------------
async function boot() {
  drawer.syncState(state);
  drawer.setLiveSettings({ ...liveSettings, irGamma, irMode: state.irMode });
  syncRelayUi();
  syncRecordUi();
  syncTakesUi();
  syncAvatarUi();
  syncXrUi();
  syncTransport();
  bindGlobalEvents();

  try {
    // Probe /api/health before synchronous WebGL2 shader compilation so slow
    // software/cold GPU shader builds never starve the health timeout.
    const needsAutoHealth =
      !(urlParams.source === 'live' || (urlParams.ws && urlParams.source !== 'demo')) &&
      urlParams.source !== 'demo';
    let startupHealth = null;
    if (needsAutoHealth) {
      setLoadingProgress('Checking relay...', 0.04);
      startupHealth = await fetchHealthWithTimeout(HEALTH_TIMEOUT_MS);
    }

    setLoadingProgress('Initializing WebGL2...', 0.08);
    engine = new CryptEngine(viewport, {
      onFrameChange: handleFrameChange,
      onStats: handleEngineStats,
      onLabels: (labels) => hud.updateLabels(labels, state.showLabels),
      onSensorsChange: handleSensorsChange,
      onError: (err) => hud.showError(err),
      onTick: handleEngineTick,
      onXrSessionChange: (presenting) => {
        xrPresenting = Boolean(presenting);
        syncXrUi();
        void ensureActiveAvatarLoaded();
      },
      onXrStatus: (status) => {
        if (typeof status === 'string') {
          xrAlignStatusText = status;
        } else if (status && typeof status === 'object') {
          xrAlignStatusText = status.message || status.status || '';
        }
        syncXrUi();
      },
      onXrOffsetChange: (offset) => {
        drawer.setXrOffset(offset);
      },
      onXrPoseBroadcast: (pose) => {
        if (pose && relay.getState() === 'connected') {
          relay.sendXrPose(pose);
        }
      },
      onXrFlashlightChange: (on) => {
        drawer.setFlashlightOn(on);
      },
      onPresetChange: (presetId) => {
        activePreset = presetId || null;
        drawer.setActivePreset(activePreset);
      },
      isBgSubtracted: () => isBgSubtracted(),
    });
    cryptApi.engine = engine;

    // Apply initial URL/localStorage state and sync particle defaults from engine.
    engine.setState(state);
    const subOpts = engine.getSubjectParticleOptions();
    const envOpts = engine.getEnvParticleOptions();
    if (subOpts) subjectParticleOpts = { ...subjectParticleOpts, ...subOpts };
    if (envOpts) envParticleOpts = { ...envParticleOpts, ...envOpts };
    drawer.setParticleOptions(subjectParticleOpts, envParticleOpts, {
      supported: floatFboSupported,
    });

    engine.resize();
    engine.start();

    // Probe WebXR support asynchronously without blocking startup.
    if (typeof CryptEngine.isXrSupported === 'function') {
      Promise.resolve(CryptEngine.isXrSupported())
        .then((supported) => {
          xrSupported = Boolean(supported);
          syncXrUi();
        })
        .catch(() => {
          xrSupported = false;
          syncXrUi();
        });
    }

    // Startup source selection.
    if (urlParams.source === 'live' || (urlParams.ws && urlParams.source !== 'demo')) {
      await setSource('live', { connect: true, showOverlay: false });
      hideLoadingOverlay();
      // Quietly check whether the serving relay has the demo dataset.
      if (!urlParams.ws) {
        void fetchHealthWithTimeout(HEALTH_TIMEOUT_MS).then((health) => {
          if (health && health.has_demo === false) {
            hasDemo = false;
            hud.setSource(state.source, { hasDemo });
          }
        });
      }
    } else if (urlParams.source === 'demo') {
      await setSource('demo', { fallbackToLive: false, showOverlay: true });
      setLoadingProgress('Ready', 1);
      hideLoadingOverlay();
    } else {
      const health = startupHealth;
      if (health && health.has_demo === false) {
        hasDemo = false;
      }
      if (health && typeof health.wire === 'string' && health.wire) {
        relayWire = health.wire;
      }
      if (health && health.ok && Array.isArray(health.sensors) && health.sensors.length > 0) {
        await setSource('live', { connect: true, showOverlay: false });
        hideLoadingOverlay();
      } else if (hasDemo) {
        await setSource('demo', { fallbackToLive: true, showOverlay: true });
        setLoadingProgress('Ready', 1);
        hideLoadingOverlay();
      } else {
        await setSource('live', { connect: true, showOverlay: false });
        hideLoadingOverlay();
      }
    }

    if (urlParams.preset) {
      setCameraPreset(urlParams.preset, { instant: true });
    }
  } catch (err) {
    console.error('Failed to initialize Crypt Studio:', err);
    hud.showError(err);
    hideLoadingOverlay();
  }
}

void boot();
