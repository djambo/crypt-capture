// Collapsible 5-tab Controls drawer (desktop right panel; mobile bottom sheet
// with 3-rule OS nested-scroll drag-to-close).
// Tabs are static single-word labels with zero count badges:
//   Scene | Rig | Align | Takes | View

import { getSensorStyle } from '../engine/palette.js';
import { SUBJECT_PARTICLE_DEFAULTS, ENV_PARTICLE_DEFAULTS } from '../engine/particles.js';
import { formatPointsShort, formatSyncOffset } from './hud.js';
import { formatBytesMb, formatDurationMmSs, updateRangeFill } from './transport.js';

export const TAB_IDS = ['scene', 'rig', 'align', 'takes', 'view'];
export const SLIDER_DEBOUNCE_MS = 100;
export const BALL_RADIUS_DEFAULT_CM = 10;
export const ROUGH_ALIGN_SECONDS = 10;
export const FINE_ALIGN_SECONDS = 60;

const CONFIRM_TIMEOUT_MS = 5000;
const MOBILE_QUERY = '(max-width: 760px)';
const REDUCED_MOTION_QUERY = '(prefers-reduced-motion: reduce)';
const SVG_NS = 'http://www.w3.org/2000/svg';
const RAD2DEG = 180 / Math.PI;
const DEG2RAD = Math.PI / 180;

const RENDER_MODE_LABELS = {
  points: 'Points',
  mesh: 'Mesh',
  splats: 'Splats',
  voxels: 'Voxels',
  persist: 'Persist',
};

const TIER_LABELS = {
  rough: 'Rough align',
  skeleton: 'Skeleton align',
  fine: 'Fine align',
  floor: 'Floor level',
};

const STATE_SLIDERS = [
  { id: 'sliderPointSize', valId: 'valPointSize', key: 'pointSize', fmt: (v) => v.toFixed(2) },
  { id: 'sliderSplatScale', valId: 'valSplatScale', key: 'splatScale', fmt: (v) => `${v.toFixed(2)}\u00d7` },
  { id: 'sliderVoxelSize', valId: 'valVoxelSize', key: 'voxelSize', fmt: (v) => `${Math.round(v * 1000)} mm` },
  { id: 'sliderShellSep', valId: 'valShellSep', key: 'shellSeparation', fmt: (v) => `${v.toFixed(2)} m` },
  { id: 'sliderBeamIntensity', valId: 'valBeamIntensity', key: 'beamIntensity', fmt: (v) => v.toFixed(2) },
  { id: 'sliderNoiseScale', valId: 'valNoiseScale', key: 'noiseScale', fmt: (v) => `${v.toFixed(2)}\u00d7` },
  { id: 'sliderMeshMaxEdge', valId: 'valMeshMaxEdge', key: 'meshMaxEdge', fmt: (v) => `${(v * 100).toFixed(1)} cm` },
  { id: 'sliderMeshSmoothing', valId: 'valMeshSmoothing', key: 'meshSmoothing', fmt: (v) => String(Math.round(v)), int: true },
  { id: 'sliderFusionEps', valId: 'valFusionEps', key: 'fusionEps', fmt: (v) => `${Math.round(v * 1000)} mm` },
  { id: 'sliderFusionFeather', valId: 'valFusionFeather', key: 'fusionFeather', fmt: (v) => `${Math.round(v)} ${Math.round(v) === 1 ? 'ring' : 'rings'}`, int: true },
  { id: 'sliderFusionAnglePow', valId: 'valFusionAnglePow', key: 'fusionAnglePow', fmt: (v) => v.toFixed(1) },
  { id: 'sliderLiveGapRadius', valId: 'valLiveGapRadius', key: 'liveGapRadiusPx', fmt: (v) => `${Math.round(v)} px`, int: true },
  { id: 'sliderLiveHoleFill', valId: 'valLiveHoleFill', key: 'liveHoleFillRadius', fmt: (v) => `${Math.round(v)} px`, int: true },
  { id: 'sliderSplatEps', valId: 'valSplatEps', key: 'splatEps', fmt: (v) => `${Math.round(v * 1000)} mm` },
  { id: 'sliderSplatSharp', valId: 'valSplatSharp', key: 'splatSharp', fmt: (v) => v.toFixed(1) },
  { id: 'sliderSplatCore', valId: 'valSplatCore', key: 'splatCore', fmt: (v) => v.toFixed(2) },
  { id: 'sliderSplatMaxEdge', valId: 'valSplatMaxEdge', key: 'splatMaxEdge', fmt: (v) => `${(v * 100).toFixed(1)} cm` },
  { id: 'sliderVoxelFill', valId: 'valVoxelFill', key: 'voxelFill', fmt: (v) => `${v.toFixed(2)}\u00d7` },
  { id: 'sliderVoxelFaceShade', valId: 'valVoxelFaceShade', key: 'voxelFaceShade', fmt: (v) => v.toFixed(2) },
  { id: 'sliderPersistPosEase', valId: 'valPersistPosEase', key: 'persistPosEase', fmt: (v) => v.toFixed(1) },
  { id: 'sliderPersistColorEase', valId: 'valPersistColorEase', key: 'persistColorEase', fmt: (v) => v.toFixed(1) },
  { id: 'sliderPersistSnap', valId: 'valPersistSnap', key: 'persistSnap', fmt: (v) => `${v.toFixed(2)} m` },
  { id: 'sliderPersistAcquire', valId: 'valPersistAcquire', key: 'persistAcquire', fmt: (v) => v.toFixed(1) },
  { id: 'sliderPersistFade', valId: 'valPersistFade', key: 'persistFade', fmt: (v) => v.toFixed(1) },
  { id: 'sliderPersistMinConf', valId: 'valPersistMinConf', key: 'persistMinConf', fmt: (v) => v.toFixed(2) },
  { id: 'sliderExposure', valId: 'valExposure', key: 'exposure', fmt: (v) => v.toFixed(2) },
  { id: 'sliderBloom', valId: 'valBloom', key: 'bloomStrength', fmt: (v) => v.toFixed(2) },
  { id: 'sliderVignette', valId: 'valVignette', key: 'vignette', fmt: (v) => v.toFixed(2) },
  { id: 'sliderRoomBrightness', valId: 'valRoomBrightness', key: 'roomBrightness', fmt: (v) => v.toFixed(2) },
  { id: 'sliderAmbient', valId: 'valAmbient', key: 'ambient', fmt: (v) => v.toFixed(2) },
  { id: 'sliderBaseLight', valId: 'valBaseLight', key: 'baseLight', fmt: (v) => v.toFixed(2) },
  { id: 'sliderSpotIntensity', valId: 'valSpotIntensity', key: 'spotIntensity', fmt: (v) => v.toFixed(2) },
  { id: 'sliderSpotRoom', valId: 'valSpotRoom', key: 'spotRoom', fmt: (v) => v.toFixed(2) },
];

const PARTICLE_SLIDERS = [
  { id: 'sliderPtSize', valId: 'valPtSize', key: 'size', fmt: (v) => v.toFixed(2) },
  { id: 'sliderPtLifetime', valId: 'valPtLifetime', key: 'lifetime', fmt: (v) => `${v.toFixed(1)} s` },
  { id: 'sliderPtGravity', valId: 'valPtGravity', key: 'gravity', fmt: (v) => v.toFixed(2) },
  { id: 'sliderPtSpread', valId: 'valPtSpread', key: 'spread', fmt: (v) => v.toFixed(2) },
  { id: 'sliderPtFlow', valId: 'valPtFlow', key: 'flow', fmt: (v) => v.toFixed(2) },
  { id: 'sliderPtDamping', valId: 'valPtDamping', key: 'damping', fmt: (v) => v.toFixed(3) },
  { id: 'sliderPtReturnHome', valId: 'valPtReturnHome', key: 'returnHome', fmt: (v) => v.toFixed(1) },
  { id: 'sliderPtRepelRadius', valId: 'valPtRepelRadius', key: 'repelRadius', fmt: (v) => `${v.toFixed(2)} m` },
  { id: 'sliderPtRepelStrength', valId: 'valPtRepelStrength', key: 'repelStrength', fmt: (v) => v.toFixed(1) },
];

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function isMobileViewport() {
  return window.matchMedia(MOBILE_QUERY).matches;
}

function prefersReducedMotion() {
  return window.matchMedia(REDUCED_MOTION_QUERY).matches;
}

export function formatReprojErr(px) {
  if (!Number.isFinite(px) || px < 0) return '--';
  if (px < 1e-6) return '< 1e-6 px';
  if (px < 0.01) return `${px.toExponential(1)} px`;
  return `${px.toFixed(3)} px`;
}

function formatCoeff(v) {
  if (!Number.isFinite(v)) return '--';
  if (v === 0) return '0.000000';
  if (Math.abs(v) < 1e-3) return v.toExponential(3);
  return v.toFixed(6);
}

function formatVec3(t, scale = 1, digits = 2, unit = 'm') {
  if (!Array.isArray(t) || t.length < 3) return '--';
  const x = Number(t[0]) * scale;
  const y = Number(t[1]) * scale;
  const z = Number(t[2]) * scale;
  if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) return '--';
  return `${x.toFixed(digits)}, ${y.toFixed(digits)}, ${z.toFixed(digits)} ${unit}`;
}

function isIdentityRt(rt) {
  if (!rt || !rt.R || !rt.t) return true;
  const t = rt.t;
  if (Math.hypot(t[0] || 0, t[1] || 0, t[2] || 0) > 1e-4) return false;
  const R = Array.isArray(rt.R[0]) ? rt.R.flat() : rt.R;
  if (!R || R.length < 9) return true;
  const id = [1, 0, 0, 0, 1, 0, 0, 0, 1];
  for (let i = 0; i < 9; i++) {
    if (Math.abs((R[i] || 0) - id[i]) > 1e-4) return false;
  }
  return true;
}

function setSliderUi(input, valEl, value, fmt) {
  if (!input || !Number.isFinite(value)) return;
  const str = String(value);
  if (input.value !== str) input.value = str;
  if (valEl) {
    const text = fmt(value);
    if (valEl.textContent !== text) valEl.textContent = text;
  }
  updateRangeFill(input);
}

function setNoteEl(el, text, tone = '') {
  if (!el) return;
  const clean = text ? String(text) : '';
  el.hidden = !clean;
  if (el.textContent !== clean) el.textContent = clean;
  el.classList.toggle('status-note--warn', tone === 'warn');
  el.classList.toggle('status-note--error', tone === 'error');
  el.classList.toggle('status-note--ok', tone === 'ok');
}

function svgEl(tag, attrs = {}) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    el.setAttribute(k, String(v));
  }
  return el;
}

function createIcon(kind, size = 13) {
  const base = {
    viewBox: '0 0 16 16',
    width: size,
    height: size,
    'aria-hidden': 'true',
    focusable: 'false',
  };
  if (kind === 'play') {
    const s = svgEl('svg', { ...base, fill: 'currentColor', class: 'icon-play' });
    s.appendChild(svgEl('path', {
      d: 'M4.5 3.1a.6.6 0 0 1 .9-.52l7.6 4.9a.6.6 0 0 1 0 1.04l-7.6 4.9a.6.6 0 0 1-.9-.52V3.1Z',
    }));
    return s;
  }
  if (kind === 'pause') {
    const s = svgEl('svg', { ...base, fill: 'currentColor', class: 'icon-pause' });
    s.appendChild(svgEl('rect', { x: '3.5', y: '3', width: '3', height: '10', rx: '0.8' }));
    s.appendChild(svgEl('rect', { x: '9.5', y: '3', width: '3', height: '10', rx: '0.8' }));
    return s;
  }
  if (kind === 'stop') {
    const s = svgEl('svg', { ...base, fill: 'currentColor' });
    s.appendChild(svgEl('rect', { x: '3.5', y: '3.5', width: '9', height: '9', rx: '1.2' }));
    return s;
  }
  if (kind === 'sparkle') {
    const s = svgEl('svg', {
      ...base,
      fill: 'none',
      stroke: 'currentColor',
      'stroke-width': '1.4',
      'stroke-linejoin': 'round',
    });
    s.appendChild(svgEl('path', {
      d: 'M8 2.2 9.4 6.6 13.8 8 9.4 9.4 8 13.8 6.6 9.4 2.2 8 6.6 6.6 8 2.2Z',
    }));
    return s;
  }
  if (kind === 'trash') {
    const s = svgEl('svg', {
      ...base,
      fill: 'none',
      stroke: 'currentColor',
      'stroke-width': '1.4',
      'stroke-linecap': 'round',
      'stroke-linejoin': 'round',
    });
    s.appendChild(svgEl('path', { d: 'M3 4.5h10M6 4.5V3.2a.7.7 0 0 1 .7-.7h2.6a.7.7 0 0 1 .7.7v1.3M5 4.5l.5 8.2a.8.8 0 0 0 .8.8h3.4a.8.8 0 0 0 .8-.8L11 4.5' }));
    return s;
  }
  // 'gear'
  const s = svgEl('svg', {
    ...base,
    fill: 'none',
    stroke: 'currentColor',
    'stroke-width': '1.4',
    'stroke-linecap': 'round',
    'stroke-linejoin': 'round',
  });
  s.appendChild(svgEl('circle', { cx: '8', cy: '8', r: '2.2' }));
  s.appendChild(svgEl('path', {
    d: 'M8 1.8v1.7M8 12.5v1.7M1.8 8h1.7M12.5 8h1.7M3.6 3.6l1.2 1.2M11.2 11.2l1.2 1.2M12.4 3.6l-1.2 1.2M4.8 11.2l-1.2 1.2',
  }));
  return s;
}

function attachTwoStepConfirm(btn, idleLabel, confirmLabel, onConfirm) {
  let armed = false;
  let timer = null;

  const disarm = () => {
    armed = false;
    if (timer !== null) {
      window.clearTimeout(timer);
      timer = null;
    }
    btn.classList.remove('is-confirm');
    const wantIdle = btn.dataset.idleLabel || idleLabel;
    if (btn.textContent !== wantIdle) btn.textContent = wantIdle;
  };

  btn.addEventListener('click', () => {
    if (btn.disabled) return;
    if (!armed) {
      armed = true;
      btn.classList.add('is-confirm');
      btn.textContent = confirmLabel;
      timer = window.setTimeout(disarm, CONFIRM_TIMEOUT_MS);
      return;
    }
    disarm();
    onConfirm();
  });

  return disarm;
}

function takeMissingCalib(item) {
  if (!item || typeof item !== 'object') return false;
  const fmts = Array.isArray(item.wire_formats) ? item.wire_formats : [];
  const hasDepthWire = fmts.some((f) => {
    const u = String(f).toUpperCase();
    return u === 'CPV3' || u === 'CPV4';
  });
  if (!hasDepthWire) return false;
  if (item.has_calib === true) return false;
  const calibs = item.calibrations;
  if (!calibs || typeof calibs !== 'object') return true;
  const keys = Object.keys(calibs);
  if (keys.length === 0) return true;
  if (Array.isArray(item.sensors) && item.sensors.length > 0) {
    return item.sensors.some((sid) => {
      const c = calibs[String(sid)];
      return !(c && c.depth && (c.depth.w > 0 || c.depth.width > 0));
    });
  }
  return false;
}

export function createDrawer(callbacks = {}) {
  const $ = (id) => document.getElementById(id);

  const drawer = $('controlsDrawer');
  const header = $('sheetDragHeader');
  const scrollBody = $('sheetScrollBody');
  const btnClose = $('btnCloseControls');
  const tabs = Array.from(drawer.querySelectorAll('[role="tab"][data-tab]'));
  const panels = {
    scene: $('panelScene'),
    rig: $('panelRig'),
    align: $('panelAlign'),
    takes: $('panelTakes'),
    view: $('panelView'),
  };

  // Scene elements
  const renderButtons = Array.from(drawer.querySelectorAll('[data-render-mode]'));
  const colorButtons = Array.from(drawer.querySelectorAll('[data-color-mode]'));
  const beamButtons = Array.from(drawer.querySelectorAll('[data-beam-style]'));
  const envRenderButtons = Array.from(drawer.querySelectorAll('[data-env-render]'));
  const persistBlendButtons = Array.from(drawer.querySelectorAll('[data-persist-blend]'));
  const depthModeButtons = Array.from(drawer.querySelectorAll('[data-depth-mode]'));
  const unprojButtons = Array.from(drawer.querySelectorAll('[data-unprojection]'));
  const toggleButtons = Array.from(drawer.querySelectorAll('[data-toggle]'));

  const renderFallbackNote = $('renderFallbackNote');
  const colorIrNote = $('colorIrNote');
  const fieldPointSize = $('fieldPointSize');
  const fieldMeshTexture = $('fieldMeshTexture');
  const fieldSplatScale = $('fieldSplatScale');
  const fieldVoxelSize = $('fieldVoxelSize');
  const sectionLivePolish = $('sectionLivePolish');
  const btnPhotorealLive = $('btnPhotorealLive');
  const btnReset4dMemory = $('btnReset4dMemory');
  const liveGapSliders = $('liveGapSliders');
  const btnToggleFloorCloud = $('btnToggleFloorCloud');
  const envRenderRow = $('envRenderRow');
  const envRenderNote = $('envRenderNote');

  const tuningPanels = {
    points: $('tuningPoints'),
    mesh: $('tuningMesh'),
    splats: $('tuningSplats'),
    voxels: $('tuningVoxels'),
    persist: $('tuningPersist'),
  };
  const tuningDepthRamp = $('tuningDepthRamp');
  const sliderDepthMin = $('sliderDepthMin');
  const valDepthMin = $('valDepthMin');
  const sliderDepthMax = $('sliderDepthMax');
  const valDepthMax = $('valDepthMax');
  const renderTuningMeta = $('renderTuningMeta');
  const lightingMeta = $('lightingMeta');

  // Particles
  const particlesMeta = $('particlesMeta');
  const particlesUnsupportedNote = $('particlesUnsupportedNote');
  const btnSubjectParticles = $('btnSubjectParticles');
  const btnEnvParticles = $('btnEnvParticles');
  const sliderSubjectDensity = $('sliderSubjectDensity');
  const valSubjectDensity = $('valSubjectDensity');
  const sliderEnvDensity = $('sliderEnvDensity');
  const valEnvDensity = $('valEnvDensity');
  const btnParticlePulse = $('btnParticlePulse');
  const particleTuningMeta = $('particleTuningMeta');
  const particleTargetButtons = Array.from(drawer.querySelectorAll('[data-particle-target]'));
  const particleBlendButtons = Array.from(drawer.querySelectorAll('[data-particle-blend]'));
  const btnPtColorFromCloud = $('btnPtColorFromCloud');
  const btnPtLighting = $('btnPtLighting');

  // 3DGS Avatar, Rig PC Depth Denoise & World Morph
  const avatarMeta = $('avatarMeta');
  const avatarModeButtons = Array.from(drawer.querySelectorAll('[data-avatar-mode]'));
  const avatarTierButtons = Array.from(drawer.querySelectorAll('[data-avatar-tier]'));
  const selectAvatar = $('selectAvatar');
  const btnAvatarExportPly = $('btnAvatarExportPly');
  const avatarStatusText = $('avatarStatusText');
  const sliderAvatarOpacity = $('sliderAvatarOpacity');
  const valAvatarOpacity = $('valAvatarOpacity');
  const avatarBiasRow = $('avatarBiasRow');
  const sliderAvatarBias = $('sliderAvatarBias');
  const valAvatarBias = $('valAvatarBias');
  const avatarFitGroup = $('avatarFitGroup');
  const btnAvatarGuidedCapture = $('btnAvatarGuidedCapture');
  const avatarGuideNote = $('avatarGuideNote');
  const selectAvatarTake = $('selectAvatarTake');
  const btnAvatarFit = $('btnAvatarFit');
  const avatarFitNote = $('avatarFitNote');
  const btnPcDepthEnhance = $('btnPcDepthEnhance');
  const worldMorphMeta = $('worldMorphMeta');
  const worldMorphButtons = Array.from(drawer.querySelectorAll('[data-world-morph]'));
  const sliderWorldMorph = $('sliderWorldMorph');
  const valWorldMorph = $('valWorldMorph');

  // Time Sculpt & Echoes
  const timeSculptMeta = $('timeSculptMeta');
  const btnTimeTrailToggle = $('btnTimeTrailToggle');
  const btnTimeFreezeToggle = $('btnTimeFreezeToggle');
  const trailStyleButtons = Array.from(drawer.querySelectorAll('[data-trail-style]'));
  const sliderTrailGhosts = $('sliderTrailGhosts');
  const valTrailGhosts = $('valTrailGhosts');
  const sliderTrailInterval = $('sliderTrailInterval');
  const valTrailInterval = $('valTrailInterval');
  const btnAddEcho = $('btnAddEcho');
  const btnClearEchoes = $('btnClearEchoes');
  const echoStatusText = $('echoStatusText');
  const sliderEchoSpeed = $('sliderEchoSpeed');
  const valEchoSpeed = $('valEchoSpeed');
  const sliderEchoOpacity = $('sliderEchoOpacity');
  const valEchoOpacity = $('valEchoOpacity');

  // Parallel Paths
  const parallelPathsMeta = $('parallelPathsMeta');
  const btnForkClones = $('btnForkClones');
  const btnClearClones = $('btnClearClones');
  const cloneCountButtons = Array.from(drawer.querySelectorAll('[data-clone-count]'));
  const cloneStyleButtons = Array.from(drawer.querySelectorAll('[data-clone-style]'));
  const parallelPathsStatus = $('parallelPathsStatus');

  // Perspective (Out-of-Body)
  const perspectiveMeta = $('perspectiveMeta');
  const perspectiveButtons = Array.from(drawer.querySelectorAll('[data-perspective]'));
  const sliderDollhouseScale = $('sliderDollhouseScale');
  const valDollhouseScale = $('valDollhouseScale');

  // Rig elements
  const inputRelayUrl = $('inputRelayUrl');
  const btnRelayConnect = $('btnRelayConnect');
  const relayStatusDot = $('relayStatusDot');
  const relayStatusText = $('relayStatusText');
  const rigDemoNote = $('rigDemoNote');
  const camerasEmpty = $('camerasEmpty');
  const camerasList = $('camerasList');
  const rigSyncActions = $('rigSyncActions');
  const btnSyncRestartRig = $('btnSyncRestartRig');
  const btnSyncRebootRig = $('btnSyncRebootRig');
  const syncRestartNote = $('syncRestartNote');
  const sectionBackground = $('sectionBackground');
  const btnCaptureBg = $('btnCaptureBg');
  const btnClearBg = $('btnClearBg');
  const bgStatusText = $('bgStatusText');
  const envStatusText = $('envStatusText');
  const sliderBgMargin = $('sliderBgMargin');
  const valBgMargin = $('valBgMargin');
  const sliderDenoise = $('sliderDenoise');
  const valDenoise = $('valDenoise');
  const sliderErode = $('sliderErode');
  const valErode = $('valErode');
  const rigLiveSensorMode = $('rigLiveSensorMode');
  const rigDemoSensorMode = $('rigDemoSensorMode');
  const selectDepthFov = $('selectDepthFov');
  const selectAlign = $('selectAlign');
  const selectColorRes = $('selectColorRes');
  const selectFps = $('selectFps');
  const btnToggleIrMode = $('btnToggleIrMode');
  const sliderIrGamma = $('sliderIrGamma');
  const valIrGamma = $('valIrGamma');
  const sectionDemoAccuracy = $('sectionDemoAccuracy');
  const statSurfaceRms = $('statSurfaceRms');
  const statMaxErr = $('statMaxErr');
  const statLutReproj = $('statLutReproj');
  const statSyncDelay = $('statSyncDelay');
  const statOpticalTilt = $('statOpticalTilt');
  const statRgbBaseline = $('statRgbBaseline');

  // Align elements
  const alignDemoNote = $('alignDemoNote');
  const btnRoughAlign = $('btnRoughAlign');
  const btnFineAlign = $('btnFineAlign');
  const btnDetectFloor = $('btnDetectFloor');
  const btnPickFloor = $('btnPickFloor');
  const btnResetAlign = $('btnResetAlign');
  const inputBallRadius = $('inputBallRadius');
  const calibLockSection = $('calibLockSection');
  const calibLockSummary = $('calibLockSummary');
  const calibLockGrid = $('calibLockGrid');
  const btnResetFloorSnap = $('btnResetFloorSnap');
  const calibStatusText = $('calibStatusText');
  const floorStatusText = $('floorStatusText');
  const calibSensorList = $('calibSensorList');
  const calibUnsolvedNote = $('calibUnsolvedNote');
  const intrinsicsMeta = $('intrinsicsMeta');
  const intrinsicsCamGrid = $('intrinsicsCamGrid');
  const intrinsicsEmpty = $('intrinsicsEmpty');
  const intrinsicsList = $('intrinsicsList');
  const btnExportPly = $('btnExportPly');
  const btnExportCalib = $('btnExportCalib');

  // Takes elements
  const inputTakeName = $('inputTakeName');
  const btnDrawerRecord = $('btnDrawerRecord');
  const btnDrawerRecordLabel = $('btnDrawerRecordLabel');
  const recordStatusText = $('recordStatusText');
  const btnToggleLoop = $('btnToggleLoop');
  const btnToggleOverlayLive = $('btnToggleOverlayLive');
  const btnRefreshTakes = $('btnRefreshTakes');
  const takesEmpty = $('takesEmpty');
  const takesList = $('takesList');

  // View elements
  const cameraPresetGrid = $('cameraPresetGrid');
  const btnResetCamera = $('btnResetCamera');
  const btnDrawerVr = $('btnDrawerVr');
  const xrUnsupportedNote = $('xrUnsupportedNote');
  const btnXrAlign = $('btnXrAlign');
  const btnXrAlignCancel = $('btnXrAlignCancel');
  const xrAlignStatus = $('xrAlignStatus');
  const xrOffsetMeta = $('xrOffsetMeta');
  const sliderXrX = $('sliderXrX');
  const inputXrX = $('inputXrX');
  const sliderXrZ = $('sliderXrZ');
  const inputXrZ = $('inputXrZ');
  const sliderXrYaw = $('sliderXrYaw');
  const inputXrYaw = $('inputXrYaw');
  const btnXrOffsetReset = $('btnXrOffsetReset');
  const flashlightMeta = $('flashlightMeta');
  const btnToggleFlashlight = $('btnToggleFlashlight');
  const sliderFlashIntensity = $('sliderFlashIntensity');
  const valFlashIntensity = $('valFlashIntensity');
  const sliderFlashRange = $('sliderFlashRange');
  const valFlashRange = $('valFlashRange');
  const sliderFlashInner = $('sliderFlashInner');
  const valFlashInner = $('valFlashInner');
  const sliderFlashOuter = $('sliderFlashOuter');
  const valFlashOuter = $('valFlashOuter');
  const sliderFlashRoom = $('sliderFlashRoom');
  const valFlashRoom = $('valFlashRoom');

  const stateSliderRefs = STATE_SLIDERS.map((spec) => ({
    ...spec,
    input: $(spec.id),
    valEl: $(spec.valId),
  }));
  const particleSliderRefs = PARTICLE_SLIDERS.map((spec) => ({
    ...spec,
    input: $(spec.id),
    valEl: $(spec.valId),
  }));

  // Internal UI state
  let open = false;
  let activeTab = 'scene';
  let sheetCloseTimer = null;
  let lastState = null;
  let lastEnvInfo = { hasContent: false, hasMesh: false, pointCount: 0 };
  let lastConnState = 'disconnected';
  let particleTarget = 'subject';
  let subjectParticleOpts = { ...SUBJECT_PARTICLE_DEFAULTS };
  let envParticleOpts = { ...ENV_PARTICLE_DEFAULTS };
  let particleSupported = true;
  let xrOffsetRad = { x: 0, y: 0, z: 0, yaw: 0 };
  let flashState = {
    on: false,
    intensity: 2.4,
    range: 4.0,
    innerDeg: 12,
    outerDeg: 20,
    room: 0.06,
  };
  let activePreset = 'hero';
  let presetButtons = [];
  let lastPresetKey = '';
  let activeIntrinsicsSid = null;
  let lastIntrinsicsEntries = [];
  let lastIntrinsicsRenderKey = '';

  const camRows = new Map(); // sensorId -> row handle
  let lastTakes = [];
  let lastTakePlayback = {
    activeId: null,
    loadingId: null,
    playing: false,
    paused: false,
    particleIds: new Set(),
    canDelete: false,
  };
  let confirmDeleteId = null;
  let confirmDeleteTimer = null;

  const debounceTimers = new Map();
  function debounce(key, fn, ms = SLIDER_DEBOUNCE_MS) {
    const prev = debounceTimers.get(key);
    if (prev !== undefined) window.clearTimeout(prev);
    const id = window.setTimeout(() => {
      debounceTimers.delete(key);
      fn();
    }, ms);
    debounceTimers.set(key, id);
  }

  function clearSheetCloseTimer() {
    if (sheetCloseTimer !== null) {
      window.clearTimeout(sheetCloseTimer);
      sheetCloseTimer = null;
    }
  }

  function setOpen(next, { notify = false, restoreFocus = false } = {}) {
    const target = Boolean(next);
    const wasOpen = open;
    clearSheetCloseTimer();
    drawer.classList.remove('is-dragging', 'is-entering');
    drawer.style.transform = '';

    open = target;
    drawer.hidden = !target;
    document.body.classList.toggle('is-drawer-open', target);

    if (target && !wasOpen && isMobileViewport() && !prefersReducedMotion()) {
      drawer.classList.add('is-entering');
    }

    if (notify && wasOpen !== target && callbacks.onOpenChange) {
      callbacks.onOpenChange(target, { restoreFocus });
    }
  }

  function setTab(id, { focus = false } = {}) {
    const raw = String(id || '').toLowerCase().replace(/^panel/, '');
    if (!TAB_IDS.includes(raw)) return false;
    activeTab = raw;

    for (const tab of tabs) {
      const selected = tab.dataset.tab === raw;
      tab.setAttribute('aria-selected', String(selected));
      tab.tabIndex = selected ? 0 : -1;
      if (selected && focus) tab.focus();
    }
    for (const key of TAB_IDS) {
      const panel = panels[key];
      if (panel) panel.hidden = key !== raw;
    }
    scrollBody.scrollTop = 0;

    if (callbacks.onTabChange) callbacks.onTabChange(raw);
    return true;
  }

  function handleResize() {
    if (!isMobileViewport()) {
      drawer.classList.remove('is-dragging', 'is-entering');
      drawer.style.transform = '';
    }
  }

  // --- Disclosures ---------------------------------------------------------
  function bindDisclosure(btnId, bodyId, onExpand = null) {
    const btn = $(btnId);
    const body = $(bodyId);
    if (!btn || !body) return;
    btn.addEventListener('click', () => {
      const next = btn.getAttribute('aria-expanded') !== 'true';
      btn.setAttribute('aria-expanded', String(next));
      body.hidden = !next;
      if (next && onExpand) onExpand();
    });
  }

  bindDisclosure('btnAvatarToggle', 'avatarBody');
  bindDisclosure('btnWorldMorphToggle', 'worldMorphBody');
  bindDisclosure('btnTimeSculptToggle', 'timeSculptBody');
  bindDisclosure('btnParallelPathsToggle', 'parallelPathsBody');
  bindDisclosure('btnPerspectiveToggle', 'perspectiveBody');
  bindDisclosure('btnParticlesToggle', 'particlesBody');
  bindDisclosure('btnParticleTuningToggle', 'particleTuningBody');
  bindDisclosure('btnRenderTuningToggle', 'renderTuningBody');
  bindDisclosure('btnLightingToggle', 'lightingBody');
  bindDisclosure('btnIntrinsicsToggle', 'intrinsicsBody', () => {
    renderIntrinsics(true);
  });
  bindDisclosure('btnXrOffsetToggle', 'xrOffsetBody');
  bindDisclosure('btnFlashlightToggle', 'flashlightBody');

  // --- Header & tabs -------------------------------------------------------
  btnClose.addEventListener('click', () => {
    if (callbacks.onClose) callbacks.onClose({ restoreFocus: true });
    else setOpen(false, { notify: true, restoreFocus: true });
  });

  for (let i = 0; i < tabs.length; i++) {
    const tab = tabs[i];
    tab.addEventListener('click', () => setTab(tab.dataset.tab));
    tab.addEventListener('keydown', (e) => {
      let nextIdx = -1;
      if (e.key === 'ArrowRight') nextIdx = (i + 1) % tabs.length;
      else if (e.key === 'ArrowLeft') nextIdx = (i - 1 + tabs.length) % tabs.length;
      else if (e.key === 'Home') nextIdx = 0;
      else if (e.key === 'End') nextIdx = tabs.length - 1;
      if (nextIdx !== -1) {
        e.preventDefault();
        e.stopPropagation();
        setTab(tabs[nextIdx].dataset.tab, { focus: true });
      }
    });
  }

  // --- Scene & shared state bindings ---------------------------------------
  const emitState = (partial) => {
    if (callbacks.onStateChange) callbacks.onStateChange(partial);
  };

  for (const btn of renderButtons) {
    btn.addEventListener('click', () => emitState({ renderMode: btn.dataset.renderMode }));
  }
  if (btnPhotorealLive) {
    btnPhotorealLive.addEventListener('click', () => {
      emitState({
        renderMode: 'mesh',
        colorMode: 'rgb',
        meshTextureEnabled: true,
        fusionEnabled: true,
        liveGapFill: true,
        liveGapRadiusPx: (lastState && lastState.liveGapRadiusPx > 0) ? lastState.liveGapRadiusPx : 16,
        liveHoleFillRadius: (lastState && lastState.liveHoleFillRadius > 0) ? lastState.liveHoleFillRadius : 5,
        liveExposureMatch: true,
        liveTemporalMemory: true,
        avatarMode: 'off',
        shaded: false,
      });
    });
  }
  if (btnReset4dMemory) {
    btnReset4dMemory.addEventListener('click', () => {
      if (typeof callbacks.onReset4dMemory === 'function') callbacks.onReset4dMemory();
    });
  }
  for (const btn of colorButtons) {
    btn.addEventListener('click', () => emitState({ colorMode: btn.dataset.colorMode }));
  }
  for (const btn of beamButtons) {
    btn.addEventListener('click', () => emitState({ beamStyle: btn.dataset.beamStyle }));
  }
  for (const btn of envRenderButtons) {
    btn.addEventListener('click', () => emitState({ envRenderMode: btn.dataset.envRender }));
  }
  for (const btn of persistBlendButtons) {
    btn.addEventListener('click', () => emitState({ persistBlend: btn.dataset.persistBlend }));
  }
  for (const btn of depthModeButtons) {
    btn.addEventListener('click', () => emitState({ depthMode: btn.dataset.depthMode }));
  }
  for (const btn of unprojButtons) {
    btn.addEventListener('click', () => emitState({ unprojection: btn.dataset.unprojection }));
  }
  for (const btn of toggleButtons) {
    btn.addEventListener('click', () => {
      const key = btn.dataset.toggle;
      const cur = lastState ? Boolean(lastState[key]) : btn.getAttribute('aria-pressed') === 'true';
      emitState({ [key]: !cur });
    });
  }

  // --- 3DGS Avatar, PC Depth Denoise, World Morph, Time Sculpt, Parallel Paths, Perspective ---
  let pcDepthEnhanceOn = false;
  let activeEchoCount = 0;
  let activeCloneCount = 0;
  let avatarUi = {
    items: [],
    selectedId: '',
    statusText: 'No avatar loaded.',
    statusTone: '',
    resolvedTier: 'high',
    loadedCount: 0,
    loading: false,
    canExportPly: false,
    canFit: false,
    fitting: false,
    fitNote: '',
    fitTone: '',
  };
  let lastAvatarOptsSig = null;
  let lastAvatarTakesSig = null;

  for (const btn of avatarModeButtons) {
    btn.addEventListener('click', () => {
      emitState({ avatarMode: btn.dataset.avatarMode });
    });
  }
  for (const btn of avatarTierButtons) {
    btn.addEventListener('click', () => {
      emitState({ avatarTier: btn.dataset.avatarTier });
    });
  }
  selectAvatar.addEventListener('change', () => {
    const chosen = selectAvatar.value;
    if (callbacks.onSelectAvatar) callbacks.onSelectAvatar(chosen);
    else emitState({ avatarId: chosen });
  });
  sliderAvatarOpacity.addEventListener('input', () => {
    const v = Number.parseFloat(sliderAvatarOpacity.value);
    if (!Number.isFinite(v)) return;
    setSliderUi(sliderAvatarOpacity, valAvatarOpacity, v, (x) => `${Math.round(x * 100)}%`);
    emitState({ avatarOpacity: v });
  });
  sliderAvatarBias.addEventListener('input', () => {
    const mm = Number.parseFloat(sliderAvatarBias.value);
    if (!Number.isFinite(mm)) return;
    setSliderUi(sliderAvatarBias, valAvatarBias, mm, (x) => `${Math.round(x)} mm`);
    emitState({ avatarDepthBiasM: mm / 1000 });
  });
  selectAvatarTake.addEventListener('change', () => {
    syncAvatarFitButton();
  });
  btnAvatarFit.addEventListener('click', () => {
    const takeId = selectAvatarTake.value;
    if (!takeId || avatarUi.fitting) return;
    if (callbacks.onFitAvatar) callbacks.onFitAvatar(takeId);
  });
  if (btnAvatarGuidedCapture) {
    btnAvatarGuidedCapture.addEventListener('click', () => {
      if (callbacks.onToggleAvatarGuide) callbacks.onToggleAvatarGuide();
    });
  }
  btnAvatarExportPly.addEventListener('click', () => {
    const avatarId = selectAvatar.value || avatarUi.selectedId;
    if (!avatarId) return;
    if (callbacks.onExportAvatarPly) callbacks.onExportAvatarPly(avatarId);
  });
  btnPcDepthEnhance.addEventListener('click', () => {
    pcDepthEnhanceOn = !pcDepthEnhanceOn;
    btnPcDepthEnhance.setAttribute('aria-pressed', String(pcDepthEnhanceOn));
    if (callbacks.onPcDepthEnhance) callbacks.onPcDepthEnhance(pcDepthEnhanceOn);
  });

  for (const btn of worldMorphButtons) {
    btn.addEventListener('click', () => {
      const preset = btn.dataset.worldMorph;
      emitState({ worldMorph: preset });
      if (callbacks.onWorldMorph) callbacks.onWorldMorph(preset);
    });
  }
  sliderWorldMorph.addEventListener('input', () => {
    const v = Number.parseFloat(sliderWorldMorph.value);
    if (!Number.isFinite(v)) return;
    setSliderUi(sliderWorldMorph, valWorldMorph, v, (x) => `${Math.round(x * 100)}%`);
    emitState({ worldMorphAmount: v });
    if (callbacks.onWorldMorphAmount) callbacks.onWorldMorphAmount(v);
  });

  btnTimeTrailToggle.addEventListener('click', () => {
    const next = !(lastState && lastState.timeTrailEnabled);
    emitState({ timeTrailEnabled: next });
  });
  btnTimeFreezeToggle.addEventListener('click', () => {
    const next = !(lastState && lastState.timeFreeze);
    emitState({ timeFreeze: next });
  });
  for (const btn of trailStyleButtons) {
    btn.addEventListener('click', () => emitState({ timeTrailStyle: btn.dataset.trailStyle }));
  }
  sliderTrailGhosts.addEventListener('input', () => {
    const v = Number.parseInt(sliderTrailGhosts.value, 10);
    if (!Number.isFinite(v)) return;
    setSliderUi(sliderTrailGhosts, valTrailGhosts, v, (x) => String(Math.round(x)));
    emitState({ timeTrailGhosts: v });
  });
  sliderTrailInterval.addEventListener('input', () => {
    const v = Number.parseFloat(sliderTrailInterval.value);
    if (!Number.isFinite(v)) return;
    setSliderUi(sliderTrailInterval, valTrailInterval, v, (x) => `${x.toFixed(2)} s`);
    emitState({ timeTrailInterval: v });
  });
  btnAddEcho.addEventListener('click', () => {
    if (callbacks.onAddEcho) callbacks.onAddEcho();
  });
  btnClearEchoes.addEventListener('click', () => {
    if (callbacks.onClearEchoes) callbacks.onClearEchoes();
  });
  sliderEchoSpeed.addEventListener('input', () => {
    const v = Number.parseFloat(sliderEchoSpeed.value);
    if (!Number.isFinite(v)) return;
    setSliderUi(sliderEchoSpeed, valEchoSpeed, v, (x) => `${x.toFixed(2)}\u00d7`);
    emitState({ echoSpeed: v });
    if (callbacks.onEchoSettingsChange) callbacks.onEchoSettingsChange({ speed: v });
  });
  sliderEchoOpacity.addEventListener('input', () => {
    const v = Number.parseFloat(sliderEchoOpacity.value);
    if (!Number.isFinite(v)) return;
    setSliderUi(sliderEchoOpacity, valEchoOpacity, v, (x) => `${Math.round(x * 100)}%`);
    emitState({ echoOpacity: v });
    if (callbacks.onEchoSettingsChange) callbacks.onEchoSettingsChange({ opacity: v });
  });

  btnForkClones.addEventListener('click', () => {
    if (callbacks.onForkClones) callbacks.onForkClones();
  });
  btnClearClones.addEventListener('click', () => {
    if (callbacks.onClearClones) callbacks.onClearClones();
  });
  for (const btn of cloneCountButtons) {
    btn.addEventListener('click', () => {
      const n = Number.parseInt(btn.dataset.cloneCount, 10);
      if (Number.isFinite(n)) emitState({ parallelCloneCount: n });
    });
  }
  for (const btn of cloneStyleButtons) {
    btn.addEventListener('click', () => emitState({ parallelCloneStyle: btn.dataset.cloneStyle }));
  }

  for (const btn of perspectiveButtons) {
    btn.addEventListener('click', () => {
      const mode = btn.dataset.perspective;
      emitState({ perspectiveMode: mode });
      if (callbacks.onPerspectiveChange) callbacks.onPerspectiveChange(mode);
    });
  }
  sliderDollhouseScale.addEventListener('input', () => {
    const v = Number.parseFloat(sliderDollhouseScale.value);
    if (!Number.isFinite(v)) return;
    setSliderUi(sliderDollhouseScale, valDollhouseScale, v, (x) => `${x.toFixed(2)}\u00d7`);
    emitState({ dollhouseScale: v });
  });

  for (const ref of stateSliderRefs) {
    ref.input.addEventListener('input', () => {
      const raw = ref.int
        ? Number.parseInt(ref.input.value, 10)
        : Number.parseFloat(ref.input.value);
      if (!Number.isFinite(raw)) return;
      ref.valEl.textContent = ref.fmt(raw);
      updateRangeFill(ref.input);
      emitState({ [ref.key]: raw });
    });
  }

  sliderDepthMin.addEventListener('input', () => {
    const minV = Number.parseFloat(sliderDepthMin.value);
    const curMax = lastState ? Number(lastState.depthMaxM) : Number.parseFloat(sliderDepthMax.value);
    if (!Number.isFinite(minV)) return;
    const nextMax = Number.isFinite(curMax) && curMax < minV + 0.1
      ? Math.min(10, Number((minV + 0.1).toFixed(2)))
      : curMax;
    emitState({ depthMinM: minV, depthMaxM: nextMax });
  });

  sliderDepthMax.addEventListener('input', () => {
    const maxV = Number.parseFloat(sliderDepthMax.value);
    const curMin = lastState ? Number(lastState.depthMinM) : Number.parseFloat(sliderDepthMin.value);
    if (!Number.isFinite(maxV)) return;
    const nextMin = Number.isFinite(curMin) && curMin > maxV - 0.1
      ? Math.max(0.2, Number((maxV - 0.1).toFixed(2)))
      : curMin;
    emitState({ depthMinM: nextMin, depthMaxM: maxV });
  });

  // --- Particles bindings --------------------------------------------------
  function emitParticle(target, partial) {
    if (callbacks.onParticleChange) callbacks.onParticleChange(target, partial);
  }

  btnSubjectParticles.addEventListener('click', () => {
    emitParticle('subject', { enabled: !subjectParticleOpts.enabled });
  });
  btnEnvParticles.addEventListener('click', () => {
    emitParticle('env', { enabled: !envParticleOpts.enabled });
  });
  sliderSubjectDensity.addEventListener('input', () => {
    const pct = Number.parseInt(sliderSubjectDensity.value, 10);
    if (!Number.isFinite(pct)) return;
    valSubjectDensity.textContent = `${pct}%`;
    updateRangeFill(sliderSubjectDensity);
    emitParticle('subject', { density: pct / 100 });
  });
  sliderEnvDensity.addEventListener('input', () => {
    const pct = Number.parseInt(sliderEnvDensity.value, 10);
    if (!Number.isFinite(pct)) return;
    valEnvDensity.textContent = `${pct}%`;
    updateRangeFill(sliderEnvDensity);
    emitParticle('env', { density: pct / 100 });
  });
  btnParticlePulse.addEventListener('click', () => {
    if (callbacks.onParticlePulse) callbacks.onParticlePulse();
  });

  for (const btn of particleTargetButtons) {
    btn.addEventListener('click', () => {
      const next = btn.dataset.particleTarget === 'env' ? 'env' : 'subject';
      if (next === particleTarget) return;
      particleTarget = next;
      syncParticleTuningUi();
    });
  }
  for (const btn of particleBlendButtons) {
    btn.addEventListener('click', () => {
      emitParticle(particleTarget, { blend: btn.dataset.particleBlend });
    });
  }
  btnPtColorFromCloud.addEventListener('click', () => {
    const cur = particleTarget === 'env' ? envParticleOpts : subjectParticleOpts;
    emitParticle(particleTarget, { colorFromCloud: !cur.colorFromCloud });
  });
  btnPtLighting.addEventListener('click', () => {
    const cur = particleTarget === 'env' ? envParticleOpts : subjectParticleOpts;
    emitParticle(particleTarget, { lighting: !cur.lighting });
  });
  for (const ref of particleSliderRefs) {
    ref.input.addEventListener('input', () => {
      const v = Number.parseFloat(ref.input.value);
      if (!Number.isFinite(v)) return;
      ref.valEl.textContent = ref.fmt(v);
      updateRangeFill(ref.input);
      emitParticle(particleTarget, { [ref.key]: v });
    });
  }

  // --- Rig bindings --------------------------------------------------------
  btnRelayConnect.addEventListener('click', () => {
    if (callbacks.onRelayConnectToggle) {
      callbacks.onRelayConnectToggle(inputRelayUrl.value.trim());
    }
  });
  inputRelayUrl.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
      e.preventDefault();
      if (callbacks.onRelayConnect) {
        callbacks.onRelayConnect(inputRelayUrl.value.trim());
      } else if (callbacks.onRelayConnectToggle) {
        callbacks.onRelayConnectToggle(inputRelayUrl.value.trim());
      }
    }
  });

  let disarmSyncReboot = () => {};
  if (btnSyncRestartRig) {
    btnSyncRestartRig.addEventListener('click', () => {
      if (!btnSyncRestartRig.disabled && callbacks.onSyncRestartRig) {
        callbacks.onSyncRestartRig('restart');
      }
    });
  }
  if (btnSyncRebootRig) {
    disarmSyncReboot = attachTwoStepConfirm(
      btnSyncRebootRig,
      'Sync Reboot',
      'Confirm Reboot?',
      () => {
        if (callbacks.onSyncRestartRig) callbacks.onSyncRestartRig('reboot');
      }
    );
  }

  btnCaptureBg.addEventListener('click', () => {
    if (callbacks.onCaptureBg) callbacks.onCaptureBg();
  });
  btnClearBg.addEventListener('click', () => {
    if (callbacks.onClearBg) callbacks.onClearBg();
  });

  sliderBgMargin.addEventListener('input', () => {
    const mm = Number.parseInt(sliderBgMargin.value, 10);
    if (!Number.isFinite(mm)) return;
    valBgMargin.textContent = `${mm} mm`;
    updateRangeFill(sliderBgMargin);
    debounce('bgMargin', () => {
      if (callbacks.onBgMarginChange) callbacks.onBgMarginChange(mm);
    });
  });
  sliderDenoise.addEventListener('input', () => {
    const n = Number.parseInt(sliderDenoise.value, 10);
    if (!Number.isFinite(n)) return;
    valDenoise.textContent = String(n);
    updateRangeFill(sliderDenoise);
    debounce('denoise', () => {
      if (callbacks.onDenoiseChange) callbacks.onDenoiseChange(n);
    });
  });
  sliderErode.addEventListener('input', () => {
    const px = Number.parseInt(sliderErode.value, 10);
    if (!Number.isFinite(px)) return;
    valErode.textContent = `${px} px`;
    updateRangeFill(sliderErode);
    debounce('erode', () => {
      if (callbacks.onErodeChange) callbacks.onErodeChange(px);
    });
  });

  function emitCameraMode(changedKey) {
    if (!callbacks.onCameraModeChange) return;
    callbacks.onCameraModeChange(
      {
        depth_mode: selectDepthFov.value,
        align: selectAlign.value,
        color_resolution: selectColorRes.value,
        fps: selectFps.value ? Number.parseInt(selectFps.value, 10) : null,
      },
      changedKey
    );
  }
  selectDepthFov.addEventListener('change', () => emitCameraMode('depth_mode'));
  selectAlign.addEventListener('change', () => emitCameraMode('align'));
  selectColorRes.addEventListener('change', () => emitCameraMode('color_resolution'));
  selectFps.addEventListener('change', () => emitCameraMode('fps'));

  btnToggleIrMode.addEventListener('click', () => {
    const cur = btnToggleIrMode.getAttribute('aria-pressed') === 'true';
    if (callbacks.onToggleIrMode) callbacks.onToggleIrMode(!cur);
  });
  sliderIrGamma.addEventListener('input', () => {
    const g = Number.parseFloat(sliderIrGamma.value);
    if (!Number.isFinite(g)) return;
    valIrGamma.textContent = g.toFixed(2);
    updateRangeFill(sliderIrGamma);
    debounce('irGamma', () => {
      if (callbacks.onIrGammaChange) callbacks.onIrGammaChange(g);
    });
  });

  // --- Align bindings ------------------------------------------------------
  btnRoughAlign.addEventListener('click', () => {
    if (callbacks.onRoughAlign) callbacks.onRoughAlign();
  });
  btnFineAlign.addEventListener('click', () => {
    if (callbacks.onFineAlign) callbacks.onFineAlign(getBallRadiusMeters());
  });
  btnDetectFloor.addEventListener('click', () => {
    if (callbacks.onDetectFloor) callbacks.onDetectFloor();
  });
  btnPickFloor.addEventListener('click', () => {
    if (callbacks.onTogglePickFloor) callbacks.onTogglePickFloor();
  });
  const disarmResetAlign = attachTwoStepConfirm(
    btnResetAlign,
    'Reset',
    'Confirm Reset?',
    () => {
      if (callbacks.onResetAlign) callbacks.onResetAlign();
    }
  );
  btnResetFloorSnap.addEventListener('click', () => {
    if (callbacks.onResetFloorSnap) callbacks.onResetFloorSnap();
  });
  inputBallRadius.addEventListener('change', () => {
    const cm = Number.parseFloat(inputBallRadius.value);
    const clamped = Number.isFinite(cm) ? clamp(cm, 1, 50) : BALL_RADIUS_DEFAULT_CM;
    inputBallRadius.value = String(clamped);
  });
  btnExportPly.addEventListener('click', () => {
    if (callbacks.onExportPly) callbacks.onExportPly();
  });
  btnExportCalib.addEventListener('click', () => {
    if (callbacks.onExportCalib) callbacks.onExportCalib();
  });

  // --- Takes bindings ------------------------------------------------------
  btnDrawerRecord.addEventListener('click', () => {
    if (!btnDrawerRecord.disabled && callbacks.onToggleRecord) {
      callbacks.onToggleRecord(inputTakeName.value.trim());
    }
  });
  inputTakeName.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !btnDrawerRecord.disabled && btnDrawerRecord.dataset.recording !== 'true') {
      e.preventDefault();
      if (callbacks.onToggleRecord) callbacks.onToggleRecord(inputTakeName.value.trim());
    }
  });
  btnToggleLoop.addEventListener('click', () => {
    if (callbacks.onToggleLoop) callbacks.onToggleLoop();
  });
  btnToggleOverlayLive.addEventListener('click', () => {
    if (callbacks.onToggleOverlayLive) callbacks.onToggleOverlayLive();
  });
  btnRefreshTakes.addEventListener('click', () => {
    if (callbacks.onRefreshTakes) callbacks.onRefreshTakes();
  });

  // --- View / XR bindings --------------------------------------------------
  btnResetCamera.addEventListener('click', () => {
    if (callbacks.onResetCamera) callbacks.onResetCamera();
  });
  btnDrawerVr.addEventListener('click', () => {
    if (!btnDrawerVr.disabled && callbacks.onToggleVr) callbacks.onToggleVr();
  });
  btnXrAlign.addEventListener('click', () => {
    if (callbacks.onXrAlign) callbacks.onXrAlign();
  });
  btnXrAlignCancel.addEventListener('click', () => {
    if (callbacks.onXrAlignCancel) callbacks.onXrAlignCancel();
  });

  function emitXrOffset(nextPartial) {
    xrOffsetRad = { ...xrOffsetRad, ...nextPartial };
    updateXrOffsetMeta();
    if (callbacks.onXrOffsetInput) callbacks.onXrOffsetInput({ ...xrOffsetRad });
  }

  function bindXrAxis(slider, numInput, key, min, max, isYaw = false) {
    slider.addEventListener('input', () => {
      const v = Number.parseFloat(slider.value);
      if (!Number.isFinite(v)) return;
      updateRangeFill(slider);
      numInput.value = isYaw ? String(Math.round(v)) : v.toFixed(2);
      emitXrOffset({ [key]: isYaw ? v * DEG2RAD : v });
    });
    numInput.addEventListener('change', () => {
      const raw = Number.parseFloat(numInput.value);
      const v = Number.isFinite(raw) ? clamp(raw, min, max) : 0;
      numInput.value = isYaw ? String(Math.round(v)) : v.toFixed(2);
      slider.value = String(v);
      updateRangeFill(slider);
      emitXrOffset({ [key]: isYaw ? v * DEG2RAD : v });
    });
  }
  bindXrAxis(sliderXrX, inputXrX, 'x', -10, 10, false);
  bindXrAxis(sliderXrZ, inputXrZ, 'z', -10, 10, false);
  bindXrAxis(sliderXrYaw, inputXrYaw, 'yaw', -180, 180, true);

  btnXrOffsetReset.addEventListener('click', () => {
    if (callbacks.onXrOffsetReset) callbacks.onXrOffsetReset();
  });

  btnToggleFlashlight.addEventListener('click', () => {
    const next = !flashState.on;
    flashState.on = next;
    syncFlashlightUi();
    if (callbacks.onFlashlightToggle) callbacks.onFlashlightToggle(next);
  });

  function emitFlashOptions(partial) {
    flashState = { ...flashState, ...partial };
    if (flashState.innerDeg > flashState.outerDeg) {
      if ('innerDeg' in partial) flashState.outerDeg = flashState.innerDeg;
      else flashState.innerDeg = flashState.outerDeg;
    }
    syncFlashlightUi();
    if (callbacks.onFlashlightOptions) {
      callbacks.onFlashlightOptions({
        intensity: flashState.intensity,
        range: flashState.range,
        innerDeg: flashState.innerDeg,
        outerDeg: flashState.outerDeg,
        room: flashState.room,
      });
    }
  }
  sliderFlashIntensity.addEventListener('input', () => {
    const v = Number.parseFloat(sliderFlashIntensity.value);
    if (Number.isFinite(v)) emitFlashOptions({ intensity: v });
  });
  sliderFlashRange.addEventListener('input', () => {
    const v = Number.parseFloat(sliderFlashRange.value);
    if (Number.isFinite(v)) emitFlashOptions({ range: v });
  });
  sliderFlashInner.addEventListener('input', () => {
    const v = Number.parseFloat(sliderFlashInner.value);
    if (Number.isFinite(v)) emitFlashOptions({ innerDeg: v });
  });
  sliderFlashOuter.addEventListener('input', () => {
    const v = Number.parseFloat(sliderFlashOuter.value);
    if (Number.isFinite(v)) emitFlashOptions({ outerDeg: v });
  });
  sliderFlashRoom.addEventListener('input', () => {
    const v = Number.parseFloat(sliderFlashRoom.value);
    if (Number.isFinite(v)) emitFlashOptions({ room: v });
  });

  // --- Mobile bottom-sheet 3-rule OS nested-scroll dismissal ---------------
  function initSheetDragToClose() {
    let active = false;
    let source = null; // 'header' | 'body'
    let mode = 'idle'; // 'idle' | 'pending' | 'drag' | 'scroll' | 'ignore'
    let startX = 0;
    let startY = 0;
    let lastY = 0;
    let lastTime = 0;
    let velocityY = 0;
    let currentOffset = 0;

    function resetGesture() {
      active = false;
      source = null;
      mode = 'idle';
      currentOffset = 0;
      velocityY = 0;
    }

    function onTouchStart(e, from) {
      if (!open || !isMobileViewport() || e.touches.length !== 1) return;
      if (
        from === 'body' &&
        e.target instanceof Element &&
        e.target.closest('input[type="range"], select')
      ) {
        return;
      }
      const t = e.touches[0];
      active = true;
      source = from;
      startX = t.clientX;
      startY = t.clientY;
      lastY = t.clientY;
      lastTime = performance.now();
      velocityY = 0;
      currentOffset = 0;

      // Rule 2: if scrollTop > 1 when touch begins, lock strictly to native scroll.
      if (from === 'body' && scrollBody.scrollTop > 1) {
        mode = 'scroll';
      } else {
        mode = 'pending';
      }
    }

    function onTouchMove(e) {
      if (!active || !open || !isMobileViewport()) return;
      if (e.touches.length !== 1) {
        if (mode === 'drag') {
          drawer.classList.remove('is-dragging');
          drawer.style.transform = '';
        }
        resetGesture();
        return;
      }
      if (mode === 'scroll' || mode === 'ignore') return;

      const t = e.touches[0];
      const dx = t.clientX - startX;
      const dy = t.clientY - startY;
      const now = performance.now();

      if (mode === 'pending') {
        if (Math.hypot(dx, dy) < 4) return;
        if (source === 'header') {
          // Rule 1: dragging down on header/handle closes at any scroll position.
          if (dy > 0 && Math.abs(dy) >= Math.abs(dx)) {
            mode = 'drag';
            clearSheetCloseTimer();
            drawer.classList.remove('is-entering');
            drawer.classList.add('is-dragging');
          } else {
            mode = 'ignore';
            return;
          }
        } else if (dy > 0 && Math.abs(dy) >= Math.abs(dx) && scrollBody.scrollTop <= 1) {
          // Rule 3: at top (scrollTop <= 1), immediately claim downward drag.
          mode = 'drag';
          clearSheetCloseTimer();
          drawer.classList.remove('is-entering');
          drawer.classList.add('is-dragging');
        } else {
          // Upward or sideways move: lock strictly to native scrolling.
          mode = 'scroll';
          return;
        }
      }

      if (mode === 'drag') {
        if (e.cancelable) e.preventDefault();
        const dt = Math.max(1, now - lastTime);
        const instV = (t.clientY - lastY) / dt;
        velocityY = velocityY * 0.35 + instV * 0.65;
        lastY = t.clientY;
        lastTime = now;

        currentOffset = Math.max(0, dy);
        drawer.style.transform = `translate3d(0, ${currentOffset.toFixed(1)}px, 0)`;
      }
    }

    function onTouchEnd(e) {
      if (!active) return;
      const wasDragging = mode === 'drag';
      const offset = currentOffset;
      const vy = velocityY;
      const cancelled = e.type === 'touchcancel';
      resetGesture();

      if (!wasDragging) return;
      drawer.classList.remove('is-dragging');

      const shouldClose = !cancelled && (offset >= 90 || (offset > 24 && vy > 0.55));
      if (shouldClose) {
        if (prefersReducedMotion()) {
          setOpen(false, { notify: true });
          return;
        }
        drawer.style.transform = 'translate3d(0, 100%, 0)';
        clearSheetCloseTimer();
        sheetCloseTimer = window.setTimeout(() => {
          sheetCloseTimer = null;
          setOpen(false, { notify: true });
        }, 200);
      } else {
        drawer.style.transform = 'translate3d(0, 0, 0)';
        clearSheetCloseTimer();
        sheetCloseTimer = window.setTimeout(() => {
          sheetCloseTimer = null;
          if (open) drawer.style.transform = '';
        }, 210);
      }
    }

    drawer.addEventListener('animationend', (e) => {
      if (e.target === drawer) drawer.classList.remove('is-entering');
    });

    header.addEventListener('touchstart', (e) => onTouchStart(e, 'header'), { passive: true });
    header.addEventListener('touchmove', onTouchMove, { passive: false });
    header.addEventListener('touchend', onTouchEnd, { passive: true });
    header.addEventListener('touchcancel', onTouchEnd, { passive: true });

    scrollBody.addEventListener('touchstart', (e) => onTouchStart(e, 'body'), { passive: true });
    scrollBody.addEventListener('touchmove', onTouchMove, { passive: false });
    scrollBody.addEventListener('touchend', onTouchEnd, { passive: true });
    scrollBody.addEventListener('touchcancel', onTouchEnd, { passive: true });
  }

  initSheetDragToClose();

  // --- Sync methods --------------------------------------------------------
  function syncEnvRenderVisibility() {
    const isLive = lastState && lastState.source === 'live';
    const show = Boolean(isLive || lastEnvInfo.hasContent);
    envRenderRow.hidden = !show;
    const showWarn = Boolean(
      show &&
      lastState &&
      lastState.envRenderMode === 'mesh' &&
      lastEnvInfo.hasContent &&
      !lastEnvInfo.hasMesh
    );
    envRenderNote.hidden = !showWarn;
  }

  function syncState(state) {
    if (!state) return;
    lastState = { ...state };
    const isLive = state.source === 'live';

    for (const btn of renderButtons) {
      btn.setAttribute('aria-pressed', String(btn.dataset.renderMode === state.renderMode));
    }
    for (const btn of colorButtons) {
      btn.setAttribute('aria-pressed', String(btn.dataset.colorMode === state.colorMode));
    }
    for (const btn of beamButtons) {
      btn.setAttribute('aria-pressed', String(btn.dataset.beamStyle === state.beamStyle));
    }
    for (const btn of envRenderButtons) {
      btn.setAttribute('aria-pressed', String(btn.dataset.envRender === state.envRenderMode));
    }
    for (const btn of persistBlendButtons) {
      btn.setAttribute('aria-pressed', String(btn.dataset.persistBlend === state.persistBlend));
    }
    for (const btn of depthModeButtons) {
      btn.setAttribute('aria-pressed', String(btn.dataset.depthMode === state.depthMode));
    }
    for (const btn of unprojButtons) {
      btn.setAttribute('aria-pressed', String(btn.dataset.unprojection === state.unprojection));
    }
    for (const btn of toggleButtons) {
      btn.setAttribute('aria-pressed', String(Boolean(state[btn.dataset.toggle])));
    }

    btnToggleIrMode.setAttribute('aria-pressed', String(Boolean(state.irMode)));
    colorIrNote.hidden = !(isLive && state.colorMode === 'ir' && !state.irMode);

    // Primary context-relevant knob
    const rm = state.renderMode;
    fieldPointSize.hidden = !(rm === 'points' || rm === 'persist');
    fieldMeshTexture.hidden = rm !== 'mesh';
    fieldSplatScale.hidden = rm !== 'splats';
    fieldVoxelSize.hidden = rm !== 'voxels';

    // Render tuning panels
    for (const [modeKey, el] of Object.entries(tuningPanels)) {
      if (el) el.hidden = modeKey !== rm;
    }
    tuningDepthRamp.hidden = state.colorMode !== 'depth';

    const rmLabel = RENDER_MODE_LABELS[rm] || 'Points';
    const tuningMetaText = rm === 'mesh' && state.fusionEnabled ? 'Mesh \u00b7 Fusion' : rmLabel;
    if (renderTuningMeta.textContent !== tuningMetaText) {
      renderTuningMeta.textContent = tuningMetaText;
    }

    // Lighting meta
    const lightParts = [];
    if (state.spotlight) lightParts.push('Spotlight');
    if (state.shaded) lightParts.push('Shaded');
    if (lightParts.length === 0 && Math.abs((state.exposure ?? 1) - 1) >= 0.01) {
      lightParts.push(`Exp ${Number(state.exposure).toFixed(2)}`);
    }
    const lightText = lightParts.length > 0 ? lightParts.join(' + ') : 'Default';
    if (lightingMeta.textContent !== lightText) lightingMeta.textContent = lightText;

    // Sliders
    for (const ref of stateSliderRefs) {
      const v = Number(state[ref.key]);
      if (Number.isFinite(v)) setSliderUi(ref.input, ref.valEl, v, ref.fmt);
    }
    setSliderUi(sliderDepthMin, valDepthMin, Number(state.depthMinM), (v) => `${v.toFixed(2)} m`);
    setSliderUi(sliderDepthMax, valDepthMax, Number(state.depthMaxM), (v) => `${v.toFixed(2)} m`);

    // Source-specific sections
    sectionLivePolish.hidden = !isLive;
    liveGapSliders.hidden = !state.liveGapFill;
    if (btnPhotorealLive) {
      const photorealOn = Boolean(
        state.renderMode === 'mesh' &&
        state.colorMode === 'rgb' &&
        state.meshTextureEnabled !== false &&
        state.fusionEnabled &&
        state.liveGapFill &&
        state.liveExposureMatch !== false &&
        (state.avatarMode || 'off') === 'off'
      );
      btnPhotorealLive.setAttribute('aria-pressed', String(photorealOn));
    }
    btnToggleFloorCloud.hidden = isLive;
    rigDemoNote.hidden = isLive;
    sectionBackground.hidden = !isLive;
    rigLiveSensorMode.hidden = !isLive;
    rigDemoSensorMode.hidden = isLive;
    sectionDemoAccuracy.hidden = isLive;
    alignDemoNote.hidden = isLive;

    syncAlignButtonsEnabled();
    syncEnvRenderVisibility();
    updateParticlesMeta();

    // 3DGS Avatar, PC Depth Denoise, World Morph, Time Sculpt, Parallel Paths, Perspective UI sync
    const avMode = state.avatarMode || 'off';
    for (const btn of avatarModeButtons) {
      btn.setAttribute('aria-pressed', String(btn.dataset.avatarMode === avMode));
    }
    const avTier = state.avatarTier || 'auto';
    for (const btn of avatarTierButtons) {
      btn.setAttribute('aria-pressed', String(btn.dataset.avatarTier === avTier));
    }
    setSliderUi(sliderAvatarOpacity, valAvatarOpacity, Number(state.avatarOpacity ?? 1), (x) => `${Math.round(x * 100)}%`);
    setSliderUi(sliderAvatarBias, valAvatarBias, Number(state.avatarDepthBiasM ?? 0.018) * 1000, (x) => `${Math.round(x)} mm`);
    avatarBiasRow.hidden = avMode !== 'hybrid';
    avatarFitGroup.hidden = !isLive;
    syncAvatarMetaAndControls(isLive, avMode);

    btnPcDepthEnhance.hidden = !isLive;
    btnPcDepthEnhance.setAttribute('aria-pressed', String(pcDepthEnhanceOn));

    const wm = state.worldMorph || 'real';
    for (const btn of worldMorphButtons) {
      btn.setAttribute('aria-pressed', String(btn.dataset.worldMorph === wm));
    }
    const wmLabel = wm.charAt(0).toUpperCase() + wm.slice(1);
    if (worldMorphMeta.textContent !== wmLabel) worldMorphMeta.textContent = wmLabel;
    setSliderUi(sliderWorldMorph, valWorldMorph, Number(state.worldMorphAmount ?? 1), (x) => `${Math.round(x * 100)}%`);

    btnTimeTrailToggle.setAttribute('aria-pressed', String(Boolean(state.timeTrailEnabled)));
    btnTimeFreezeToggle.setAttribute('aria-pressed', String(Boolean(state.timeFreeze)));
    const ts = state.timeTrailStyle || 'hologram';
    for (const btn of trailStyleButtons) {
      btn.setAttribute('aria-pressed', String(btn.dataset.trailStyle === ts));
    }
    setSliderUi(sliderTrailGhosts, valTrailGhosts, Number(state.timeTrailGhosts ?? 6), (x) => String(Math.round(x)));
    setSliderUi(sliderTrailInterval, valTrailInterval, Number(state.timeTrailInterval ?? 0.35), (x) => `${x.toFixed(2)} s`);
    setSliderUi(sliderEchoSpeed, valEchoSpeed, Number(state.echoSpeed ?? 1), (x) => `${x.toFixed(2)}\u00d7`);
    setSliderUi(sliderEchoOpacity, valEchoOpacity, Number(state.echoOpacity ?? 0.78), (x) => `${Math.round(x * 100)}%`);
    updateTimeSculptMeta();

    const cc = Number(state.parallelCloneCount ?? 2);
    for (const btn of cloneCountButtons) {
      btn.setAttribute('aria-pressed', String(Number(btn.dataset.cloneCount) === cc));
    }
    const cs = state.parallelCloneStyle || 'hologram';
    for (const btn of cloneStyleButtons) {
      btn.setAttribute('aria-pressed', String(btn.dataset.cloneStyle === cs));
    }

    const pm = state.perspectiveMode || 'free';
    for (const btn of perspectiveButtons) {
      btn.setAttribute('aria-pressed', String(btn.dataset.perspective === pm));
    }
    const pmLabels = { free: 'Free', third_person: '3rd Person', dollhouse: 'Dollhouse', echo_eyes: 'Echo Eyes' };
    const pmText = pmLabels[pm] || 'Free';
    if (perspectiveMeta.textContent !== pmText) perspectiveMeta.textContent = pmText;
    setSliderUi(sliderDollhouseScale, valDollhouseScale, Number(state.dollhouseScale ?? 0.25), (x) => `${x.toFixed(2)}\u00d7`);
  }

  function updateTimeSculptMeta() {
    const parts = [];
    if (lastState && lastState.timeTrailEnabled) parts.push('Trails');
    if (lastState && lastState.timeFreeze) parts.push('Frozen');
    if (activeEchoCount > 0) parts.push(`${activeEchoCount} Echo${activeEchoCount === 1 ? '' : 'es'}`);
    const text = parts.length > 0 ? parts.join(' + ') : 'Off';
    if (timeSculptMeta.textContent !== text) timeSculptMeta.textContent = text;
  }

  function syncAvatarFitButton() {
    const isLive = Boolean(lastState && lastState.source === 'live');
    const hasTake = Boolean(selectAvatarTake.value);
    btnAvatarFit.disabled = !isLive || !avatarUi.canFit || Boolean(avatarUi.fitting) || !hasTake;
    const label = avatarUi.fitting ? 'Fitting...' : 'Fit';
    if (btnAvatarFit.textContent !== label) btnAvatarFit.textContent = label;
  }

  function syncAvatarTakeOptions() {
    const sig = lastTakes.map((t) => `${t.id}\0${t.name || ''}\0${t.has_skeleton ? 1 : 0}`).join('\n');
    if (sig === lastAvatarTakesSig) {
      syncAvatarFitButton();
      return;
    }
    lastAvatarTakesSig = sig;
    const prev = selectAvatarTake.value;
    selectAvatarTake.textContent = '';
    if (lastTakes.length === 0) {
      const opt = document.createElement('option');
      opt.value = '';
      opt.textContent = 'No saved takes';
      selectAvatarTake.appendChild(opt);
      selectAvatarTake.disabled = true;
      syncAvatarFitButton();
      return;
    }
    selectAvatarTake.disabled = false;
    let preferred = '';
    let hasPrev = false;
    for (const item of lastTakes) {
      const tid = String(item.id || '');
      if (!tid) continue;
      if (tid === prev) hasPrev = true;
      if (!preferred && item.has_skeleton) preferred = tid;
      const opt = document.createElement('option');
      opt.value = tid;
      opt.textContent = item.name || tid;
      selectAvatarTake.appendChild(opt);
    }
    if (hasPrev) {
      selectAvatarTake.value = prev;
    } else if (preferred) {
      selectAvatarTake.value = preferred;
    } else if (selectAvatarTake.options.length > 0) {
      selectAvatarTake.selectedIndex = 0;
    }
    syncAvatarFitButton();
  }

  function syncAvatarMetaAndControls(isLive, avMode) {
    const tierLabel = avatarUi.resolvedTier === 'standalone' ? 'Standalone' : 'High';
    let meta = 'Off';
    if (avMode === 'hybrid' || avMode === 'avatar') {
      const modeLabel = avMode === 'hybrid' ? 'Hybrid' : 'Avatar';
      if (avatarUi.loading) {
        meta = `${modeLabel} \u00b7 Loading`;
      } else if (avatarUi.loadedCount > 0) {
        meta = `${modeLabel} \u00b7 ${formatPointsShort(avatarUi.loadedCount)}`;
      } else {
        meta = `${modeLabel} \u00b7 ${tierLabel}`;
      }
    }
    if (avatarMeta.textContent !== meta) avatarMeta.textContent = meta;

    const items = Array.isArray(avatarUi.items) ? avatarUi.items : [];
    const sig = items.map((it) => `${it.id}\0${it.name || ''}`).join('\n');
    if (sig !== lastAvatarOptsSig) {
      lastAvatarOptsSig = sig;
      selectAvatar.textContent = '';
      if (items.length === 0) {
        const opt = document.createElement('option');
        opt.value = '';
        opt.textContent = isLive ? 'No avatars fitted yet' : 'Demo avatar unavailable';
        selectAvatar.appendChild(opt);
        selectAvatar.disabled = true;
      } else {
        selectAvatar.disabled = items.length <= 1 && !isLive;
        for (const it of items) {
          const opt = document.createElement('option');
          opt.value = String(it.id);
          opt.textContent = it.name || String(it.id);
          selectAvatar.appendChild(opt);
        }
      }
    } else if (items.length === 0) {
      const emptyLabel = isLive ? 'No avatars fitted yet' : 'Demo avatar unavailable';
      if (selectAvatar.options[0] && selectAvatar.options[0].textContent !== emptyLabel) {
        selectAvatar.options[0].textContent = emptyLabel;
      }
      selectAvatar.disabled = true;
    } else {
      selectAvatar.disabled = items.length <= 1 && !isLive;
    }

    const sel = avatarUi.selectedId || '';
    if (items.some((it) => String(it.id) === sel)) {
      if (selectAvatar.value !== sel) selectAvatar.value = sel;
    } else if (items.length === 0) {
      selectAvatar.value = '';
    }

    btnAvatarExportPly.hidden = !(isLive && avatarUi.canExportPly && Boolean(selectAvatar.value));
    setNoteEl(avatarStatusText, avatarUi.statusText || 'No avatar loaded.', avatarUi.statusTone || '');
    setNoteEl(avatarFitNote, avatarUi.fitNote || '', avatarUi.fitTone || '');
    syncAvatarFitButton();
  }

  function setAvatarUi(patch = {}) {
    if (!patch || typeof patch !== 'object') return;
    avatarUi = { ...avatarUi, ...patch };
    const isLive = Boolean(lastState && lastState.source === 'live');
    const avMode = (lastState && lastState.avatarMode) || 'off';
    avatarFitGroup.hidden = !isLive;
    syncAvatarMetaAndControls(isLive, avMode);
  }

  function setPcDepthEnhance(enabled) {
    pcDepthEnhanceOn = Boolean(enabled);
    btnPcDepthEnhance.setAttribute('aria-pressed', String(pcDepthEnhanceOn));
  }

  function setEchoStatus(count, note = '') {
    activeEchoCount = Math.max(0, count | 0);
    const txt = note || (activeEchoCount > 0
      ? `${activeEchoCount} active echo${activeEchoCount === 1 ? '' : 'es'} layered in room.`
      : 'No active echoes.');
    setNoteEl(echoStatusText, txt);
    updateTimeSculptMeta();
  }

  function setParallelPathsStatus(count, note = '') {
    activeCloneCount = Math.max(0, count | 0);
    const meta = activeCloneCount > 0 ? `${activeCloneCount} Active` : 'Idle';
    if (parallelPathsMeta.textContent !== meta) parallelPathsMeta.textContent = meta;
    const txt = note || (activeCloneCount > 0
      ? `${activeCloneCount} parallel clone${activeCloneCount === 1 ? '' : 's'} active.`
      : 'Press B or Fork Clones to branch counterfactual paths.');
    setNoteEl(parallelPathsStatus, txt);
  }

  function setRenderFallback(reason) {
    setNoteEl(renderFallbackNote, reason || '', reason ? 'warn' : '');
  }

  function setEnvInfo(info) {
    lastEnvInfo = {
      hasContent: Boolean(info && info.hasContent),
      hasMesh: Boolean(info && info.hasMesh),
      pointCount: info && Number.isFinite(info.pointCount) ? info.pointCount : 0,
    };
    syncEnvRenderVisibility();
  }

  function updateParticlesMeta() {
    const parts = [];
    if (subjectParticleOpts.enabled) parts.push('Subject');
    if (envParticleOpts.enabled) parts.push('Env');
    let text = 'Off';
    if (parts.length > 0) text = parts.join(' + ');
    else if (lastState && lastState.cloudAsParticles) text = 'Cloud dots';
    if (particlesMeta.textContent !== text) particlesMeta.textContent = text;
  }

  function syncParticleTuningUi() {
    const isEnv = particleTarget === 'env';
    const opts = isEnv ? envParticleOpts : subjectParticleOpts;
    particleTuningMeta.textContent = isEnv ? 'Env' : 'Subject';

    for (const btn of particleTargetButtons) {
      btn.setAttribute('aria-pressed', String(btn.dataset.particleTarget === particleTarget));
    }
    for (const btn of particleBlendButtons) {
      btn.setAttribute('aria-pressed', String(btn.dataset.particleBlend === opts.blend));
    }
    btnPtColorFromCloud.setAttribute('aria-pressed', String(Boolean(opts.colorFromCloud)));
    btnPtLighting.setAttribute('aria-pressed', String(Boolean(opts.lighting)));

    for (const ref of particleSliderRefs) {
      if (ref.key === 'size') {
        const nextMax = isEnv ? '4' : '1';
        if (ref.input.max !== nextMax) ref.input.max = nextMax;
      }
      const v = Number(opts[ref.key]);
      if (Number.isFinite(v)) setSliderUi(ref.input, ref.valEl, v, ref.fmt);
    }
  }

  function setParticleOptions(subjectOpts, envOpts, { supported = true } = {}) {
    if (subjectOpts) subjectParticleOpts = { ...subjectParticleOpts, ...subjectOpts };
    if (envOpts) envParticleOpts = { ...envParticleOpts, ...envOpts };
    particleSupported = supported !== false;

    particlesUnsupportedNote.hidden = particleSupported;
    btnSubjectParticles.disabled = !particleSupported;
    btnEnvParticles.disabled = !particleSupported;
    btnParticlePulse.disabled = !particleSupported;
    btnSubjectParticles.setAttribute('aria-pressed', String(Boolean(subjectParticleOpts.enabled)));
    btnEnvParticles.setAttribute('aria-pressed', String(Boolean(envParticleOpts.enabled)));

    const subPct = Math.round(clamp((subjectParticleOpts.density ?? 1) * 100, 1, 300));
    const envPct = Math.round(clamp((envParticleOpts.density ?? 1) * 100, 1, 300));
    setSliderUi(sliderSubjectDensity, valSubjectDensity, subPct, (v) => `${Math.round(v)}%`);
    setSliderUi(sliderEnvDensity, valEnvDensity, envPct, (v) => `${Math.round(v)}%`);

    updateParticlesMeta();
    syncParticleTuningUi();
  }

  function syncAlignButtonsEnabled() {
    const isLive = Boolean(lastState && lastState.source === 'live');
    const connected = isLive && lastConnState === 'connected';
    btnRoughAlign.disabled = !connected;
    btnFineAlign.disabled = !connected;
    btnDetectFloor.disabled = !isLive;
    btnPickFloor.disabled = !isLive;
    btnResetAlign.disabled = !connected;
    inputBallRadius.disabled = !isLive;
    if (!connected) disarmResetAlign();
  }

  function setRelayStatus({
    url = '',
    connState = 'disconnected',
    wireFormat = '',
    attempt = 0,
    kbps = null,
    isLive = false,
  } = {}) {
    lastConnState = connState;
    if (url && document.activeElement !== inputRelayUrl && inputRelayUrl.value !== url) {
      inputRelayUrl.value = url;
    }
    relayStatusDot.dataset.state = connState;

    const isActive = connState === 'connected' || connState === 'connecting' || connState === 'reconnecting';
    btnRelayConnect.textContent = isActive ? 'Disconnect' : 'Connect';

    let text = 'Disconnected';
    if (connState === 'connected') {
      const parts = ['Connected'];
      if (wireFormat) parts.push(String(wireFormat).toUpperCase());
      if (Number.isFinite(kbps) && kbps > 0) {
        parts.push(kbps >= 1024 ? `${(kbps / 1024).toFixed(1)} MB/s` : `${Math.round(kbps)} KB/s`);
      }
      text = parts.join(' \u00b7 ');
    } else if (connState === 'connecting') {
      text = 'Connecting...';
    } else if (connState === 'reconnecting') {
      text = attempt > 1 ? `Reconnecting (attempt ${attempt})...` : 'Reconnecting...';
    }
    if (relayStatusText.textContent !== text) relayStatusText.textContent = text;

    const canSend = isLive && connState === 'connected';
    btnCaptureBg.disabled = !canSend;
    btnClearBg.disabled = !canSend;
    sliderBgMargin.disabled = !canSend;
    sliderDenoise.disabled = !canSend;
    sliderErode.disabled = !canSend;
    selectDepthFov.disabled = !canSend;
    selectAlign.disabled = !canSend;
    selectColorRes.disabled = !canSend;
    selectFps.disabled = !canSend;
    btnToggleIrMode.disabled = !canSend;
    sliderIrGamma.disabled = !canSend;
    btnDrawerRecord.disabled = !canSend;
    inputTakeName.disabled = !canSend || btnDrawerRecord.dataset.recording === 'true';

    syncAlignButtonsEnabled();
  }

  function setLiveSettings({
    bgMargin = 60,
    denoise = 2,
    erode = 1,
    camera = null,
    irGamma = 0.7,
    irMode = false,
  } = {}) {
    setSliderUi(sliderBgMargin, valBgMargin, bgMargin, (v) => `${Math.round(v)} mm`);
    setSliderUi(sliderDenoise, valDenoise, denoise, (v) => String(Math.round(v)));
    setSliderUi(sliderErode, valErode, erode, (v) => `${Math.round(v)} px`);
    setSliderUi(sliderIrGamma, valIrGamma, irGamma, (v) => v.toFixed(2));
    btnToggleIrMode.setAttribute('aria-pressed', String(Boolean(irMode)));

    if (camera) {
      if (camera.depth_mode && selectDepthFov.value !== camera.depth_mode) {
        selectDepthFov.value = camera.depth_mode;
      }
      if (camera.align && selectAlign.value !== camera.align) {
        selectAlign.value = camera.align;
      }
      const cr = camera.color_resolution || '';
      if (selectColorRes.value !== cr) selectColorRes.value = cr;
      const fpsStr = camera.fps ? String(camera.fps) : '';
      if (selectFps.value !== fpsStr) selectFps.value = fpsStr;
    }
  }

  function setBackgroundStatus({
    countdownSec = 0,
    bgText = 'No background plate set.',
    bgTone = '',
    envText = '',
    envTone = '',
  } = {}) {
    const label = countdownSec > 0 ? `Cancel (${countdownSec}s)` : 'Capture Background';
    if (btnCaptureBg.textContent !== label) btnCaptureBg.textContent = label;
    btnCaptureBg.classList.toggle('is-confirm', countdownSec > 0);
    setNoteEl(bgStatusText, bgText || 'No background plate set.', bgTone);
    setNoteEl(envStatusText, envText || '', envTone);
  }

  function setCameras(items = [], { isLive = false, connected = false } = {}) {
    const list = Array.isArray(items) ? items : [];
    const seen = new Set();

    for (let i = 0; i < list.length; i++) {
      const item = list[i];
      const sid = Number(item.sensorId);
      if (!Number.isFinite(sid)) continue;
      seen.add(sid);

      let row = camRows.get(sid);
      if (!row) {
        const root = document.createElement('div');
        root.className = 'cam-row';
        root.dataset.sensorId = String(sid);

        const main = document.createElement('div');
        main.className = 'cam-row__main';

        const visBtn = document.createElement('button');
        visBtn.type = 'button';
        visBtn.className = 'hud-btn sensor-btn cam-vis-btn';
        const dot = document.createElement('span');
        dot.className = 'sensor-dot';
        dot.setAttribute('aria-hidden', 'true');
        const visLabel = document.createElement('span');
        visBtn.append(dot, visLabel);
        visBtn.addEventListener('click', () => {
          if (!visBtn.disabled && callbacks.onToggleSensor) callbacks.onToggleSensor(sid);
        });

        const meta = document.createElement('div');
        meta.className = 'cam-row__meta';
        const stateEl = document.createElement('span');
        stateEl.className = 'cam-row__state';
        const resEl = document.createElement('span');
        resEl.className = 'cam-row__res';
        meta.append(stateEl, resEl);

        const fpsEl = document.createElement('span');
        fpsEl.className = 'cam-row__fps';

        const gearBtn = document.createElement('button');
        gearBtn.type = 'button';
        gearBtn.className = 'icon-btn icon-btn--sm';
        gearBtn.setAttribute('aria-expanded', 'false');
        gearBtn.appendChild(createIcon('gear', 13));

        const adminRow = document.createElement('div');
        adminRow.className = 'cam-row__admin';
        adminRow.hidden = true;

        const adminBtns = document.createElement('div');
        adminBtns.className = 'opt-grid opt-grid--2';

        const restartBtn = document.createElement('button');
        restartBtn.type = 'button';
        restartBtn.className = 'opt-btn opt-btn--sm opt-btn--danger';
        restartBtn.textContent = 'Restart & Update';
        restartBtn.title = 'Restart the Kinect service on this node. Pulls latest code first (~10-20 s).';

        const rebootBtn = document.createElement('button');
        rebootBtn.type = 'button';
        rebootBtn.className = 'opt-btn opt-btn--sm opt-btn--danger';
        rebootBtn.textContent = 'Reboot';
        rebootBtn.title = 'Reboot this camera node. Pulls latest code on boot (~1-2 min).';

        const disarmRestart = attachTwoStepConfirm(
          restartBtn,
          'Restart & Update',
          'Confirm Restart?',
          () => {
            if (callbacks.onNodeAdmin) callbacks.onNodeAdmin(sid, 'restart');
          }
        );
        const disarmReboot = attachTwoStepConfirm(
          rebootBtn,
          'Reboot',
          'Confirm Reboot?',
          () => {
            if (callbacks.onNodeAdmin) callbacks.onNodeAdmin(sid, 'reboot');
          }
        );

        const adminNote = document.createElement('p');
        adminNote.className = 'status-note';
        adminNote.hidden = true;

        adminBtns.append(restartBtn, rebootBtn);
        adminRow.append(adminBtns, adminNote);

        gearBtn.addEventListener('click', () => {
          const next = gearBtn.getAttribute('aria-expanded') !== 'true';
          gearBtn.setAttribute('aria-expanded', String(next));
          adminRow.hidden = !next;
          if (!next) {
            disarmRestart();
            disarmReboot();
          }
        });

        main.append(visBtn, meta, fpsEl, gearBtn);
        root.append(main, adminRow);

        row = {
          root,
          visBtn,
          visLabel,
          stateEl,
          resEl,
          fpsEl,
          gearBtn,
          adminRow,
          restartBtn,
          rebootBtn,
          adminNote,
          disarmRestart,
          disarmReboot,
        };
        camRows.set(sid, row);
      }

      const hex = item.hex || getSensorStyle(item.slotIndex ?? sid).hex;
      const label = item.label || `K${sid}`;
      if (row.visBtn.style.getPropertyValue('--sensor-color') !== hex) {
        row.visBtn.style.setProperty('--sensor-color', hex);
      }
      if (row.visLabel.textContent !== label) row.visLabel.textContent = label;
      row.visBtn.disabled = Boolean(item.offline);
      row.visBtn.setAttribute('aria-pressed', String(!item.offline && item.visible !== false));
      row.visBtn.setAttribute('aria-label', `Toggle ${label} visibility`);
      row.visBtn.title = `Show or hide ${label}`;

      const stateText = item.statusText || (isLive ? 'Raw' : (item.role || 'Active'));
      if (row.stateEl.textContent !== stateText) row.stateEl.textContent = stateText;
      row.stateEl.classList.toggle('is-ok', item.statusTone === 'ok');
      row.stateEl.classList.toggle('is-warn', item.statusTone === 'warn');
      row.stateEl.classList.toggle('is-muted', item.statusTone === 'muted');

      const resParts = [];
      if (item.width > 0 && item.height > 0) {
        resParts.push(`${item.width}\u00d7${item.height}`);
      }
      if (!isLive && Number.isFinite(item.syncDelayUsec)) {
        resParts.push(formatSyncOffset(item.syncDelayUsec));
      } else if (isLive) {
        if (item.transport === 'usb') resParts.push('USB');
        if (item.syncRoleLabel) resParts.push(item.syncRoleLabel);
        if (item.magic) resParts.push(item.magic);
      }
      const resText = resParts.length > 0 ? resParts.join(' \u00b7 ') : '--';
      if (row.resEl.textContent !== resText) row.resEl.textContent = resText;

      const fpsText = Number.isFinite(item.fps) ? `${Math.round(item.fps)} fps` : '-- fps';
      if (row.fpsEl.textContent !== fpsText) row.fpsEl.textContent = fpsText;
      row.fpsEl.classList.toggle('is-stalled', isLive && (!Number.isFinite(item.fps) || item.fps <= 0));

      const isUsbNode = item.transport === 'usb';
      if (row.restartBtn) {
        const wantLbl = isUsbNode ? 'Restart USB' : 'Restart & Update';
        row.restartBtn.dataset.idleLabel = wantLbl;
        if (!row.restartBtn.classList.contains('is-confirm') && row.restartBtn.textContent !== wantLbl) {
          row.restartBtn.textContent = wantLbl;
        }
        row.restartBtn.title = isUsbNode
          ? 'Cleanly stop and reopen this locally attached USB Azure Kinect (~1-2 s).'
          : 'Restart the Kinect service on this node. Pulls latest code first (~10-20 s).';
      }
      if (row.rebootBtn) {
        row.rebootBtn.hidden = isUsbNode;
        row.rebootBtn.disabled = isUsbNode || !connected;
      }

      row.gearBtn.hidden = !isLive;
      row.gearBtn.setAttribute('aria-label', `Node admin for ${label}`);
      row.gearBtn.title = `Node admin for ${label}`;
      if (!isLive) {
        row.adminRow.hidden = true;
        row.gearBtn.setAttribute('aria-expanded', 'false');
        row.disarmRestart();
        row.disarmReboot();
      } else {
        if (item.expandAdmin && row.adminRow.hidden) {
          row.adminRow.hidden = false;
          row.gearBtn.setAttribute('aria-expanded', 'true');
        }
        row.restartBtn.disabled = !connected;
        row.rebootBtn.disabled = isUsbNode || !connected;
        if (!connected) {
          row.disarmRestart();
          row.disarmReboot();
        }
        setNoteEl(row.adminNote, item.adminDetail || '', item.adminTone || '');
      }

      const curAtIdx = camerasList.children[i];
      if (curAtIdx !== row.root) {
        camerasList.insertBefore(row.root, curAtIdx || null);
      }
    }

    for (const [sid, row] of Array.from(camRows.entries())) {
      if (!seen.has(sid)) {
        row.disarmRestart();
        row.disarmReboot();
        row.root.remove();
        camRows.delete(sid);
      }
    }

    camerasEmpty.hidden = camRows.size > 0;
    camerasEmpty.textContent = isLive ? 'Waiting for sensors...' : 'No demo sensors loaded.';
  }

  function setSyncRestartState({
    visible = false,
    connected = false,
    busy = false,
    text = '',
    tone = '',
  } = {}) {
    if (rigSyncActions) {
      rigSyncActions.hidden = !visible;
    }
    const disabled = !connected || busy;
    if (btnSyncRestartRig) {
      btnSyncRestartRig.disabled = disabled;
      btnSyncRestartRig.textContent = busy ? 'Syncing Rig...' : 'Sync Restart Rig';
    }
    if (btnSyncRebootRig) {
      btnSyncRebootRig.disabled = disabled;
      if (disabled) disarmSyncReboot();
    }
    if (syncRestartNote) {
      setNoteEl(syncRestartNote, visible ? (text || '') : '', tone);
    }
  }

  function setDemoAccuracy({
    surfaceRms = null,
    totalRms = null,
    maxErr = null,
    activePoints = null,
    lutReproj = undefined,
    lutReprojTitle = '',
    syncDelay = undefined,
    opticalTilt = undefined,
    rgbBaseline = undefined,
  } = {}) {
    if (activePoints === 0) {
      statSurfaceRms.textContent = '0.0 mm';
      statSurfaceRms.removeAttribute('title');
      statMaxErr.textContent = '0.0 mm';
    } else if (surfaceRms !== null || maxErr !== null) {
      statSurfaceRms.textContent = Number.isFinite(surfaceRms) ? `${surfaceRms.toFixed(1)} mm` : '--';
      if (Number.isFinite(totalRms)) {
        statSurfaceRms.title = `Total RMS (all visible points): ${totalRms.toFixed(1)} mm`;
      } else {
        statSurfaceRms.removeAttribute('title');
      }
      statMaxErr.textContent = Number.isFinite(maxErr) ? `${maxErr.toFixed(1)} mm` : '--';
    }
    if (lutReproj !== undefined) {
      statLutReproj.textContent = lutReproj;
      if (lutReprojTitle) statLutReproj.title = lutReprojTitle;
      else statLutReproj.removeAttribute('title');
    }
    if (syncDelay !== undefined) statSyncDelay.textContent = syncDelay;
    if (opticalTilt !== undefined) statOpticalTilt.textContent = opticalTilt;
    if (rgbBaseline !== undefined) statRgbBaseline.textContent = rgbBaseline;
  }

  function getBallRadiusMeters() {
    const cm = Number.parseFloat(inputBallRadius.value);
    const validCm = Number.isFinite(cm) && cm > 0 ? clamp(cm, 1, 50) : BALL_RADIUS_DEFAULT_CM;
    return validCm / 100;
  }

  function setHasFloorSnap(hasSnap, isLive = true) {
    btnResetFloorSnap.hidden = !(isLive && hasSnap);
  }

  function setPickFloorActive(active) {
    btnPickFloor.setAttribute('aria-pressed', String(Boolean(active)));
  }

  function setAvatarGuideState({ active = false, text = '', tone = '' } = {}) {
    if (btnAvatarGuidedCapture) {
      btnAvatarGuidedCapture.setAttribute('aria-pressed', String(Boolean(active)));
      btnAvatarGuidedCapture.textContent = active ? 'Cancel Guided Capture' : 'Guided Capture';
    }
    if (avatarGuideNote) {
      const msg = String(text || '');
      avatarGuideNote.textContent = msg;
      avatarGuideNote.hidden = !msg;
      avatarGuideNote.dataset.tone = tone || '';
    }
  }

  function setFloorStatus(text, tone = '') {
    setNoteEl(floorStatusText, text, tone);
  }

  function setCalibLocks({
    isLive = false,
    sensors = [],
    lockedIds = [],
    calibratedIds = [],
    disabled = false,
  } = {}) {
    if (!calibLockSection || !calibLockGrid || !calibLockSummary) return;
    const list = Array.isArray(sensors) ? sensors : [];
    const lockedSet = new Set((lockedIds || []).map(Number).filter(Number.isFinite));
    const calibSet = new Set((calibratedIds || []).map(Number).filter(Number.isFinite));

    if (!isLive || list.length < 2 || calibSet.size === 0) {
      calibLockSection.hidden = true;
      calibLockGrid.textContent = '';
      btnRoughAlign.textContent = 'Rough Align';
      btnFineAlign.textContent = 'Fine Align';
      return;
    }

    const activeLocked = [];
    const unlocked = [];
    const frag = document.createDocumentFragment();
    for (const item of list) {
      const sid = Number(item.sensorId);
      if (!Number.isFinite(sid)) continue;
      const isCalib = calibSet.has(sid);
      const isLocked = isCalib && lockedSet.has(sid);
      const label = item.label || `K${sid}`;
      if (isLocked) activeLocked.push(label);
      else unlocked.push(label);

      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'calib-lock-btn';
      btn.dataset.sensorId = String(sid);
      btn.setAttribute('aria-pressed', String(isLocked));
      btn.disabled = disabled || !isCalib;
      btn.title = !isCalib
        ? `${label} is not calibrated yet (align it first before locking).`
        : isLocked
          ? `${label} is locked as a fixed anchor. Click to unlock.`
          : `Lock ${label} in place so alignment only moves unlocked cameras.`;

      const dot = document.createElement('span');
      dot.className = 'sensor-dot';
      dot.setAttribute('aria-hidden', 'true');
      dot.style.setProperty('--sensor-color', item.hex || getSensorStyle(sid).hex);

      const lbl = document.createElement('span');
      lbl.textContent = label;

      const tag = document.createElement('span');
      tag.className = 'calib-lock-btn__tag';
      tag.textContent = isLocked ? 'Locked' : (isCalib ? 'Free' : 'Raw');

      btn.append(dot, lbl, tag);
      btn.addEventListener('click', () => {
        if (!btn.disabled && callbacks.onToggleCalibLock) {
          callbacks.onToggleCalibLock(sid);
        }
      });
      frag.appendChild(btn);
    }

    calibLockGrid.textContent = '';
    calibLockGrid.appendChild(frag);
    calibLockSection.hidden = false;

    if (activeLocked.length > 0 && unlocked.length > 0) {
      calibLockSummary.textContent = `Align ${unlocked.join(', ')} -> ${activeLocked.join(', ')}`;
      calibLockSummary.classList.add('is-active');
      const targetSuffix = unlocked.length <= 2 ? ` (${unlocked.join(', ')})` : '';
      btnRoughAlign.textContent = `Rough Align${targetSuffix}`;
      btnFineAlign.textContent = `Fine Align${targetSuffix}`;
    } else if (activeLocked.length > 0 && unlocked.length === 0) {
      calibLockSummary.textContent = 'Unlock at least 1 camera';
      calibLockSummary.classList.add('is-active');
      btnRoughAlign.textContent = 'Rough Align';
      btnFineAlign.textContent = 'Fine Align';
    } else {
      calibLockSummary.textContent = 'All cameras free';
      calibLockSummary.classList.remove('is-active');
      btnRoughAlign.textContent = 'Rough Align';
      btnFineAlign.textContent = 'Fine Align';
    }
  }

  function setCalibDisplay({
    text = 'No rig calibration active.',
    tone = '',
    rows = [],
    unsolvedNote = '',
  } = {}) {
    setNoteEl(calibStatusText, text || 'No rig calibration active.', tone);
    setNoteEl(calibUnsolvedNote, unsolvedNote || '', unsolvedNote ? 'warn' : '');

    if (!Array.isArray(rows) || rows.length === 0) {
      calibSensorList.hidden = true;
      calibSensorList.textContent = '';
      return;
    }

    const frag = document.createDocumentFragment();
    for (const r of rows) {
      const rowEl = document.createElement('div');
      rowEl.className = 'calib-sensor-row';

      const idEl = document.createElement('span');
      idEl.className = 'calib-sensor-row__id';
      const sDot = document.createElement('span');
      sDot.className = 'sensor-dot';
      sDot.setAttribute('aria-hidden', 'true');
      sDot.style.setProperty('--sensor-color', r.hex || getSensorStyle(r.sensorId).hex);
      const sLabel = document.createElement('span');
      sLabel.textContent = r.label || `K${r.sensorId}`;
      idEl.append(sDot, sLabel);

      const stateEl = document.createElement('span');
      stateEl.className = 'calib-sensor-row__state';
      if (r.kind === 'locked') stateEl.classList.add('is-locked');
      else if (r.kind === 'still') stateEl.classList.add('is-still');
      else if (r.kind === 'captured') stateEl.classList.add('is-captured');
      else if (r.kind === 'warn') stateEl.classList.add('is-warn');

      if (r.dotState) {
        const stDot = document.createElement('span');
        stDot.className = 'status-dot';
        stDot.dataset.state = r.dotState;
        stDot.setAttribute('aria-hidden', 'true');
        stateEl.appendChild(stDot);
      }
      const stText = document.createElement('span');
      stText.textContent = r.text;
      stateEl.appendChild(stText);

      rowEl.append(idEl, stateEl);
      frag.appendChild(rowEl);
    }
    calibSensorList.textContent = '';
    calibSensorList.appendChild(frag);
    calibSensorList.hidden = false;
  }

  function formatTierLabel(tier) {
    return TIER_LABELS[tier] || (tier ? String(tier) : 'Calibration');
  }

  function setIntrinsicsEntries(entries = [], { canExportCalib = true } = {}) {
    lastIntrinsicsEntries = Array.isArray(entries) ? entries : [];
    btnExportCalib.disabled = !canExportCalib;

    const n = lastIntrinsicsEntries.length;
    intrinsicsMeta.textContent = n > 0
      ? `${n} ${n === 1 ? 'unit' : 'units'} \u00b7 Brown-Conrady`
      : 'None';

    if (n === 0) {
      activeIntrinsicsSid = null;
      intrinsicsCamGrid.textContent = '';
      intrinsicsCamGrid.hidden = true;
      intrinsicsList.textContent = '';
      intrinsicsEmpty.hidden = false;
      lastIntrinsicsRenderKey = '';
      return;
    }

    if (!lastIntrinsicsEntries.some((e) => e.sensorId === activeIntrinsicsSid)) {
      activeIntrinsicsSid = lastIntrinsicsEntries[0].sensorId;
    }
    renderIntrinsics(false);
  }

  function renderIntrinsics(force = false) {
    const entries = lastIntrinsicsEntries;
    if (!entries.length) return;
    const entry = entries.find((e) => e.sensorId === activeIntrinsicsSid) || entries[0];
    activeIntrinsicsSid = entry.sensorId;

    const idsKey = entries.map((e) => `${e.sensorId}:${e.label}:${e.hex}`).join(',');
    const renderKey = `${idsKey}|${entry.sensorId}|${entry.signature || ''}`;
    if (!force && renderKey === lastIntrinsicsRenderKey) return;
    lastIntrinsicsRenderKey = renderKey;

    intrinsicsEmpty.hidden = true;
    intrinsicsCamGrid.hidden = false;
    intrinsicsCamGrid.textContent = '';
    for (const e of entries) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'opt-btn cal-cam-btn';
      btn.style.setProperty('--sensor-color', e.hex || getSensorStyle(e.sensorId).hex);
      btn.setAttribute('aria-pressed', String(e.sensorId === activeIntrinsicsSid));
      const dot = document.createElement('span');
      dot.className = 'sensor-dot';
      dot.setAttribute('aria-hidden', 'true');
      const lbl = document.createElement('span');
      lbl.textContent = e.label || `K${e.sensorId}`;
      btn.append(dot, lbl);
      btn.addEventListener('click', () => {
        activeIntrinsicsSid = e.sensorId;
        renderIntrinsics(true);
      });
      intrinsicsCamGrid.appendChild(btn);
    }

    const d = entry.depth || {};
    const dist = Array.isArray(d.dist) ? d.dist : [];
    const rows = [];
    if (entry.serial) rows.push(['serial', entry.serial]);
    rows.push(['resolution', d.w > 0 && d.h > 0 ? `${d.w}\u00d7${d.h}` : '--']);
    rows.push(['fx', Number.isFinite(d.fx) ? `${d.fx.toFixed(3)} px` : '--']);
    rows.push(['fy', Number.isFinite(d.fy) ? `${d.fy.toFixed(3)} px` : '--']);
    rows.push(['cx', Number.isFinite(d.cx) ? `${d.cx.toFixed(3)} px` : '--']);
    rows.push(['cy', Number.isFinite(d.cy) ? `${d.cy.toFixed(3)} px` : '--']);
    rows.push(['k1', formatCoeff(dist[0])]);
    rows.push(['k2', formatCoeff(dist[1])]);
    rows.push(['k3', formatCoeff(dist[4])]);
    rows.push(['k4', formatCoeff(dist[5])]);
    rows.push(['k5', formatCoeff(dist[6])]);
    rows.push(['k6', formatCoeff(dist[7])]);
    rows.push(['p1', formatCoeff(dist[2])]);
    rows.push(['p2', formatCoeff(dist[3])]);
    if (Number.isFinite(d.metricRadius)) {
      rows.push(['metric_radius', d.metricRadius.toFixed(4)]);
    }
    rows.push(['LUT reproj', formatReprojErr(entry.maxReprojErrPx)]);
    if (entry.color && entry.color.w > 0 && entry.color.h > 0) {
      rows.push(['color', `${entry.color.w}\u00d7${entry.color.h}`]);
    }
    rows.push([
      'extrinsic',
      isIdentityRt(entry.extrinsic) ? 'identity' : formatVec3(entry.extrinsic.t, 1000, 1, 'mm'),
    ]);
    rows.push([
      'rig',
      isIdentityRt(entry.rig) ? 'identity' : formatVec3(entry.rig.t, 1, 2, 'm'),
    ]);

    const frag = document.createDocumentFragment();
    for (const [k, v] of rows) {
      const row = document.createElement('div');
      row.className = 'kv-row';
      const dt = document.createElement('dt');
      dt.textContent = k;
      const dd = document.createElement('dd');
      dd.textContent = v;
      dd.title = v;
      row.append(dt, dd);
      frag.appendChild(row);
    }
    intrinsicsList.textContent = '';
    intrinsicsList.appendChild(frag);
  }

  // --- Takes sync ----------------------------------------------------------
  function setRecordUi({ recording = false, canRecord = false, statusText = '', statusTone = '', loop = true, overlayLive = false } = {}) {
    btnDrawerRecord.dataset.recording = String(Boolean(recording));
    btnDrawerRecord.disabled = !canRecord;
    btnDrawerRecordLabel.textContent = recording ? 'Stop Recording' : 'Start Recording';
    inputTakeName.disabled = !canRecord || recording;
    btnToggleLoop.setAttribute('aria-pressed', String(Boolean(loop)));
    btnToggleOverlayLive.setAttribute('aria-pressed', String(Boolean(overlayLive)));
    setNoteEl(recordStatusText, statusText, statusTone);
  }

  function clearTakeName() {
    inputTakeName.value = '';
  }

  function getTakeName() {
    return inputTakeName.value.trim();
  }

  function clearConfirmDelete() {
    if (confirmDeleteTimer !== null) {
      window.clearTimeout(confirmDeleteTimer);
      confirmDeleteTimer = null;
    }
    confirmDeleteId = null;
  }

  function setRecordings(items, playbackInfo = null, emptyText = 'No recordings yet.') {
    if (Array.isArray(items)) {
      lastTakes = items;
      syncAvatarTakeOptions();
    }
    if (playbackInfo) lastTakePlayback = { ...lastTakePlayback, ...playbackInfo };

    if (confirmDeleteId && !lastTakes.some((t) => t.id === confirmDeleteId)) {
      clearConfirmDelete();
    }

    takesList.textContent = '';
    if (lastTakes.length === 0) {
      takesEmpty.textContent = emptyText;
      takesEmpty.hidden = false;
      return;
    }
    takesEmpty.hidden = true;

    const { activeId, loadingId, playing, paused, particleIds, canDelete } = lastTakePlayback;
    const frag = document.createDocumentFragment();

    for (const item of lastTakes) {
      const id = item.id;
      const displayName = item.name || id;
      const isActive = activeId === id;
      const isLoading = loadingId === id;
      const isPlaying = isActive && playing && !paused;
      const partsOn = Boolean(particleIds && particleIds.has(id));

      const row = document.createElement('div');
      row.className = 'take-row';
      if (isActive || isLoading) row.classList.add('is-active');

      const head = document.createElement('div');
      head.className = 'take-row__head';

      const nameEl = document.createElement('span');
      nameEl.className = 'take-row__name';
      nameEl.textContent = displayName;
      nameEl.title = displayName;

      const actions = document.createElement('div');
      actions.className = 'take-row__actions';

      // Play / Pause
      const playBtn = document.createElement('button');
      playBtn.type = 'button';
      playBtn.className = 'icon-btn icon-btn--xs';
      playBtn.dataset.playing = String(isPlaying);
      playBtn.disabled = isLoading;
      const playLabel = isLoading
        ? `Loading ${displayName}`
        : isPlaying
          ? `Pause ${displayName}`
          : isActive
            ? `Resume ${displayName}`
            : `Play ${displayName}`;
      playBtn.setAttribute('aria-label', playLabel);
      playBtn.title = isPlaying
        ? 'Pause playback'
        : isActive
          ? 'Resume playback'
          : 'Play take alongside the live stream';
      const stack = document.createElement('span');
      stack.className = 'icon-stack';
      stack.setAttribute('aria-hidden', 'true');
      stack.append(createIcon('pause', 15), createIcon('play', 15));
      playBtn.appendChild(stack);
      playBtn.addEventListener('click', () => {
        if (!isActive) {
          if (callbacks.onPlayTake) callbacks.onPlayTake(item);
        } else if (isPlaying) {
          if (callbacks.onPauseTake) callbacks.onPauseTake();
        } else if (callbacks.onResumeTake) {
          callbacks.onResumeTake();
        }
      });

      // Stop
      const stopBtn = document.createElement('button');
      stopBtn.type = 'button';
      stopBtn.className = 'icon-btn icon-btn--xs';
      stopBtn.disabled = !isActive && !isLoading;
      stopBtn.setAttribute('aria-label', `Stop ${displayName}`);
      stopBtn.title = 'Stop playback and clear take from scene';
      stopBtn.appendChild(createIcon('stop', 12));
      stopBtn.addEventListener('click', () => {
        if (!stopBtn.disabled && callbacks.onStopTake) callbacks.onStopTake();
      });

      // Per-take particles toggle
      const partsBtn = document.createElement('button');
      partsBtn.type = 'button';
      partsBtn.className = 'icon-btn icon-btn--xs';
      partsBtn.setAttribute('aria-pressed', String(partsOn));
      partsBtn.setAttribute('aria-label', `Toggle particles for ${displayName}`);
      partsBtn.title = 'Toggle particles for this take (mirrors live subject particle settings)';
      partsBtn.appendChild(createIcon('sparkle', 13));
      partsBtn.addEventListener('click', () => {
        if (callbacks.onToggleTakeParticles) callbacks.onToggleTakeParticles(item, !partsOn);
      });

      // Delete (inline two-step confirm)
      const delBtn = document.createElement('button');
      delBtn.type = 'button';
      delBtn.className = 'icon-btn icon-btn--xs icon-btn--danger';
      delBtn.disabled = !canDelete;
      delBtn.setAttribute('aria-label', `Delete ${displayName}`);
      delBtn.title = canDelete
        ? 'Delete recording from relay'
        : 'Connect to the relay to delete recordings';
      delBtn.appendChild(createIcon('trash', 13));
      delBtn.addEventListener('click', () => {
        if (delBtn.disabled) return;
        clearConfirmDelete();
        confirmDeleteId = id;
        confirmDeleteTimer = window.setTimeout(() => {
          confirmDeleteId = null;
          confirmDeleteTimer = null;
          setRecordings(null, null, emptyText);
        }, CONFIRM_TIMEOUT_MS);
        setRecordings(null, null, emptyText);
      });

      actions.append(playBtn, stopBtn, partsBtn, delBtn);
      head.append(nameEl, actions);

      // Meta line
      const metaEl = document.createElement('div');
      metaEl.className = 'take-row__meta';
      const parts = [];
      if (Number.isFinite(item.duration)) parts.push(formatDurationMmSs(item.duration));
      if (Number.isFinite(item.frames)) parts.push(`${item.frames}f`);
      if (Number.isFinite(item.bytes)) parts.push(formatBytesMb(item.bytes));
      if (Array.isArray(item.sensors) && item.sensors.length > 0) {
        parts.push(`${item.sensors.length} ${item.sensors.length === 1 ? 'cam' : 'cams'}`);
      }
      if (Array.isArray(item.wire_formats) && item.wire_formats.length > 0) {
        parts.push(item.wire_formats.join('/'));
      }
      if (item.format === 'CPR2') {
        parts.push('CPR2');
      }
      metaEl.appendChild(document.createTextNode(parts.join(' \u00b7 ')));
      if (takeMissingCalib(item)) {
        if (parts.length > 0) metaEl.appendChild(document.createTextNode(' \u00b7 '));
        const warn = document.createElement('span');
        warn.className = 'take-row__warn';
        warn.textContent = 'Missing calib';
        warn.title = 'This depth take has no saved calibration; live sensor calibration will be used as fallback if available.';
        metaEl.appendChild(warn);
      }

      row.append(head, metaEl);

      if (confirmDeleteId === id && canDelete) {
        const confirmRow = document.createElement('div');
        confirmRow.className = 'take-row__confirm';
        const prompt = document.createElement('span');
        prompt.textContent = 'Delete permanently?';
        const cActions = document.createElement('div');
        cActions.className = 'take-row__confirm-actions';

        const yesBtn = document.createElement('button');
        yesBtn.type = 'button';
        yesBtn.className = 'opt-btn opt-btn--sm is-confirm';
        yesBtn.textContent = 'Delete';
        yesBtn.addEventListener('click', () => {
          clearConfirmDelete();
          if (callbacks.onDeleteTake) callbacks.onDeleteTake(item);
        });

        const noBtn = document.createElement('button');
        noBtn.type = 'button';
        noBtn.className = 'opt-btn opt-btn--sm';
        noBtn.textContent = 'Cancel';
        noBtn.addEventListener('click', () => {
          clearConfirmDelete();
          setRecordings(null, null, emptyText);
        });

        cActions.append(yesBtn, noBtn);
        confirmRow.append(prompt, cActions);
        row.appendChild(confirmRow);
      }

      frag.appendChild(row);
    }

    takesList.appendChild(frag);
  }

  // --- View / XR sync ------------------------------------------------------
  function setCameraPresets(presets = [], currentPreset = activePreset) {
    activePreset = currentPreset;
    const list = Array.isArray(presets) ? presets : [];
    const key = list.map((p) => `${p.id}:${p.label}`).join('|');
    if (key !== lastPresetKey) {
      lastPresetKey = key;
      cameraPresetGrid.textContent = '';
      presetButtons = list.map((preset) => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'opt-btn';
        btn.dataset.preset = preset.id;
        btn.textContent = preset.label;
        btn.setAttribute('aria-pressed', String(preset.id === activePreset));
        btn.addEventListener('click', () => {
          if (callbacks.onSelectPreset) callbacks.onSelectPreset(preset.id);
        });
        cameraPresetGrid.appendChild(btn);
        return btn;
      });
    } else {
      setActivePreset(activePreset);
    }
  }

  function setActivePreset(presetId) {
    activePreset = presetId || null;
    for (const btn of presetButtons) {
      btn.setAttribute('aria-pressed', String(btn.dataset.preset === activePreset));
    }
  }

  function setXrState({ supported = false, presenting = false, alignActive = false, statusText = null } = {}) {
    btnDrawerVr.hidden = !supported && !presenting;
    btnDrawerVr.textContent = presenting ? 'Exit VR' : 'Enter VR';
    btnDrawerVr.setAttribute('aria-pressed', String(Boolean(presenting)));
    xrUnsupportedNote.hidden = supported || presenting;

    btnXrAlign.textContent = alignActive ? 'Finish Align' : 'XR Rough Align';
    btnXrAlign.setAttribute('aria-pressed', String(Boolean(alignActive)));
    btnXrAlign.disabled = !supported && !presenting;
    btnXrAlignCancel.hidden = !alignActive;

    if (statusText !== null && statusText !== undefined && statusText !== '') {
      setNoteEl(xrAlignStatus, statusText);
    }
  }

  function updateXrOffsetMeta() {
    const x = Number.isFinite(xrOffsetRad.x) ? xrOffsetRad.x : 0;
    const z = Number.isFinite(xrOffsetRad.z) ? xrOffsetRad.z : 0;
    const yawDeg = Number.isFinite(xrOffsetRad.yaw) ? Math.round(xrOffsetRad.yaw * RAD2DEG) : 0;
    const text = `${x.toFixed(2)}, ${z.toFixed(2)} m \u00b7 ${yawDeg}\u00b0`;
    if (xrOffsetMeta.textContent !== text) xrOffsetMeta.textContent = text;
  }

  function setXrOffset(offset) {
    if (!offset || typeof offset !== 'object') return;
    const x = Number.isFinite(offset.x) ? offset.x : 0;
    const y = Number.isFinite(offset.y) ? offset.y : 0;
    const z = Number.isFinite(offset.z) ? offset.z : 0;
    const yaw = Number.isFinite(offset.yaw) ? offset.yaw : 0;
    xrOffsetRad = { x, y, z, yaw };

    const yawDeg = clamp(Math.round(yaw * RAD2DEG), -180, 180);
    sliderXrX.value = String(clamp(x, -10, 10));
    updateRangeFill(sliderXrX);
    if (document.activeElement !== inputXrX) inputXrX.value = x.toFixed(2);

    sliderXrZ.value = String(clamp(z, -10, 10));
    updateRangeFill(sliderXrZ);
    if (document.activeElement !== inputXrZ) inputXrZ.value = z.toFixed(2);

    sliderXrYaw.value = String(yawDeg);
    updateRangeFill(sliderXrYaw);
    if (document.activeElement !== inputXrYaw) inputXrYaw.value = String(yawDeg);

    updateXrOffsetMeta();
  }

  function syncFlashlightUi() {
    btnToggleFlashlight.setAttribute('aria-pressed', String(Boolean(flashState.on)));
    flashlightMeta.textContent = flashState.on ? 'On' : 'Off';
    setSliderUi(sliderFlashIntensity, valFlashIntensity, flashState.intensity, (v) => v.toFixed(1));
    setSliderUi(sliderFlashRange, valFlashRange, flashState.range, (v) => `${v.toFixed(1)} m`);
    setSliderUi(sliderFlashInner, valFlashInner, flashState.innerDeg, (v) => `${Math.round(v)}\u00b0`);
    setSliderUi(sliderFlashOuter, valFlashOuter, flashState.outerDeg, (v) => `${Math.round(v)}\u00b0`);
    setSliderUi(sliderFlashRoom, valFlashRoom, flashState.room, (v) => v.toFixed(2));
  }

  function setFlashlightOn(on) {
    flashState.on = Boolean(on);
    syncFlashlightUi();
  }

  // Initialize range fills for sliders with initial defaults.
  setParticleOptions(subjectParticleOpts, envParticleOpts, { supported: true });
  setXrOffset(xrOffsetRad);
  syncFlashlightUi();
  setLiveSettings();

  return {
    setOpen,
    isOpen: () => open,
    setTab,
    getTab: () => activeTab,
    handleResize,
    syncState,
    setRenderFallback,
    setEnvInfo,
    setParticleOptions,
    setRelayStatus,
    setLiveSettings,
    setBackgroundStatus,
    setCameras,
    setSyncRestartState,
    setDemoAccuracy,
    getBallRadiusMeters,
    setHasFloorSnap,
    setPickFloorActive,
    setAvatarGuideState,
    setFloorStatus,
    setCalibLocks,
    setCalibDisplay,
    formatTierLabel,
    setIntrinsicsEntries,
    setRecordUi,
    clearTakeName,
    getTakeName,
    setRecordings,
    setCameraPresets,
    setActivePreset,
    setXrState,
    setXrOffset,
    setFlashlightOn,
    setAvatarUi,
    setPcDepthEnhance,
    setEchoStatus,
    setParallelPathsStatus,
    getRelayUrlInput: () => inputRelayUrl.value.trim(),
  };
}
