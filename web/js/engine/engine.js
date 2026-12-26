// Unified pure WebGL2 HDR rendering engine for Crypt.
// Connects offline K4AS demo playback, live 1..N CPV1/CPV2/CPV3 relay streams,
// simultaneous CPR1 playback, frozen environment plates, GPU particle fields,
// 4-layer optical beaming, 3D overlays, floor-plane snapping, and WebXR.
// Zero external dependencies.

import {
  clamp,
  v3Add,
  v3Sub,
  v3Scale,
  v3Dot,
  v3Cross,
  v3Len,
  v3Norm,
  v3Lerp,
  v3IsFinite,
  m4Identity,
  m4Clone,
  m4Mul,
  m4Perspective,
  m4LookAt,
  m4TransformPoint,
  m4TransformDir,
  m4InvertRigid,
  m4Invert,
  m3FromRowMajor,
  m3FromM4,
  m4FromRtRowMajor,
  composeDepthToWorld,
  composeGridToWorld,
  parseRotationMode,
  normalizeRotationCw,
  rotationFromGravityView,
  gravityViewForRotation,
  rollPoseForRotation,
  effectiveGravityView,
} from './math3d.js';

import {
  MAX_SHADER_SENSORS,
  getSensorStyle,
} from './palette.js';

import {
  createProgram,
  createFullscreenVao,
  uploadXyTableTexture,
  detectFloatRenderFormat,
} from './gl_utils.js';

import {
  COLOR_MODE_MAP,
  DEFAULT_LIGHTING,
  bindDirectOutputUniforms,
  bindLightingUniforms,
  bindWorldMorphUniforms,
} from './shader_common.js';

import {
  SKY_VS,
  SKY_FS,
  FLOOR_VS,
  FLOOR_FS,
  PBR_VS,
  PBR_FS,
  BEAM_PACKET_VS,
  BEAM_PACKET_FS,
  BEAM_RAY_VS,
  BEAM_RAY_FS,
  CONE_VS,
  CONE_FS,
  LINE_VS,
  LINE_FS,
  FLOOR_CLOUD_VS,
  FLOOR_CLOUD_FS,
  SPRITE_VS,
  SPRITE_FS,
  FULLSCREEN_VS,
  BLOOM_PREFILTER_FS,
  BLOOM_BLUR_FS,
  COMPOSITE_FS,
} from './shaders.js';

import {
  buildSceneRigMeshes,
  buildSensorRigMesh,
  buildSyncCables,
  buildFrustumGeometry,
} from './rig_mesh.js';

import {
  ParticleField,
  SUBJECT_PARTICLE_DEFAULTS,
  ENV_PARTICLE_DEFAULTS,
} from './particles.js';

import {
  detectFloorPlane,
  detectFloorPlaneAtSeed,
  computeFloorSnapTransform,
} from './floor_detector.js';

import { XRController } from './xr.js';

import {
  Overlays,
  REMOTE_XR_TIMEOUT_MS,
  SKELETON_STALE_MS,
} from './overlays.js';

import {
  SubjectLayer,
  disposeCachedRendererPrograms,
} from './renderers/subject_layer.js';
import { Avatar3DGSRenderer } from './renderers/avatar_3dgs.js';
import { SubjectGapFillPass } from './renderers/gap_fill.js';
import { LiveVolumeRenderer } from './renderers/live_volume.js';

import {
  IDENTITY_M4,
  cloneRigidPose,
  sameRigidPose,
} from './renderers/frame_geom.js';

import { EnvironmentLayer } from './environment.js';
import { TimeTrailLayer, MultiEchoManager } from './time_sculpt.js';
import { PerspectiveController, extractPoseFromSkeleton } from './perspectives.js';
import { ParallelPathLayer } from './parallel_paths.js';
import { WorldMorphController } from './world_morph.js';

import {
  MODE_UNBINNED,
  MODE_BINNED,
  ensureCalibXyTable,
  normalizeSensorCalib,
  k4aCameraToSensorCalib,
  k4aFrameToNormalized,
} from '../protocol/k4a_data.js';

import { gravityToCapture } from '../protocol/cpv.js';
import { getDecodeWorker } from '../protocol/decode_worker.js';

export const DEFAULT_STATE = Object.freeze({
  // Source: 'demo' (offline K4AS) | 'live' (WebSocket relay)
  source: 'demo',
  // Subject rendering
  renderMode: 'points',         // 'points' | 'mesh' | 'splats' | 'voxels' | 'persist'
  colorMode: 'sensor',          // 'sensor' | 'hologram' | 'rgb' | 'depth' | 'ir'
  pointSize: 1.0,               // 0.25..3.0
  cloudAsParticles: false,
  shellSeparation: 0.0,         // 0..0.8 m
  // Beaming (active on 'depth' frames with visible calibrated/demo sensors)
  beamStyle: 'both',            // 'both' | 'points' | 'rays' | 'off'
  beamIntensity: 1.0,           // 0..2.0
  // Layers & overlays
  showSubject: true,
  showEnvironment: true,
  envRenderMode: 'points',      // 'points' | 'mesh'
  showFloor: true,
  showGrid: true,
  showFrustums: true,
  showFloorCloud: false,        // demo-only synthetic floor sample cloud
  showSkeleton: false,
  perCameraSkeletons: false,    // show per-sensor skeletons even when fused is live
  showLabels: true,
  showGravity: false,
  showXrGizmo: false,           // auto-shown while presenting or aligning or remote peer active
  autoOrbit: false,
  // Demo optics (also unprojection applies to live CPV3)
  depthMode: 'NFOV_UNBINNED',   // demo: 'NFOV_UNBINNED' | 'NFOV_2X2BINNED'
  unprojection: 'brown-conrady',// 'brown-conrady' | 'pinhole'
  noiseScale: 1.0,              // demo only, 0..2.5
  flyingPixels: true,           // demo only
  // Demo playback
  playing: true,
  speed: 1.0,
  frameIndex: 0,
  // Live texture / IR interaction
  irMode: false,
  meshTextureEnabled: true,
  // Mesh & fusion tuning
  meshMaxEdge: 0.08,            // 0.02..0.25 m
  meshSmoothing: 1,             // 0..4
  fusionEnabled: false,
  fusionEps: 0.015,             // 0.002..0.06 m
  fusionFeather: 6,             // 1..16 rings
  fusionAnglePow: 2.0,          // 0.5..6.0
  fusionDebug: false,
  // Real-time live gap closure, exposure harmonization & Fusion4D 4D memory
  liveGapFill: true,
  liveGapRadiusPx: 16,          // 0..32 px (at 720p base)
  liveHoleFillRadius: 5,        // 0..6 px per-camera ToF depth hole infill
  liveExposureMatch: true,
  liveTemporalMemory: true,     // skeleton-warped 4D canonical geometry & color memory
  // Splat tuning
  splatScale: 2.0,              // 0.8..4.0
  splatEps: 0.015,              // 0.002..0.06 m
  splatSharp: 3.5,              // 1.0..8.0
  splatCore: 0.55,              // 0.1..1.0
  splatMaxEdge: 0.08,           // 0.02..0.25 m
  splatBlend: true,
  // Voxel tuning
  voxelSize: 0.012,             // 0.004..0.05 m
  voxelFill: 1.5,               // 0.8..2.2
  voxelFaceShade: 0.5,          // 0..1
  // Persist tuning
  persistPosEase: 12.0,         // 1..30
  persistColorEase: 10.0,       // 1..30
  persistSnap: 0.12,            // 0.02..0.5 m
  persistAcquire: 14.0,         // 1..30
  persistFade: 2.5,             // 0.2..10
  persistMinConf: 0.05,         // 0.01..0.5
  persistBlend: 'normal',       // 'normal' | 'additive' | 'multiply'
  // Lighting & post
  exposure: 1.0,                // 0.4..2.5 (1.0 matches kinect_hologram_sim default)
  bloomStrength: 1.0,           // multiplier on engine's tuned bloom (0..2.0, 1.0 = original)
  vignette: 1.0,                // 0..1.5
  shaded: false,                // sphere-impostor/surface shading toggle
  ambient: 0.45,
  baseLight: 0.55,
  roomBrightness: 1.0,
  spotlight: false,             // desktop cursor spotlight
  spotIntensity: 1.8,
  spotRoom: 0.28,
  // Depth color ramp (metres)
  depthMinM: 1.55,              // demo default matches kinect_hologram_sim
  depthMaxM: 2.75,
  // Playback overlay
  playbackParticlesEnabled: false,
  // XR
  xrUseSkeleton: false,
  xrDesktopMirror: false,
  // 3DGS Avatar & World Morph
  avatarMode: 'off',            // 'off' | 'hybrid' | 'avatar'
  avatarTier: 'auto',           // 'auto' | 'standalone' | 'high'
  avatarOpacity: 1.0,           // 0..1
  avatarDepthBiasM: 0.040,      // 0..0.10 m (hybrid mode)
  avatarId: '',
  worldMorph: 'real',           // 'real' | 'obsidian' | 'blueprint' | 'void' | 'mist'
  worldMorphAmount: 1.0,        // 0..1
  // Time Sculpt & Echoes
  timeTrailEnabled: false,
  timeTrailStyle: 'hologram',   // 'hologram' | 'marble' | 'ghost'
  timeTrailGhosts: 6,           // 2..12
  timeTrailInterval: 0.35,      // 0.1..1.5 s
  timeFreeze: false,
  echoSpeed: 1.0,               // 0.25..2.0
  echoOpacity: 0.78,            // 0.1..1.0
  // Parallel Paths
  parallelCloneCount: 2,        // 1..3
  parallelCloneStyle: 'hologram', // 'real' | 'hologram' | 'dissolve'
  // Out-of-Body Perspective
  perspectiveMode: 'free',      // 'free' | 'third_person' | 'dollhouse' | 'echo_eyes'
  dollhouseScale: 0.25,         // 0.08..0.6
});

const VALID_RENDER_MODES = new Set(['points', 'mesh', 'splats', 'voxels', 'persist']);
const VALID_BEAM_STYLES = new Set(['both', 'points', 'rays', 'off']);
const VALID_ENV_MODES = new Set(['points', 'mesh']);
const VALID_PERSIST_BLENDS = new Set(['normal', 'additive', 'multiply']);
const VALID_AVATAR_MODES = new Set(['off', 'hybrid', 'avatar']);
const VALID_AVATAR_TIERS = new Set(['auto', 'standalone', 'high']);
const VALID_WORLD_MORPH = new Set(['real', 'obsidian', 'blueprint', 'void', 'mist']);
const VALID_TRAIL_STYLES = new Set(['hologram', 'marble', 'ghost']);
const VALID_CLONE_STYLES = new Set(['real', 'hologram', 'dissolve']);
const VALID_PERSPECTIVES = new Set(['free', 'third_person', 'dollhouse', 'echo_eyes']);

const DEG2RAD = Math.PI / 180;
const RAD2DEG = 180 / Math.PI;
const NEAR_PLANE = 0.04;
const FAR_PLANE = 60.0;
const REBEAM_DURATION_MS = 1400;
const STATS_INTERVAL_MS = 250; // ~4 Hz
const DUST_COUNT = 120;
const GOLDEN_CONJ = 0.6180339887498949;
const ICE_LIN = [0.11, 0.64, 0.98];
const IR_LIN = [0.86, 0.92, 1.0];
const RGB_BOUNCE = [0.62, 0.60, 0.58];
const IR_BOUNCE = [0.76, 0.82, 0.90];
const DEPTH_BOUNCE = [
  [0.25, 0.78, 0.65],
  [0.85, 0.62, 0.25],
  [0.22, 0.55, 0.95],
];
const PARKED_FOOT = [1e4, 100.0, 1e4];
const WORLD_UP = [0, 1, 0];
const SUBJECT_PARTICLE_TEX_SIZE = 256;
const SUBJECT_PARTICLE_CAP = SUBJECT_PARTICLE_TEX_SIZE * SUBJECT_PARTICLE_TEX_SIZE;
const ENV_PARTICLE_TEX_SIZE = 512;
const FLOOR_SAMPLE_MAX = 80000;
const CENTROID_SAMPLE_MAX = 4000;
const EXPECTED_PROGRAM_NAMES = [
  'sky',
  'floor',
  'pbr',
  'beamPacket',
  'beamRay',
  'cone',
  'line',
  'floorCloud',
  'sprite',
  'bloomPrefilter',
  'bloomBlur',
  'composite',
];

function nowMs() {
  if (typeof performance !== 'undefined' && typeof performance.now === 'function') {
    return performance.now();
  }
  return Date.now();
}

function wrapAngle(a) {
  let r = (a + Math.PI) % (Math.PI * 2);
  if (r < 0) r += Math.PI * 2;
  return r - Math.PI;
}

function lerpAngle(a, b, t) {
  return a + wrapAngle(b - a) * t;
}

function hashU32(n) {
  let x = (n >>> 0) ^ 0x9e3779b9;
  x = Math.imul(x ^ (x >>> 16), 0x85ebca6b) >>> 0;
  x = Math.imul(x ^ (x >>> 13), 0xc2b2ae35) >>> 0;
  return (x ^ (x >>> 16)) >>> 0;
}

function periodicHash01(ix, iy, period, seed) {
  const px = ((ix % period) + period) % period;
  const py = ((iy % period) + period) % period;
  return hashU32((px * 73856093) ^ (py * 19349663) ^ seed) / 4294967295;
}

function periodicValueNoise(u, v, period, seed) {
  const x = u * period;
  const y = v * period;
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const fx = x - ix;
  const fy = y - iy;
  const ux = fx * fx * (3.0 - 2.0 * fx);
  const uy = fy * fy * (3.0 - 2.0 * fy);
  const a = periodicHash01(ix, iy, period, seed);
  const b = periodicHash01(ix + 1, iy, period, seed);
  const c = periodicHash01(ix, iy + 1, period, seed);
  const d = periodicHash01(ix + 1, iy + 1, period, seed);
  return (a * (1.0 - ux) + b * ux) * (1.0 - uy) + (c * (1.0 - ux) + d * ux) * uy;
}

/**
 * Bake a seamless tileable 256x256 RG8 procedural honed-basalt grain texture
 * (R = coarse multi-octave grain, G = fine mineral fleck) with mipmaps.
 */
function createBasaltGrainTexture(gl, size = 256) {
  const useRg8 = gl.RG8 !== undefined && gl.RG !== undefined;
  const stride = useRg8 ? 2 : 4;
  const data = new Uint8Array(size * size * stride);
  const inv = 1.0 / size;
  for (let y = 0; y < size; y++) {
    const v = (y + 0.5) * inv;
    for (let x = 0; x < size; x++) {
      const u = (x + 0.5) * inv;
      const coarse =
        periodicValueNoise(u, v, 4, 0x101) * 0.55 +
        periodicValueNoise(u, v, 8, 0x203) * 0.30 +
        periodicValueNoise(u, v, 16, 0x407) * 0.15;
      const fine =
        periodicValueNoise(u, v, 32, 0x809) * 0.65 +
        periodicValueNoise(u, v, 64, 0x100f) * 0.35;
      const idx = (y * size + x) * stride;
      data[idx] = Math.max(0, Math.min(255, Math.round(coarse * 255)));
      data[idx + 1] = Math.max(0, Math.min(255, Math.round(fine * 255)));
      if (!useRg8) {
        data[idx + 2] = 0;
        data[idx + 3] = 255;
      }
    }
  }
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR || gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texImage2D(
    gl.TEXTURE_2D,
    0,
    useRg8 ? gl.RG8 : gl.RGBA8,
    size,
    size,
    0,
    useRg8 ? gl.RG : gl.RGBA,
    gl.UNSIGNED_BYTE,
    data,
  );
  if (typeof gl.generateMipmap === 'function') {
    gl.generateMipmap(gl.TEXTURE_2D);
  }
  gl.bindTexture(gl.TEXTURE_2D, null);
  return tex;
}

function detectMobile() {
  if (typeof window === 'undefined') return false;
  try {
    if (window.matchMedia && window.matchMedia('(pointer: coarse)').matches) return true;
  } catch {
    // Ignore matchMedia errors in restricted environments.
  }
  const ua = (typeof navigator !== 'undefined' && navigator.userAgent) || '';
  return /Android|iPhone|iPad|iPod|Mobile/i.test(ua);
}

/**
 * Resolve the effective 3DGS avatar LOD tier ('standalone' | 'high') from the
 * user's preference ('auto' | 'standalone' | 'high') and device/session hints.
 */
export function resolveAvatarTier(tierPref = 'auto', env = {}) {
  if (tierPref === 'standalone' || tierPref === 'high') return tierPref;
  const ua = typeof env.userAgent === 'string'
    ? env.userAgent
    : ((typeof navigator !== 'undefined' && typeof navigator.userAgent === 'string') ? navigator.userAgent : '');
  const isVisionOs = /\bvisionOS\b/i.test(ua);
  if (env.isXr) return isVisionOs ? 'high' : 'standalone';
  if (/Android|Quest|OculusBrowser|iPhone|iPad|iPod|Mobile/i.test(ua)) return 'standalone';
  const vw = Number.isFinite(env.viewportW)
    ? env.viewportW
    : ((typeof window !== 'undefined' && Number.isFinite(window.innerWidth)) ? window.innerWidth : 1280);
  const hasTouch = env.hasTouch !== undefined
    ? Boolean(env.hasTouch)
    : (typeof navigator !== 'undefined' && (navigator.maxTouchPoints || 0) > 0);
  const isMobile = env.isMobile !== undefined ? Boolean(env.isMobile) : detectMobile();
  if (isMobile || (hasTouch && vw <= 900)) return 'standalone';
  return 'high';
}

function computeFovYRad(aspect) {
  if (aspect >= 1.0) return 44 * DEG2RAD;
  const deg = clamp(44 + (1.0 - aspect) * 24, 44, 58);
  return deg * DEG2RAD;
}

function isFiniteRigidPose(pose) {
  if (!pose || !pose.R || !pose.t) return false;
  if (pose.R.length !== 9 || pose.t.length !== 3) return false;
  for (let i = 0; i < 9; i++) {
    if (!Number.isFinite(pose.R[i])) return false;
  }
  return Number.isFinite(pose.t[0]) && Number.isFinite(pose.t[1]) && Number.isFinite(pose.t[2]);
}

function safeCloneRigidPose(raw) {
  const p = cloneRigidPose(raw);
  return isFiniteRigidPose(p) ? p : null;
}

function balancedLinearColor(style) {
  const bal = Number.isFinite(style.lumBalance) ? style.lumBalance : 1.0;
  return [style.linear[0] * bal, style.linear[1] * bal, style.linear[2] * bal];
}

function extractTripodFeet(tripodMesh, fallbackPos) {
  const clusters = [];
  if (tripodMesh && tripodMesh.vertices && tripodMesh.vertices.length >= 12) {
    const verts = tripodMesh.vertices;
    const stride = tripodMesh.strideFloats || 12;
    const mergeR2 = 0.14 * 0.14;
    for (let i = 0; i < verts.length; i += stride) {
      const y = verts[i + 1];
      if (y > 0.015 || y < -0.02) continue;
      const x = verts[i];
      const z = verts[i + 2];
      let found = null;
      for (let c = 0; c < clusters.length; c++) {
        const cl = clusters[c];
        const dx = x - cl.cx;
        const dz = z - cl.cz;
        if (dx * dx + dz * dz < mergeR2) {
          found = cl;
          break;
        }
      }
      if (found) {
        found.sx += x;
        found.sz += z;
        found.n += 1;
        found.cx = found.sx / found.n;
        found.cz = found.sz / found.n;
      } else {
        clusters.push({ sx: x, sz: z, cx: x, cz: z, n: 1 });
      }
    }
  }
  clusters.sort((a, b) => b.n - a.n);
  if (clusters.length >= 3) {
    const feet = [
      [clusters[0].cx, clusters[0].cz],
      [clusters[1].cx, clusters[1].cz],
      [clusters[2].cx, clusters[2].cz],
    ];
    const center = [
      (feet[0][0] + feet[1][0] + feet[2][0]) / 3,
      (feet[0][1] + feet[1][1] + feet[2][1]) / 3,
    ];
    return { center, feet };
  }
  const az = Math.atan2(fallbackPos[0], fallbackPos[2]);
  const r = 0.36;
  const cx = fallbackPos[0];
  const cz = fallbackPos[2];
  return {
    center: [cx, cz],
    feet: [
      [cx + r * Math.sin(az), cz + r * Math.cos(az)],
      [cx + r * Math.sin(az + (2 * Math.PI) / 3), cz + r * Math.cos(az + (2 * Math.PI) / 3)],
      [cx + r * Math.sin(az - (2 * Math.PI) / 3), cz + r * Math.cos(az - (2 * Math.PI) / 3)],
    ],
  };
}

function projectClip(vp, p) {
  const x = p[0];
  const y = p[1];
  const z = p[2];
  return [
    vp[0] * x + vp[4] * y + vp[8] * z + vp[12],
    vp[1] * x + vp[5] * y + vp[9] * z + vp[13],
    vp[2] * x + vp[6] * y + vp[10] * z + vp[14],
    vp[3] * x + vp[7] * y + vp[11] * z + vp[15],
  ];
}

function isInteractiveElement(el) {
  if (!el || !el.tagName) return false;
  const tag = el.tagName.toUpperCase();
  if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || tag === 'BUTTON') {
    return true;
  }
  return Boolean(el.isContentEditable);
}

function readAnkleJoint(joints, id) {
  if (!joints || typeof joints !== 'object') return null;
  const j = joints[id] ?? joints[String(id)];
  if (!j || j.length < 3) return null;
  const x = j[0], y = j[1], z = j[2];
  const conf = j.length >= 4 && Number.isFinite(j[3]) ? j[3] : 1.0;
  if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z) || conf <= 0) {
    return null;
  }
  return [x, y, z];
}

function u1f(gl, loc, v) { if (loc != null) gl.uniform1f(loc, v); }
function u2f(gl, loc, x, y) { if (loc != null) gl.uniform2f(loc, x, y); }
function u3f(gl, loc, x, y, z) { if (loc != null) gl.uniform3f(loc, x, y, z); }
function u1i(gl, loc, v) { if (loc != null) gl.uniform1i(loc, v); }
function u2i(gl, loc, x, y) { if (loc != null) gl.uniform2i(loc, x, y); }
function u1fv(gl, loc, arr) { if (loc != null) gl.uniform1fv(loc, arr); }
function u2fv(gl, loc, arr) { if (loc != null) gl.uniform2fv(loc, arr); }
function u3fv(gl, loc, arr) { if (loc != null) gl.uniform3fv(loc, arr); }
function uMat3(gl, loc, m) { if (loc != null) gl.uniformMatrix3fv(loc, false, m); }
function uMat4(gl, loc, m) { if (loc != null) gl.uniformMatrix4fv(loc, false, m); }

function fnOrNull(fn) {
  return typeof fn === 'function' ? fn : null;
}

export class CryptEngine {
  constructor(canvas, callbacks = {}) {
    if (!canvas) {
      throw new Error('CryptEngine requires a <canvas> element.');
    }
    this.canvas = canvas;
    const cb = callbacks || {};
    this._onFrameChange = fnOrNull(cb.onFrameChange);
    this._onStats = fnOrNull(cb.onStats);
    this._onLabels = fnOrNull(cb.onLabels);
    this._onSensorsChange = fnOrNull(cb.onSensorsChange);
    this._onError = fnOrNull(cb.onError);
    this._onTick = fnOrNull(cb.onTick);
    this._onXrSessionChange = fnOrNull(cb.onXrSessionChange);
    this._onXrStatus = fnOrNull(cb.onXrStatus);
    this._onXrOffsetChange = fnOrNull(cb.onXrOffsetChange);
    this._onXrPoseBroadcast = fnOrNull(cb.onXrPoseBroadcast);
    this._onXrFlashlightChange = fnOrNull(cb.onXrFlashlightChange);
    this._onPresetChange = fnOrNull(cb.onPresetChange);
    this._isBgSubtracted = fnOrNull(cb.isBgSubtracted);

    this.state = { ...DEFAULT_STATE };
    this._disposed = false;
    this._contextLost = false;
    this._running = false;
    this._rafId = 0;

    this._isMobile = detectMobile();
    this._maxDpr = this._isMobile ? 1.25 : 1.5;
    this._beamPacketBudget = this._isMobile ? 1500 : 3000;
    this._beamRayBudget = this._isMobile ? 420 : 650;

    this._dpr = 1;
    this._cssW = 1;
    this._cssH = 1;
    this._width = 1;
    this._height = 1;
    this._lastAspect = 1.6;

    this.gl = null;
    this._renderer = 'unknown';
    this._isSoftware = false;
    this._hdrMode = 'RGBA8';
    this._msaa = 0;
    this._maxPointSize = 64;
    this._canHalfFloat = false;
    this._floatRenderFmt = null;
    this._shaderErrors = [];
    this._lastGlError = 0;

    // Timing, playback, and stats state.
    this._lastNowMs = null;
    this._animTime = 0.42; // Pleasant mid-flight wave phase on the very first frame.
    this._frameAccum = 0;
    this._rebeamStartMs = null;
    this._assemble = 1.0;
    this._fpsSmooth = 60;
    this._lastStatsMs = -1e9;
    this._lastRenderedMode = this.state.renderMode;
    this._lastFallbackReason = null;
    this._labelsCleared = false;

    // Orbit camera state (spherical around target).
    this._activePreset = 'hero';
    this._camCur = { target: [0, 0.72, 0], az: 45 * DEG2RAD, el: 20 * DEG2RAD, dist: 5.66 };
    this._camGoal = { target: [0, 0.72, 0], az: 45 * DEG2RAD, el: 20 * DEG2RAD, dist: 5.66 };
    this._camEye = [0, 2.6, 5.2];
    this._camTransitioning = false;
    this._invViewRot = new Float32Array(9);

    // Input & spotlight/flashlight state.
    this._pointers = new Map();
    this._prevPinchDist = 0;
    this._prevPinchMid = null;
    this._pointerNdc = [0, 0];
    this._keys = new Set();
    this._desktopFlashOn = false;
    this._lastEmittedFlashOn = false;
    this._flashOpts = {
      intensity: DEFAULT_LIGHTING.flashIntensity,
      range: DEFAULT_LIGHTING.flashRange,
      innerDeg: DEFAULT_LIGHTING.flashInnerDeg,
      outerDeg: DEFAULT_LIGHTING.flashOuterDeg,
      room: DEFAULT_LIGHTING.flashRoom,
    };

    // Pre-allocated floor-shader uniform arrays (up to MAX_SHADER_SENSORS = 8).
    this._floorSensorPos = new Float32Array(MAX_SHADER_SENSORS * 3);
    this._floorSensorCol = new Float32Array(MAX_SHADER_SENSORS * 3);
    this._floorSensorActive = new Float32Array(MAX_SHADER_SENSORS);
    this._floorSensorBounce = new Float32Array(MAX_SHADER_SENSORS * 3);
    this._floorTripodCenter = new Float32Array(MAX_SHADER_SENSORS * 2);
    this._floorSensorHasTripod = new Float32Array(MAX_SHADER_SENSORS);
    this._floorTripodFeet = new Float32Array(MAX_SHADER_SENSORS * 6);

    // GPU resource containers.
    this._programs = {};
    this._fbo = null;
    this._emptyVao = null;
    this._floorVao = null;
    this._floorVbo = null;
    this._basaltTex = null;
    this._rayEndVbo = null;
    this._spriteVao = null;
    this._spriteVbo = null;
    this._spriteCap = DUST_COUNT + 16;
    this._spriteData = new Float32Array(this._spriteCap * 9);
    this._spriteCount = 0;
    this._dust = this._createDustSeeds();
    this._beamSeeds = this._createBeamSeeds(this._beamPacketBudget);
    this._beamPackBuf = new ArrayBuffer(this._beamPacketBudget * 16);
    this._beamPackU16 = new Uint16Array(this._beamPackBuf);
    this._beamPackI16 = new Int16Array(this._beamPackBuf);
    this._beamPackU8 = new Uint8Array(this._beamPackBuf);

    // Demo source state (cached in memory across source switches).
    this._dataset = null;
    this._demoCams = [];
    this._demoCamsById = new Map();
    this._demoCablesMesh = null;
    this._demoVis = new Map();
    this._demoSyncedMode = '';
    this._demoSyncedKey = '';

    // Live source state (dynamic 1..N sensors).
    this._liveSensors = new Map();
    this._liveSorted = [];
    this._liveVis = new Map();
    this._liveRigPoses = new Map();
    this._liveRigRef = null;
    this._liveManualRotations = new Map(); // sid -> 0|90|180|270 (absent = 'auto')
    this._liveCablesMesh = null;
    this._liveCaptureMat = m4Identity();
    this._hasFloorSnap = false;

    // 3DGS rigged avatar state (retained across WebGL context loss).
    this._avatarRenderer = null;
    this._gapFill = null;
    this._liveVolume = null;
    this._playbackVolume = null;
    this._avatarData = null;
    this._avatarInfo = null;
    this._avatarPose = null;
    this._avatarPoseDirty = false;
    this._demoAvatarSkeletons = null;
    this._xrMidView = new Float32Array(16);
    this._avatarDepthRange = [DEFAULT_STATE.depthMinM, DEFAULT_STATE.depthMaxM];

    // Live skeleton & remote XR tracking (for floor contact shadow, source switch, gizmo gating).
    this._liveFusedSkel = null; // { joints, t }
    this._liveRawSkels = new Map(); // sid -> { joints, t }
    this._remoteXrTimes = new Map(); // sid -> t

    // Playback overlay state.
    this._playbackCalibs = new Map();
    this._playbackVisible = true;
    this._playbackHasFrames = false;
    this._playbackOffsetMat = m4Identity();
    this._playbackSkel = null; // { joints, t }

    // Subsystems.
    this._demoLayer = null;
    this._liveLayer = null;
    this._playbackLayer = null;
    this._envLayer = null;
    this._overlays = null;
    this._subjectParticles = null;
    this._envParticles = null;
    this._playbackParticles = null;
    this._subjectParticlesDirty = false;
    this._subjectParticlesNeedSeed = true;
    this._envParticlesNeedSeed = false;
    this._playbackParticlesDirty = false;
    this._playbackParticlesNeedSeed = true;

    this._resizeObserver = null;

    if (this.canvas.style) {
      this.canvas.style.touchAction = 'none';
    }

    this._initContext();
    this._initXrController();
    if (this.gl) {
      this._initPrograms();
      this._initStaticGeometry();
      this._initSubsystems();
      this.resize();
      this.setCameraPreset('hero', { instant: true });
    } else {
      // Keep option-holding CPU-only ParticleField instances when WebGL2 is unavailable.
      this._subjectParticles = new ParticleField(null, {
        textureSize: SUBJECT_PARTICLE_TEX_SIZE,
        defaults: SUBJECT_PARTICLE_DEFAULTS,
      });
      this._envParticles = new ParticleField(null, {
        textureSize: ENV_PARTICLE_TEX_SIZE,
        defaults: ENV_PARTICLE_DEFAULTS,
      });
      this._playbackParticles = new ParticleField(null, {
        textureSize: SUBJECT_PARTICLE_TEX_SIZE,
        defaults: SUBJECT_PARTICLE_DEFAULTS,
      });
      this._camEye = this._eyeFromSpherical(this._camCur);
    }
    this._bindEvents();
  }

  static isXrSupported() {
    return XRController.isSupported();
  }

  // -------------------------------------------------------------------------
  // Context, shaders, FBOs, and subsystem initialization
  // -------------------------------------------------------------------------

  _reportError(err) {
    if (!this._onError) return;
    try {
      this._onError(err);
    } catch {
      // Ignore callback error.
    }
  }

  _isGlReady() {
    const gl = this.gl;
    if (!gl || this._disposed || this._contextLost) return false;
    if (typeof gl.isContextLost === 'function' && gl.isContextLost()) return false;
    return true;
  }

  _drainGlErrors() {
    const gl = this.gl;
    if (!gl) return 0;
    let last = 0;
    let err = gl.getError();
    let guard = 0;
    while (err !== gl.NO_ERROR && guard < 16) {
      last = err;
      err = gl.getError();
      guard++;
    }
    return last;
  }

  _initContext() {
    const attrs = {
      alpha: false,
      antialias: false,
      depth: true,
      stencil: false,
      powerPreference: 'high-performance',
      preserveDrawingBuffer: false,
      xrCompatible: true,
    };
    let gl = null;
    if (typeof this.canvas.getContext === 'function') {
      try {
        gl = this.canvas.getContext('webgl2', attrs);
      } catch {
        gl = null;
      }
      if (!gl) {
        const fallbackAttrs = { ...attrs };
        delete fallbackAttrs.xrCompatible;
        try {
          gl = this.canvas.getContext('webgl2', fallbackAttrs);
        } catch {
          gl = null;
        }
      }
    }
    if (!gl) {
      const msg = 'WebGL2 is not available in this browser or device.';
      this._shaderErrors.push(msg);
      this._reportError(msg);
      this.gl = null;
      return;
    }
    this.gl = gl;

    let renderer = String(gl.getParameter(gl.RENDERER) || 'WebGL2');
    const dbg = gl.getExtension('WEBGL_debug_renderer_info');
    if (dbg) {
      const unmasked = gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL);
      if (unmasked) renderer = String(unmasked);
    }
    this._renderer = renderer;
    this._isSoftware = /SwiftShader|llvmpipe|Software|Basic Render/i.test(renderer);

    this._probeContextCaps();
  }

  _probeContextCaps() {
    const gl = this.gl;
    if (!gl) return;
    const ptRange = gl.getParameter(gl.ALIASED_POINT_SIZE_RANGE);
    if (ptRange && ptRange.length >= 2 && Number.isFinite(ptRange[1])) {
      this._maxPointSize = Math.max(16, ptRange[1]);
    }
    this._extCbf = gl.getExtension('EXT_color_buffer_float');
    this._extCbhf = gl.getExtension('EXT_color_buffer_half_float');
    this._extFloatBlend = gl.getExtension('EXT_float_blend');
    this._canHalfFloat = Boolean(this._extCbf || this._extCbhf);
    this._floatRenderFmt = detectFloatRenderFormat(gl);

    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    this._drainGlErrors();
  }

  _initXrController() {
    this._xr = new XRController(this.gl, {
      onSessionChange: (presenting) => {
        if (this._disposed) return;
        const isOn = Boolean(presenting);
        this._lastNowMs = null;
        if (isOn) {
          this._cancelDesktopRaf();
          this._clearLabelsOnce();
        } else {
          if (!this._desktopFlashOn && this._xr && this._xr.getFlashlightState().enabled) {
            this._xr.setFlashlightOn(false);
          }
          this._emitXrFlashlight(this._desktopFlashOn);
          if (this._isGlReady()) {
            this.gl.bindFramebuffer(this.gl.FRAMEBUFFER, null);
          }
          if (this._running) {
            this._scheduleDesktopRaf();
          }
        }
        if (this._onXrSessionChange) this._onXrSessionChange(isOn);
        this._emitStats(nowMs(), true);
      },
      onStatus: (status) => {
        if (this._onXrStatus) this._onXrStatus(status);
      },
      onOffsetChange: (offset) => {
        if (this._onXrOffsetChange) this._onXrOffsetChange(offset);
      },
      onPoseBroadcast: (pose) => {
        if (this._onXrPoseBroadcast) this._onXrPoseBroadcast(pose);
      },
      onFlashlightChange: (st) => {
        if (this._disposed) return;
        const isOn = (st && typeof st === 'object')
          ? (this.isXrPresenting() ? Boolean(st.enabled) : this._desktopFlashOn)
          : Boolean(st);
        this._emitXrFlashlight(isOn);
      },
      getSubjectCentroidWorld: () => this._computeLayerCentroid(
        this._getActiveLayer(),
        this._getActiveCaptureMat(),
        CENTROID_SAMPLE_MAX,
      ),
      getRawSkeletons: () => (this._overlays ? this._overlays.getRawSkeletons() : this._liveRawSkels),
      getCaptureMat: () => this._getActiveCaptureMat(),
      isBgSubtracted: () => (this._isBgSubtracted ? Boolean(this._isBgSubtracted()) : true),
    });
  }

  _emitXrFlashlight(on) {
    const next = Boolean(on);
    if (next === this._lastEmittedFlashOn) return;
    this._lastEmittedFlashOn = next;
    if (this._onXrFlashlightChange) this._onXrFlashlightChange(next);
  }

  _safeCreateProgram(name, vsSrc, fsSrc) {
    try {
      return createProgram(this.gl, name, vsSrc, fsSrc);
    } catch (err) {
      const msg = err && err.message ? err.message : String(err);
      this._shaderErrors.push(msg);
      return null;
    }
  }

  _initPrograms() {
    this._shaderErrors = [];
    this._programs = {
      sky: this._safeCreateProgram('sky', SKY_VS, SKY_FS),
      floor: this._safeCreateProgram('floor', FLOOR_VS, FLOOR_FS),
      pbr: this._safeCreateProgram('pbr', PBR_VS, PBR_FS),
      beamPacket: this._safeCreateProgram('beamPacket', BEAM_PACKET_VS, BEAM_PACKET_FS),
      beamRay: this._safeCreateProgram('beamRay', BEAM_RAY_VS, BEAM_RAY_FS),
      cone: this._safeCreateProgram('cone', CONE_VS, CONE_FS),
      line: this._safeCreateProgram('line', LINE_VS, LINE_FS),
      floorCloud: this._safeCreateProgram('floorCloud', FLOOR_CLOUD_VS, FLOOR_CLOUD_FS),
      sprite: this._safeCreateProgram('sprite', SPRITE_VS, SPRITE_FS),
      bloomPrefilter: this._safeCreateProgram('bloomPrefilter', FULLSCREEN_VS, BLOOM_PREFILTER_FS),
      bloomBlur: this._safeCreateProgram('bloomBlur', FULLSCREEN_VS, BLOOM_BLUR_FS),
      composite: this._safeCreateProgram('composite', FULLSCREEN_VS, COMPOSITE_FS),
    };
    if (this._shaderErrors.length > 0) {
      this._reportError(this._shaderErrors[0]);
    }
  }

  _initStaticGeometry() {
    const gl = this.gl;
    this._emptyVao = createFullscreenVao(gl);

    // Large y = 0 studio floor quad ([-36, 36] m).
    const floorSize = 36.0;
    const floorVerts = new Float32Array([
      -floorSize, -floorSize,
       floorSize, -floorSize,
       floorSize,  floorSize,
      -floorSize, -floorSize,
       floorSize,  floorSize,
      -floorSize,  floorSize,
    ]);
    this._floorVao = gl.createVertexArray();
    this._floorVbo = gl.createBuffer();
    gl.bindVertexArray(this._floorVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this._floorVbo);
    gl.bufferData(gl.ARRAY_BUFFER, floorVerts, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);

    this._basaltTex = createBasaltGrainTexture(gl, 256);

    // 2-vertex [0, 1] endpoint buffer for instanced GL_LINES (guarantees divisor-0 attrib 0).
    this._rayEndVbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this._rayEndVbo);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0.0, 1.0]), gl.STATIC_DRAW);

    // Dynamic sprite VAO (dust motes and active D0 lens glints, growable for arbitrary N).
    this._spriteVao = gl.createVertexArray();
    this._spriteVbo = gl.createBuffer();
    gl.bindVertexArray(this._spriteVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this._spriteVbo);
    gl.bufferData(gl.ARRAY_BUFFER, this._spriteData.byteLength, gl.DYNAMIC_DRAW);
    const sStride = 9 * 4;
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, sStride, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, sStride, 12);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 3, gl.FLOAT, false, sStride, 24);
    gl.bindVertexArray(null);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
  }

  _initSubsystems(savedParticleOpts = null) {
    const gl = this.gl;
    this._demoLayer = new SubjectLayer(gl, { id: 'demo', enableFusion: true, enableBeams: true });
    this._liveLayer = new SubjectLayer(gl, { id: 'live', enableFusion: true, enableBeams: true });
    this._playbackLayer = new SubjectLayer(gl, { id: 'playback', enableFusion: true, enableBeams: false });
    const decodeWorker = getDecodeWorker();
    const decodeJpeg = (bytes) => decodeWorker.decodeJpegAsync(bytes);
    this._liveLayer.setJpegDecoder(decodeJpeg);
    this._playbackLayer.setJpegDecoder(decodeJpeg);
    this._envLayer = new EnvironmentLayer(gl);
    this._timeTrails = new TimeTrailLayer(gl, {
      enabled: Boolean(this.state.timeTrailEnabled),
      maxGhosts: this.state.timeTrailGhosts,
      intervalSec: this.state.timeTrailInterval,
      style: this.state.timeTrailStyle,
      timeFreeze: Boolean(this.state.timeFreeze),
    });
    this._echoManager = new MultiEchoManager();
    this._activeEchoBatches = [];
    this._perspective = new PerspectiveController({
      mode: this.state.perspectiveMode,
      dollhouseScale: this.state.dollhouseScale,
    });
    this._perspectiveView = null;
    this._parallelPaths = new ParallelPathLayer(gl, {
      blendStyle: this.state.parallelCloneStyle,
    });
    this._worldMorph = new WorldMorphController({
      initialPreset: this.state.worldMorph,
      morphAmount: this.state.worldMorphAmount,
    });
    this._worldMorphUniforms = this._worldMorph.getUniforms();
    this._lastTrailCaptureSec = -1e9;
    this._lastSubjectCentroid = [0, 0.9, 0];
    this._demoEchoCounter = 0;

    try {
      this._overlays = new Overlays(gl);
    } catch (err) {
      this._overlays = null;
      const msg = err && err.message ? err.message : String(err);
      this._shaderErrors.push(msg);
      this._reportError(msg);
    }

    try {
      this._avatarRenderer = new Avatar3DGSRenderer(gl);
    } catch (err) {
      this._avatarRenderer = null;
      const msg = err && err.message ? err.message : String(err);
      this._shaderErrors.push(msg);
      this._reportError(msg);
    }

    try {
      this._gapFill = new SubjectGapFillPass(gl);
    } catch {
      this._gapFill = null;
    }

    try {
      this._liveVolume = new LiveVolumeRenderer(gl, { mobile: this._isMobile });
      this._playbackVolume = new LiveVolumeRenderer(gl, { mobile: this._isMobile });
    } catch {
      this._liveVolume = null;
      this._playbackVolume = null;
    }

    const makeField = (textureSize, defaults) => {
      try {
        return new ParticleField(gl, { textureSize, defaults });
      } catch (err) {
        const msg = err && err.message ? err.message : String(err);
        this._shaderErrors.push(msg);
        this._reportError(msg);
        return new ParticleField(null, { textureSize, defaults });
      }
    };

    const subjDefaults = (savedParticleOpts && savedParticleOpts.subject) || SUBJECT_PARTICLE_DEFAULTS;
    const envDefaults = (savedParticleOpts && savedParticleOpts.env) || ENV_PARTICLE_DEFAULTS;
    this._subjectParticles = makeField(SUBJECT_PARTICLE_TEX_SIZE, subjDefaults);
    this._envParticles = makeField(ENV_PARTICLE_TEX_SIZE, envDefaults);
    this._playbackParticles = makeField(SUBJECT_PARTICLE_TEX_SIZE, subjDefaults);
    this._playbackParticles.syncSettingsFrom(this._subjectParticles);
    this._playbackParticles.setOptions({ enabled: this.state.playbackParticlesEnabled });

    this._subjectParticlesNeedSeed = true;
    this._subjectParticlesDirty = true;
    this._envParticlesNeedSeed = false;
    this._playbackParticlesNeedSeed = true;
    this._playbackParticlesDirty = false;
    this._drainGlErrors();
  }

  _createDustSeeds() {
    const out = [];
    for (let i = 0; i < DUST_COUNT; i++) {
      const r0 = hashU32(i * 7 + 11) / 4294967295;
      const r1 = hashU32(i * 7 + 23) / 4294967295;
      const r2 = hashU32(i * 7 + 37) / 4294967295;
      const r3 = hashU32(i * 7 + 53) / 4294967295;
      const r4 = hashU32(i * 7 + 71) / 4294967295;
      const rad = 0.25 + Math.sqrt(r0) * 2.05;
      const ang = r1 * Math.PI * 2;
      out.push({
        x: Math.sin(ang) * rad,
        y: 0.16 + r2 * 2.05,
        z: Math.cos(ang) * rad,
        phase: r3 * Math.PI * 2,
        speed: 0.22 + r4 * 0.35,
        size: 1.6 + r3 * 1.9,
        alpha: 0.045 + r4 * 0.085,
        seedIdx: i,
      });
    }
    return out;
  }

  _createBeamSeeds(count) {
    const seeds = new Uint8Array(count * 4);
    for (let i = 0; i < count; i++) {
      seeds[i * 4 + 0] = hashU32(i * 13 + 3) & 255;
      seeds[i * 4 + 1] = hashU32(i * 13 + 7) & 255;
      seeds[i * 4 + 2] = hashU32(i * 13 + 17) & 255;
      seeds[i * 4 + 3] = hashU32(i * 13 + 29) & 255;
    }
    return seeds;
  }

  _destroyFbos() {
    const gl = this.gl;
    const f = this._fbo;
    if (!gl || !f) return;
    if (f.msaaFbo) gl.deleteFramebuffer(f.msaaFbo);
    if (f.msaaColorRb) gl.deleteRenderbuffer(f.msaaColorRb);
    if (f.msaaDepthRb) gl.deleteRenderbuffer(f.msaaDepthRb);
    if (f.sceneFbo) gl.deleteFramebuffer(f.sceneFbo);
    if (f.sceneTex) gl.deleteTexture(f.sceneTex);
    if (f.sceneDepthRb) gl.deleteRenderbuffer(f.sceneDepthRb);
    if (f.bloom) {
      for (const lvl of f.bloom) {
        if (lvl.fboA) gl.deleteFramebuffer(lvl.fboA);
        if (lvl.texA) gl.deleteTexture(lvl.texA);
        if (lvl.fboB) gl.deleteFramebuffer(lvl.fboB);
        if (lvl.texB) gl.deleteTexture(lvl.texB);
      }
    }
    this._fbo = null;
  }

  _makeColorTex(w, h, internalFmt, type) {
    const gl = this.gl;
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, internalFmt, w, h, 0, gl.RGBA, type, null);
    gl.bindTexture(gl.TEXTURE_2D, null);
    return tex;
  }

  _pickMsaaSamples(colorFmt, depthFmt, desired) {
    const gl = this.gl;
    if (desired <= 1) return 0;
    const maxS = gl.getParameter(gl.MAX_SAMPLES) || 0;
    if (maxS < 2) return 0;
    const cList = gl.getInternalformatParameter(gl.RENDERBUFFER, colorFmt, gl.SAMPLES);
    const dList = gl.getInternalformatParameter(gl.RENDERBUFFER, depthFmt, gl.SAMPLES);
    if (!cList || !dList || !cList.length || !dList.length) return 0;
    let best = 0;
    for (let i = 0; i < cList.length; i++) {
      const s = cList[i];
      if (s <= desired && s <= maxS && s > best) {
        for (let j = 0; j < dList.length; j++) {
          if (dList[j] === s) {
            best = s;
            break;
          }
        }
      }
    }
    return best >= 2 ? best : 0;
  }

  _buildFbos(w, h) {
    const gl = this.gl;
    if (!this._isGlReady()) return;
    const prevFbo = gl.getParameter(gl.FRAMEBUFFER_BINDING);
    this._destroyFbos();
    this._drainGlErrors();

    const formats = this._canHalfFloat
      ? [
          { name: 'RGBA16F', internal: gl.RGBA16F, type: gl.HALF_FLOAT },
          { name: 'RGBA8', internal: gl.RGBA8, type: gl.UNSIGNED_BYTE },
        ]
      : [{ name: 'RGBA8', internal: gl.RGBA8, type: gl.UNSIGNED_BYTE }];

    const depthFormats = [gl.DEPTH_COMPONENT24, gl.DEPTH_COMPONENT16];
    let chosen = null;
    let chosenDepth = gl.DEPTH_COMPONENT16;
    let sceneFbo = null;
    let sceneTex = null;
    let sceneDepthRb = null;

    for (const fmt of formats) {
      for (const dfmt of depthFormats) {
        this._drainGlErrors();
        const fbo = gl.createFramebuffer();
        const tex = this._makeColorTex(w, h, fmt.internal, fmt.type);
        const drb = gl.createRenderbuffer();
        gl.bindRenderbuffer(gl.RENDERBUFFER, drb);
        gl.renderbufferStorage(gl.RENDERBUFFER, dfmt, w, h);
        gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
        gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, drb);
        const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
        const err = this._drainGlErrors();
        if (status === gl.FRAMEBUFFER_COMPLETE && err === gl.NO_ERROR) {
          chosen = fmt;
          chosenDepth = dfmt;
          sceneFbo = fbo;
          sceneTex = tex;
          sceneDepthRb = drb;
          break;
        }
        gl.deleteFramebuffer(fbo);
        gl.deleteTexture(tex);
        gl.deleteRenderbuffer(drb);
      }
      if (chosen) break;
    }

    if (!chosen) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.isXrPresenting() ? prevFbo : null);
      gl.bindRenderbuffer(gl.RENDERBUFFER, null);
      this._hdrMode = 'NONE';
      this._msaa = 0;
      this._reportError('Failed to allocate a complete WebGL2 scene framebuffer.');
      return;
    }

    this._hdrMode = chosen.name;

    // Optional 4x MSAA renderbuffer resolved via blitFramebuffer for crisp hardware edges
    // and optical lines (falls back cleanly to single-sample if unsupported).
    let msaaFbo = null;
    let msaaColorRb = null;
    let msaaDepthRb = null;
    let msaaSamples = 0;
    const desiredMsaa = 4;
    this._drainGlErrors();
    const samples = this._pickMsaaSamples(chosen.internal, chosenDepth, desiredMsaa);
    this._drainGlErrors();
    if (samples >= 2) {
      const mfbo = gl.createFramebuffer();
      const mcrb = gl.createRenderbuffer();
      const mdrb = gl.createRenderbuffer();
      gl.bindRenderbuffer(gl.RENDERBUFFER, mcrb);
      gl.renderbufferStorageMultisample(gl.RENDERBUFFER, samples, chosen.internal, w, h);
      gl.bindRenderbuffer(gl.RENDERBUFFER, mdrb);
      gl.renderbufferStorageMultisample(gl.RENDERBUFFER, samples, chosenDepth, w, h);
      gl.bindFramebuffer(gl.FRAMEBUFFER, mfbo);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.RENDERBUFFER, mcrb);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, mdrb);
      const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
      const err = this._drainGlErrors();
      if (status === gl.FRAMEBUFFER_COMPLETE && err === gl.NO_ERROR) {
        msaaFbo = mfbo;
        msaaColorRb = mcrb;
        msaaDepthRb = mdrb;
        msaaSamples = samples;
      } else {
        gl.deleteFramebuffer(mfbo);
        gl.deleteRenderbuffer(mcrb);
        gl.deleteRenderbuffer(mdrb);
      }
    }
    this._msaa = msaaSamples;

    // 3-level bloom mip pyramid (1/2, 1/4, 1/8).
    const bloom = [];
    let bw = Math.max(1, w >> 1);
    let bh = Math.max(1, h >> 1);
    for (let i = 0; i < 3; i++) {
      const texA = this._makeColorTex(bw, bh, chosen.internal, chosen.type);
      const fboA = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, fboA);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texA, 0);
      const okA = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;

      const texB = this._makeColorTex(bw, bh, chosen.internal, chosen.type);
      const fboB = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, fboB);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texB, 0);
      const okB = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;

      if (!okA || !okB) {
        gl.deleteFramebuffer(fboA);
        gl.deleteTexture(texA);
        gl.deleteFramebuffer(fboB);
        gl.deleteTexture(texB);
        break;
      }
      bloom.push({ w: bw, h: bh, texA, fboA, texB, fboB });
      bw = Math.max(1, bw >> 1);
      bh = Math.max(1, bh >> 1);
    }

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.isXrPresenting() ? prevFbo : null);
    gl.bindRenderbuffer(gl.RENDERBUFFER, null);
    this._drainGlErrors();

    this._fbo = {
      w,
      h,
      sceneFbo,
      sceneTex,
      sceneDepthRb,
      msaaFbo,
      msaaColorRb,
      msaaDepthRb,
      bloom,
    };
  }

  _uploadPbrMesh(meshData) {
    if (!this._isGlReady()) return null;
    if (!meshData || !meshData.vertices || !meshData.indices || meshData.indices.length === 0) {
      return null;
    }
    const gl = this.gl;
    const stride = (meshData.strideFloats || 12) * 4;
    const vao = gl.createVertexArray();
    const vbo = gl.createBuffer();
    const ibo = gl.createBuffer();
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, meshData.vertices, gl.STATIC_DRAW);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, meshData.indices, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, stride, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, stride, 12);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 3, gl.FLOAT, false, stride, 24);
    gl.enableVertexAttribArray(3);
    gl.vertexAttribPointer(3, 3, gl.FLOAT, false, stride, 36);
    gl.bindVertexArray(null);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
    const indexType = meshData.indices instanceof Uint16Array ? gl.UNSIGNED_SHORT : gl.UNSIGNED_INT;
    return { vao, vbo, ibo, count: meshData.indices.length, indexType };
  }

  _deleteMesh(m) {
    if (!m || !this.gl || this._contextLost) return;
    if (m.vao) this.gl.deleteVertexArray(m.vao);
    if (m.vbo) this.gl.deleteBuffer(m.vbo);
    if (m.ibo) this.gl.deleteBuffer(m.ibo);
  }

  _uploadFrustum(frustum) {
    if (!this._isGlReady() || !frustum) return { line: null, cone: null };
    const gl = this.gl;
    let line = null;
    if (frustum.lineVertices && frustum.lineVertices.length >= 4) {
      const vao = gl.createVertexArray();
      const vbo = gl.createBuffer();
      gl.bindVertexArray(vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
      gl.bufferData(gl.ARRAY_BUFFER, frustum.lineVertices, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 4, gl.FLOAT, false, 16, 0);
      gl.bindVertexArray(null);
      line = { vao, vbo, count: Math.floor(frustum.lineVertices.length / 4) };
    }
    let cone = null;
    if (frustum.coneVertices && frustum.coneIndices && frustum.coneIndices.length > 0) {
      const vao = gl.createVertexArray();
      const vbo = gl.createBuffer();
      const ibo = gl.createBuffer();
      gl.bindVertexArray(vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
      gl.bufferData(gl.ARRAY_BUFFER, frustum.coneVertices, gl.STATIC_DRAW);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, frustum.coneIndices, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 32, 0);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 32, 12);
      gl.enableVertexAttribArray(2);
      gl.vertexAttribPointer(2, 2, gl.FLOAT, false, 32, 24);
      gl.bindVertexArray(null);
      const indexType = frustum.coneIndices instanceof Uint16Array ? gl.UNSIGNED_SHORT : gl.UNSIGNED_INT;
      cone = { vao, vbo, ibo, count: frustum.coneIndices.length, indexType };
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
    return { line, cone };
  }

  _createBeamGpu() {
    if (!this._isGlReady()) return null;
    const gl = this.gl;
    // Shared 16-byte interleaved beam VBO (for both packets and instanced rays).
    const beamVbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, beamVbo);
    gl.bufferData(gl.ARRAY_BUFFER, this._beamPacketBudget * 16, gl.DYNAMIC_DRAW);

    const beamPacketVao = gl.createVertexArray();
    gl.bindVertexArray(beamPacketVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, beamVbo);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.UNSIGNED_SHORT, false, 16, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 2, gl.UNSIGNED_SHORT, false, 16, 4);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 1, gl.SHORT, false, 16, 8);
    gl.enableVertexAttribArray(3);
    gl.vertexAttribPointer(3, 4, gl.UNSIGNED_BYTE, true, 16, 12);
    gl.bindVertexArray(null);

    const beamRayVao = gl.createVertexArray();
    gl.bindVertexArray(beamRayVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this._rayEndVbo);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 1, gl.FLOAT, false, 0, 0);
    gl.vertexAttribDivisor(0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, beamVbo);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 2, gl.UNSIGNED_SHORT, false, 16, 0);
    gl.vertexAttribDivisor(1, 1);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 2, gl.UNSIGNED_SHORT, false, 16, 4);
    gl.vertexAttribDivisor(2, 1);
    gl.enableVertexAttribArray(3);
    gl.vertexAttribPointer(3, 1, gl.SHORT, false, 16, 8);
    gl.vertexAttribDivisor(3, 1);
    gl.enableVertexAttribArray(4);
    gl.vertexAttribPointer(4, 4, gl.UNSIGNED_BYTE, true, 16, 12);
    gl.vertexAttribDivisor(4, 1);
    gl.bindVertexArray(null);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);

    return { beamVbo, beamPacketVao, beamRayVao, beamCount: 0, rayCount: 0 };
  }

  _deleteBeamGpu(beam) {
    if (!beam || !this.gl || this._contextLost) return;
    if (beam.beamPacketVao) this.gl.deleteVertexArray(beam.beamPacketVao);
    if (beam.beamRayVao) this.gl.deleteVertexArray(beam.beamRayVao);
    if (beam.beamVbo) this.gl.deleteBuffer(beam.beamVbo);
  }

  _uploadBeamBuffer(beam, frame, slotIndex) {
    if (!beam || !this._isGlReady()) return;
    const hasSparse = Boolean(frame && frame.u && frame.v && frame.depthMm);
    const hasDense = Boolean(frame && frame.depthGrid && frame.gridW > 0 && frame.gridH > 0);
    if (!frame || frame.kind !== 'depth' || !(frame.count > 0) || (!hasSparse && !hasDense)) {
      beam.beamCount = 0;
      beam.rayCount = 0;
      return;
    }

    // Deterministically subsample valid non-flying points using golden-ratio spacing
    // so both the packets and the first rays cover the entire subject evenly.
    const n = frame.count | 0;
    const budget = Math.min(this._beamPacketBudget, n);
    const u16 = this._beamPackU16;
    const i16 = this._beamPackI16;
    const u8 = this._beamPackU8;
    const seeds = this._beamSeeds;

    let outIdx = 0;
    let phase = ((slotIndex || 0) * 0.271828) % 1;

    if (!hasSparse && hasDense) {
      // Zero-unpack dense CPV4 sampling directly from activeRect inside depthGrid.
      const grid = frame.depthGrid;
      const gw = frame.gridW | 0;
      const gh = frame.gridH | 0;
      const ar = frame.activeRect || [0, 0, gw, gh];
      const rx = Math.max(0, ar[0] | 0);
      const ry = Math.max(0, ar[1] | 0);
      const rw = Math.min(gw - rx, ar[2] | 0);
      const rh = Math.min(gh - ry, ar[3] | 0);
      const rectArea = rw * rh;
      if (rectArea > 0) {
        const attempts = Math.min(rectArea, budget * 4);
        for (let s = 0; s < attempts && outIdx < budget; s++) {
          phase += GOLDEN_CONJ;
          if (phase >= 1.0) phase -= 1.0;
          const idx = Math.floor(phase * rectArea);
          const ly = (idx / rw) | 0;
          const lx = idx - ly * rw;
          const u = rx + lx;
          const v = ry + ly;
          const zMm = grid[v * gw + u];
          if (zMm === 0) continue;
          const o16 = outIdx * 8;
          const o8 = outIdx * 16;
          u16[o16 + 0] = u;
          u16[o16 + 1] = v;
          u16[o16 + 2] = zMm;
          u16[o16 + 3] = 0;
          i16[o16 + 4] = 0;
          i16[o16 + 5] = 0;
          const so = outIdx * 4;
          u8[o8 + 12] = seeds[so + 0];
          u8[o8 + 13] = seeds[so + 1];
          u8[o8 + 14] = seeds[so + 2];
          u8[o8 + 15] = seeds[so + 3];
          outIdx++;
        }
      }
    } else {
      const uArr = frame.u;
      const vArr = frame.v;
      const depthMm = frame.depthMm;
      const ir16 = frame.ir16;
      const noise = frame.noiseDeltaMm;
      const flags = frame.flags;

      for (let s = 0; s < budget; s++) {
        phase += GOLDEN_CONJ;
        if (phase >= 1.0) phase -= 1.0;
        let pi = Math.floor(phase * n);
        if ((flags && (flags[pi] & 1)) || depthMm[pi] === 0) {
          let found = -1;
          for (let k = 1; k <= 12; k++) {
            const cand = (pi + k) % n;
            if ((!flags || (flags[cand] & 1) === 0) && depthMm[cand] > 0) {
              found = cand;
              break;
            }
          }
          if (found < 0) continue;
          pi = found;
        }
        const o16 = outIdx * 8;
        const o8 = outIdx * 16;
        u16[o16 + 0] = uArr[pi];
        u16[o16 + 1] = vArr[pi];
        u16[o16 + 2] = depthMm[pi];
        u16[o16 + 3] = ir16 ? ir16[pi] : 0;
        i16[o16 + 4] = noise ? noise[pi] : 0;
        i16[o16 + 5] = 0;
        const so = s * 4;
        u8[o8 + 12] = seeds[so + 0];
        u8[o8 + 13] = seeds[so + 1];
        u8[o8 + 14] = seeds[so + 2];
        u8[o8 + 15] = seeds[so + 3];
        outIdx++;
      }
    }

    const gl = this.gl;
    if (outIdx > 0) {
      gl.bindBuffer(gl.ARRAY_BUFFER, beam.beamVbo);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, u8, 0, outIdx * 16);
      gl.bindBuffer(gl.ARRAY_BUFFER, null);
    }
    beam.beamCount = outIdx;
    beam.rayCount = Math.min(this._beamRayBudget, outIdx);
  }

  // -------------------------------------------------------------------------
  // Active-source helpers
  // -------------------------------------------------------------------------

  _getActiveLayer() {
    return this.state.source === 'live' ? this._liveLayer : this._demoLayer;
  }

  _getActiveCams() {
    return this.state.source === 'live' ? this._liveSorted : this._demoCams;
  }

  _getActiveCamById(sensorId) {
    return this.state.source === 'live'
      ? (this._liveSensors.get(sensorId) || null)
      : (this._demoCamsById.get(sensorId) || null);
  }

  _getActiveCablesMesh() {
    return this.state.source === 'live' ? this._liveCablesMesh : this._demoCablesMesh;
  }

  _getActiveCaptureMat() {
    return this.state.source === 'live' ? this._liveCaptureMat : IDENTITY_M4;
  }

  _isLiveUncalibrated() {
    if (this.state.source !== 'live' || this._hasFloorSnap) return false;
    for (let i = 0; i < this._liveSorted.length; i++) {
      if (this._liveSorted[i].calibrated) return false;
    }
    return true;
  }

  _isFloatFboSupported() {
    return Boolean(
      (this._subjectParticles && this._subjectParticles.isSupported()) ||
      this._hdrMode === 'RGBA16F'
    );
  }

  _computeLayerCentroid(layer, captureMat, maxPoints = CENTROID_SAMPLE_MAX) {
    if (!layer) return null;
    const sample = layer.sampleWorldPoints(maxPoints, captureMat);
    if (!sample || !(sample.count > 0) || !sample.positions) return null;
    const pos = sample.positions;
    const n = sample.count;
    let sx = 0, sy = 0, sz = 0, cnt = 0;
    for (let i = 0; i < n; i++) {
      const i3 = i * 3;
      const x = pos[i3], y = pos[i3 + 1], z = pos[i3 + 2];
      if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
      sx += x;
      sy += y;
      sz += z;
      cnt++;
    }
    if (cnt === 0) return null;
    return [sx / cnt, sy / cnt, sz / cnt];
  }

  // -------------------------------------------------------------------------
  // Demo dataset management
  // -------------------------------------------------------------------------

  _destroyDemoGpu() {
    const gl = this.gl;
    if (gl && !this._contextLost) {
      this._deleteMesh(this._demoCablesMesh);
      for (const c of this._demoCams) {
        this._deleteMesh(c.housing);
        this._deleteMesh(c.tripod);
        this._deleteMesh(c.emissiveLens);
        this._deleteMesh(c.frustumLine);
        this._deleteMesh(c.frustumCone);
        if (c.xyTex[MODE_UNBINNED]) gl.deleteTexture(c.xyTex[MODE_UNBINNED].tex);
        if (c.xyTex[MODE_BINNED]) gl.deleteTexture(c.xyTex[MODE_BINNED].tex);
        this._deleteBeamGpu(c.beam);
        if (c.floorCloud) {
          gl.deleteVertexArray(c.floorCloud.vao);
          gl.deleteBuffer(c.floorCloud.uvzVbo);
          gl.deleteBuffer(c.floorCloud.irVbo);
          gl.deleteBuffer(c.floorCloud.visVbo);
        }
      }
    }
    this._demoCablesMesh = null;
    this._demoCams = [];
    this._demoCamsById.clear();
    this._demoSyncedMode = '';
    this._demoSyncedKey = '';
  }

  setDataset(dataset) {
    if (!dataset || !dataset.calibration || !Array.isArray(dataset.calibration.cameras)) {
      throw new Error('setDataset expects a valid K4aDataset with calibration.cameras.');
    }
    if (this._disposed) return;
    this._dataset = dataset;
    this._frameAccum = 0;
    this._lastNowMs = null;

    const nFrames = Math.max(1, dataset.nFrames || 1);
    this.state.frameIndex = ((this.state.frameIndex % nFrames) + nFrames) % nFrames;

    if (!this._isGlReady()) {
      this._rebuildDemoCpuOnly();
      if (this.state.source === 'demo') {
        this._emitSensorsChange();
        this._emitStats(nowMs(), true);
      }
      return;
    }

    this._rebuildDemoGpu();
    const t = nowMs();
    if (this.state.source === 'demo') {
      if (this._activePreset) {
        this.setCameraPreset(this._activePreset, { instant: true });
      }
      this._emitSensorsChange();
      this._emitStats(t, true);
      if (!this.isXrPresenting()) {
        this._renderDesktopFrame(t, { invokeTick: false });
      }
    }
  }

  _rebuildDemoCpuOnly() {
    const cal = this._dataset.calibration;
    this._demoCams = [];
    this._demoCamsById.clear();
    for (let i = 0; i < cal.cameras.length; i++) {
      const cam = cal.cameras[i];
      const ext = cam.extrinsics || {};
      const rRow = ext.depth_to_world_R || [1, 0, 0, 0, -1, 0, 0, 0, -1];
      const tD2w = (ext.depth_to_world_t_m || [0, 1.24, 0]).slice(0, 3);
      const hRow = ext.housing_to_world_R || rRow;
      const style = getSensorStyle(i, cam);
      const visible = this._demoVis.has(i) ? this._demoVis.get(i) : true;
      const modes = this._extractDemoModes(cam);
      const rec = {
        sensorId: i,
        slotIndex: i,
        rawCam: cam,
        label: cam.id || `K${i}`,
        role: cam.role || (i === 0 ? 'Master' : `Sub ${i}`),
        syncDelayUsec: Number.isFinite(cam.sync_delay_usec) ? cam.sync_delay_usec : i * 160,
        style,
        colorHex: style.hex,
        colorLin: balancedLinearColor(style),
        visible,
        calibrated: true,
        hasTripod: true,
        tD2w,
        rMat3: m3FromRowMajor(rRow),
        dFwd: v3Norm([rRow[2], rRow[5], rRow[8]], [0, 0, -1]),
        hRight: v3Norm([hRow[0], hRow[3], hRow[6]], [1, 0, 0]),
        hUp: v3Norm([hRow[1], hRow[4], hRow[7]], [0, 1, 0]),
        hBack: v3Norm([hRow[2], hRow[5], hRow[8]], [0, 0, 1]),
        lensOrigin: tD2w.slice(),
        labelAnchor: [tD2w[0], tD2w[1] + 0.13, tD2w[2]],
        modes,
        tripodCenter: [tD2w[0], tD2w[2]],
        tripodFeet: extractTripodFeet(null, tD2w).feet,
        housing: null,
        tripod: null,
        emissiveLens: null,
        frustumLine: null,
        frustumCone: null,
        calibs: { [MODE_UNBINNED]: null, [MODE_BINNED]: null },
        xyTex: { [MODE_UNBINNED]: null, [MODE_BINNED]: null },
        beam: null,
        beamDirty: false,
        floorCloud: null,
      };
      this._demoCams.push(rec);
      this._demoCamsById.set(i, rec);
    }
  }

  _extractDemoModes(cam) {
    const modes = {};
    for (const mk of [MODE_UNBINNED, MODE_BINNED]) {
      const mc = cam.modes && cam.modes[mk];
      if (mc && mc.parameters) {
        modes[mk] = {
          cx: mc.parameters.cx,
          cy: mc.parameters.cy,
          fx: mc.parameters.fx,
          fy: mc.parameters.fy,
          w: mc.resolution_width ?? mc.width ?? 0,
          h: mc.resolution_height ?? mc.height ?? 0,
        };
      }
    }
    return modes;
  }

  _rebuildDemoGpu() {
    const dataset = this._dataset;
    const gl = this.gl;
    if (!dataset || !this._isGlReady()) return;

    if (this._demoLayer) this._demoLayer.clear();
    this._destroyDemoGpu();
    this._drainGlErrors();

    const cal = dataset.calibration;
    const rig = buildSceneRigMeshes(cal);
    this._demoCablesMesh = this._uploadPbrMesh(rig.cables);

    const nCams = cal.cameras.length;
    for (let i = 0; i < nCams; i++) {
      const cam = cal.cameras[i];
      const rigCam = rig.cameras[i] || {};
      const ext = cam.extrinsics;
      const rRow = ext.depth_to_world_R;
      const tD2w = ext.depth_to_world_t_m.slice(0, 3);
      const rMat3 = m3FromRowMajor(rRow);
      const dFwd = v3Norm([rRow[2], rRow[5], rRow[8]], [0, 0, -1]);

      const hRow = ext.housing_to_world_R || rRow;
      const hRight = v3Norm([hRow[0], hRow[3], hRow[6]], [1, 0, 0]);
      const hUp = v3Norm([hRow[1], hRow[4], hRow[7]], [0, 1, 0]);
      const hBack = v3Norm([hRow[2], hRow[5], hRow[8]], [0, 0, 1]);

      const style = getSensorStyle(i, cam);
      const colorLin = balancedLinearColor(style);

      const calibU = k4aCameraToSensorCalib(cam, MODE_UNBINNED, i, dataset);
      const xyU = calibU.xyTable;
      const xyTexU = xyU ? uploadXyTableTexture(gl, xyU) : null;
      const frustum = xyU
        ? buildFrustumGeometry(cam, xyU, { nearM: 0.50, midM: 2.18, farM: 2.85 })
        : null;
      const { line: frustumLine, cone: frustumCone } = this._uploadFrustum(frustum);
      const hasTripod = Boolean(rigCam.hasTripod !== undefined ? rigCam.hasTripod : rigCam.tripod);
      const tripodFootInfo = extractTripodFeet(rigCam.tripod, tD2w);

      const lensOrigin = rigCam.lensOriginWorld ? rigCam.lensOriginWorld.slice(0, 3) : tD2w.slice();
      const labelAnchor = rigCam.labelAnchorWorld
        ? rigCam.labelAnchorWorld.slice(0, 3)
        : [tD2w[0], tD2w[1] + 0.13, tD2w[2]];
      const visible = this._demoVis.has(i) ? this._demoVis.get(i) : true;

      const rec = {
        sensorId: i,
        slotIndex: i,
        rawCam: cam,
        label: cam.id || `K${i}`,
        role: cam.role || (i === 0 ? 'Master' : `Sub ${i}`),
        syncDelayUsec: Number.isFinite(cam.sync_delay_usec) ? cam.sync_delay_usec : i * 160,
        style,
        colorHex: style.hex,
        colorLin,
        visible,
        calibrated: true,
        hasTripod,
        tD2w,
        rMat3,
        dFwd,
        hRight,
        hUp,
        hBack,
        lensOrigin,
        labelAnchor,
        modes: this._extractDemoModes(cam),
        tripodCenter: tripodFootInfo.center,
        tripodFeet: tripodFootInfo.feet,
        housing: this._uploadPbrMesh(rigCam.housing),
        tripod: this._uploadPbrMesh(rigCam.tripod),
        emissiveLens: this._uploadPbrMesh(rigCam.emissiveLens),
        frustumLine,
        frustumCone,
        calibs: { [MODE_UNBINNED]: calibU, [MODE_BINNED]: null },
        xyTex: { [MODE_UNBINNED]: xyTexU, [MODE_BINNED]: null },
        beam: this._createBeamGpu(),
        beamDirty: true,
        floorCloud: null,
      };
      this._demoCams.push(rec);
      this._demoCamsById.set(i, rec);

      if (this._demoLayer) {
        this._demoLayer.setSensorStyle(i, style, i);
        this._demoLayer.setSensorVisible(i, visible);
      }
    }

    this._syncDemoFrame(true);
    if (this.state.source === 'demo') {
      this._subjectParticlesNeedSeed = true;
      this._subjectParticlesDirty = true;
      this._syncDemoSkeleton();
    }

    const err = this._drainGlErrors();
    if (err) this._lastGlError = err;
  }

  _ensureDemoModeCalib(cam, mode) {
    const targetMode = (mode === MODE_BINNED && cam.rawCam.modes && cam.rawCam.modes[MODE_BINNED])
      ? MODE_BINNED
      : MODE_UNBINNED;
    if (!cam.calibs[targetMode]) {
      cam.calibs[targetMode] = k4aCameraToSensorCalib(
        cam.rawCam,
        targetMode,
        cam.sensorId,
        this._dataset,
      );
    }
    if (!cam.xyTex[targetMode] && cam.calibs[targetMode].xyTable && this._isGlReady()) {
      cam.xyTex[targetMode] = uploadXyTableTexture(this.gl, cam.calibs[targetMode].xyTable);
    }
    return { calib: cam.calibs[targetMode], xyTex: cam.xyTex[targetMode] };
  }

  _syncDemoFrame(force = false) {
    const ds = this._dataset;
    if (!ds || !this._demoLayer || !this._isGlReady()) return;
    const mode = this.state.depthMode;
    const fi = this.state.frameIndex;
    const key = `${mode}:${fi}`;
    if (!force && this._demoSyncedKey === key) return;

    const modeChanged = force || this._demoSyncedMode !== mode;
    const nDataCams = ds.nCams ?? this._demoCams.length;
    for (let i = 0; i < this._demoCams.length; i++) {
      const c = this._demoCams[i];
      if (modeChanged) {
        const { calib, xyTex } = this._ensureDemoModeCalib(c, mode);
        this._demoLayer.setSensorCalib(c.sensorId, calib, xyTex);
      }
      if (i < nDataCams) {
        const nf = k4aFrameToNormalized(ds, fi, i, mode);
        this._demoLayer.setFrame(c.sensorId, nf, null);
      }
      c.beamDirty = true;
    }

    this._demoSyncedMode = mode;
    this._demoSyncedKey = key;
    if (this.state.source === 'demo') {
      this._syncDemoSkeleton();
      this._syncAvatarPoseForSource({ force: false });
      this._subjectParticlesDirty = true;
    }
  }

  _getDemoSkeletonFrame(frameIndex) {
    const ds = this._dataset;
    if (!ds) return null;
    if (typeof ds.getSkeleton === 'function') {
      const res = ds.getSkeleton(frameIndex);
      if (res && res.joints) return res;
    }
    const skel = ds.calibration && ds.calibration.skeleton;
    if (!skel || !Array.isArray(skel.frames)) return null;
    const joints = skel.frames[frameIndex];
    if (!joints || !joints.length) return null;
    return { joints, bones: Array.isArray(skel.bones) ? skel.bones : [] };
  }

  _syncDemoSkeleton() {
    if (!this._overlays) return;
    if (this.state.source !== 'demo') {
      this._overlays.setDemoSkeleton(null);
      return;
    }
    const sk = this._getDemoSkeletonFrame(this.state.frameIndex);
    if (sk) {
      this._overlays.setDemoSkeleton(sk.joints, sk.bones);
    } else {
      this._overlays.setDemoSkeleton(null);
    }
  }

  _ensureFloorCloud(cam, frameIdx) {
    const ds = this._dataset;
    const gl = this.gl;
    if (!ds || !this._isGlReady() || typeof ds.getFloorTemplate !== 'function') return null;

    if (!cam.floorCloud) {
      const tpl = ds.getFloorTemplate(cam.sensorId, 4);
      if (!tpl || !tpl.count) return null;
      const n = tpl.count;
      const uvz = new Uint16Array(n * 3);
      const irNorm = new Float32Array(n);
      let maxIr = 0;
      for (let i = 0; i < n; i++) {
        if (tpl.ir[i] > maxIr) maxIr = tpl.ir[i];
      }
      const isRawIr = maxIr > 2.0;
      const denom = isRawIr ? Math.max(maxIr * 0.85, 900) : 1.0;
      for (let i = 0; i < n; i++) {
        uvz[i * 3 + 0] = tpl.u[i];
        uvz[i * 3 + 1] = tpl.v[i];
        uvz[i * 3 + 2] = tpl.zMm[i];
        const raw = Math.max(0, tpl.ir[i]);
        irNorm[i] = isRawIr ? clamp(Math.sqrt(raw / denom), 0, 1) : clamp(raw, 0, 1);
      }
      const vis = new Uint8Array(n);
      vis.fill(1);

      const vao = gl.createVertexArray();
      const uvzVbo = gl.createBuffer();
      const irVbo = gl.createBuffer();
      const visVbo = gl.createBuffer();
      gl.bindVertexArray(vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, uvzVbo);
      gl.bufferData(gl.ARRAY_BUFFER, uvz, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 2, gl.UNSIGNED_SHORT, false, 6, 0);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 1, gl.UNSIGNED_SHORT, false, 6, 4);

      gl.bindBuffer(gl.ARRAY_BUFFER, irVbo);
      gl.bufferData(gl.ARRAY_BUFFER, irNorm, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(2);
      gl.vertexAttribPointer(2, 1, gl.FLOAT, false, 0, 0);

      gl.bindBuffer(gl.ARRAY_BUFFER, visVbo);
      gl.bufferData(gl.ARRAY_BUFFER, vis, gl.DYNAMIC_DRAW);
      gl.enableVertexAttribArray(3);
      gl.vertexAttribPointer(3, 1, gl.UNSIGNED_BYTE, false, 0, 0);
      gl.bindVertexArray(null);
      gl.bindBuffer(gl.ARRAY_BUFFER, null);

      cam.floorCloud = { tpl, vao, uvzVbo, irVbo, visVbo, vis, count: n, uploadedFrame: -1 };
    }

    const fc = cam.floorCloud;
    if (fc.uploadedFrame !== frameIdx) {
      const grid = ds.getDepthGrid(MODE_UNBINNED, frameIdx, cam.sensorId);
      const W = ds.width || 640;
      const { u, v, zMm } = fc.tpl;
      const vis = fc.vis;
      const n = fc.count;
      if (grid) {
        for (let i = 0; i < n; i++) {
          const d = grid[v[i] * W + u[i]];
          vis[i] = (d > 0 && d < zMm[i]) ? 0 : 1;
        }
      } else {
        vis.fill(1);
      }
      gl.bindBuffer(gl.ARRAY_BUFFER, fc.visVbo);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, vis);
      gl.bindBuffer(gl.ARRAY_BUFFER, null);
      fc.uploadedFrame = frameIdx;
    }
    return fc;
  }

  // -------------------------------------------------------------------------
  // Live stream ingestion (dynamic 1..N sensors)
  // -------------------------------------------------------------------------

  _refreshLiveOrder() {
    this._liveSorted = Array.from(this._liveSensors.values()).sort((a, b) => a.sensorId - b.sensorId);
    for (let i = 0; i < this._liveSorted.length; i++) {
      const rec = this._liveSorted[i];
      rec.slotIndex = i;
      if (this._liveRigRef !== null) {
        rec.role = rec.sensorId === this._liveRigRef ? 'Master' : `Sub ${rec.sensorId}`;
      } else {
        rec.role = i === 0 ? 'Master' : `Sub ${i}`;
      }
      if (this._liveLayer) {
        this._liveLayer.setSensorStyle(rec.sensorId, rec.style, i);
      }
    }
  }

  _ensureLiveSensor(sid) {
    let rec = this._liveSensors.get(sid);
    if (rec) return { rec, isNew: false };

    const style = getSensorStyle(sid);
    const visible = this._liveVis.has(sid) ? this._liveVis.get(sid) : true;
    const poseEntry = this._liveRigPoses.get(sid) || null;
    const rig = poseEntry ? { R: poseEntry.R.slice(), t: poseEntry.t.slice() } : null;
    const manualRot = this._liveManualRotations.has(sid) ? this._liveManualRotations.get(sid) : null;
    const rotationMode = manualRot !== null ? manualRot : 'auto';
    const rotation = manualRot !== null ? manualRot : 0;
    const displayRig = rig || rollPoseForRotation(rotation);

    rec = {
      sensorId: sid,
      slotIndex: this._liveSensors.size,
      label: `K${sid}`,
      role: 'Sub',
      syncDelayUsec: null,
      style,
      colorHex: style.hex,
      colorLin: balancedLinearColor(style),
      visible,
      calib: null,
      xyTex: null,
      xyKey: null,
      rig,
      displayRig,
      rotation,
      rotationMode,
      autoRotation: 0,
      rms: poseEntry ? poseEntry.rms : null,
      pairs: poseEntry ? poseEntry.pairs : null,
      calibrated: false,
      hasTripod: false,
      frameWidth: 0,
      frameHeight: 0,
      d2w: composeDepthToWorld(displayRig, this._liveCaptureMat),
      tD2w: [0, 0, 0],
      rMat3: new Float32Array(9),
      dFwd: [0, 0, -1],
      hRight: [1, 0, 0],
      hUp: [0, 1, 0],
      hBack: [0, 0, 1],
      lensOrigin: [0, 0, 0],
      labelAnchor: [0, 0.13, 0],
      tripodCenter: [0, 0],
      tripodFeet: [[0, 0], [0, 0], [0, 0]],
      cableInfo: null,
      housing: null,
      tripod: null,
      emissiveLens: null,
      frustumLine: null,
      frustumCone: null,
      beam: null,
      beamDirty: false,
      lastGravityRaw: null,
      gravityCap: null,
    };

    const prevSize = this._liveSensors.size;
    this._liveSensors.set(sid, rec);
    this._refreshLiveOrder();

    if (this._liveLayer) {
      this._liveLayer.setSensorStyle(sid, style, rec.slotIndex);
      this._liveLayer.setSensorVisible(sid, visible);
      if (displayRig) this._liveLayer.setSensorRig(sid, displayRig);
    }

    // If a second sensor joins while floor-snapped, the first sensor's single-cam
    // calibrated flag flips when it has no rig pose.
    if (this._hasFloorSnap && prevSize === 1) {
      for (const other of this._liveSorted) {
        if (other !== rec) {
          this._rebuildLiveSensorRig(other);
          this._rebuildLiveSensorFrustum(other);
        }
      }
    }
    this._rebuildLiveSensorRig(rec);
    this._rebuildLiveCables();
    return { rec, isNew: true };
  }

  _computeDisplayRig(rec) {
    return rec.rig || rollPoseForRotation(rec.rotation);
  }

  _calibWithDisplayRig(rec) {
    if (!rec.calib) return null;
    return rec.calib.rig === rec.displayRig ? rec.calib : { ...rec.calib, rig: rec.displayRig };
  }

  _getDisplayRigMap() {
    const out = new Map();
    for (const [sid, pose] of this._liveRigPoses) {
      out.set(sid, pose);
    }
    for (let i = 0; i < this._liveSorted.length; i++) {
      const rec = this._liveSorted[i];
      if (rec.displayRig) out.set(rec.sensorId, rec.displayRig);
      else out.delete(rec.sensorId);
    }
    return out;
  }

  _syncEnvRigPoses() {
    if (!this._envLayer) return;
    this._envLayer.updateRigPoses(this._getDisplayRigMap());
    if (this._envLayer.hasContent()) {
      if (this._envParticles && this._envParticles.getOptions().enabled && this._envParticles.isSupported()) {
        const pts = this._envLayer.getPoints();
        this._envParticles.seedFrom(pts.positions, pts.rgb, pts.count);
        this._envParticlesNeedSeed = false;
      } else {
        this._envParticlesNeedSeed = true;
      }
    }
  }

  _effectiveGravityCap(rec) {
    if (!rec || rec.rotationMode === 'auto') return rec ? rec.gravityCap : null;
    const manualRot = rec.rotationMode;
    if (rec.lastGravityRaw && rec.lastGravityRaw.kind === 'depth') {
      const eg = effectiveGravityView(rec.lastGravityRaw.gravity, manualRot);
      return eg ? gravityToCapture({ kind: 'depth', gravity: eg }, { rig: rec.displayRig }) : null;
    }
    const nominalRaw = gravityViewForRotation(manualRot);
    const nominalCap = gravityToCapture({ kind: 'depth', gravity: nominalRaw }, { rig: rec.displayRig });
    if (rec.gravityCap && v3IsFinite(rec.gravityCap) && v3Len(rec.gravityCap) > 1e-6 && nominalCap) {
      const gn = v3Norm(rec.gravityCap, [0, -1, 0]);
      const nn = v3Norm(nominalCap, [0, -1, 0]);
      const dot = gn[0] * nn[0] + gn[1] * nn[1] + gn[2] * nn[2];
      if (dot >= Math.cos((55 * Math.PI) / 180)) return gn;
    }
    return nominalCap;
  }

  _rebuildLiveSensorRig(rec) {
    const d2w = composeDepthToWorld(rec.displayRig, this._liveCaptureMat);
    const calibrated = Boolean(rec.rig) || (this._hasFloorSnap && this._liveSensors.size === 1);
    rec.calibrated = calibrated;
    rec.d2w = d2w;
    rec.tD2w = [d2w[12], d2w[13], d2w[14]];
    rec.rMat3 = m3FromM4(d2w);
    rec.dFwd = v3Norm([d2w[8], d2w[9], d2w[10]], [0, 0, -1]);

    this._deleteMesh(rec.housing);
    this._deleteMesh(rec.tripod);
    this._deleteMesh(rec.emissiveLens);
    rec.housing = null;
    rec.tripod = null;
    rec.emissiveLens = null;
    rec.cableInfo = null;

    if (!this._isGlReady()) {
      rec.hasTripod = false;
      rec.lensOrigin = rec.tD2w.slice();
      rec.labelAnchor = [rec.tD2w[0], rec.tD2w[1] + 0.13, rec.tD2w[2]];
      rec.hRight = v3Norm([d2w[0], d2w[1], d2w[2]], [1, 0, 0]);
      rec.hUp = v3Norm([-d2w[4], -d2w[5], -d2w[6]], [0, 1, 0]);
      rec.hBack = v3Norm([-d2w[8], -d2w[9], -d2w[10]], [0, 0, 1]);
      rec.tripodCenter = [rec.tD2w[0], rec.tD2w[2]];
      rec.tripodFeet = [
        [rec.tD2w[0], rec.tD2w[2]],
        [rec.tD2w[0], rec.tD2w[2]],
        [rec.tD2w[0], rec.tD2w[2]],
      ];
      return;
    }

    const built = buildSensorRigMesh(
      {
        sensorId: rec.sensorId,
        slotIndex: rec.slotIndex,
        id: rec.label,
        label: rec.label,
        role: rec.role,
        color_rgb: rec.style.srgb,
        color_hex: rec.style.hex,
        depthToWorld: d2w,
        calibrated,
      },
      { showTripod: 'auto', floorY: 0 },
    );

    rec.housing = this._uploadPbrMesh(built.housing);
    rec.tripod = this._uploadPbrMesh(built.tripod);
    rec.emissiveLens = this._uploadPbrMesh(built.emissiveLens);
    rec.hasTripod = Boolean(built.hasTripod);
    rec.lensOrigin = (built.lensOrigin || rec.tD2w).slice(0, 3);
    rec.labelAnchor = (built.labelAnchor || [rec.tD2w[0], rec.tD2w[1] + 0.13, rec.tD2w[2]]).slice(0, 3);
    if (built.meta) {
      rec.dFwd = built.meta.dFwd.slice(0, 3);
      rec.hRight = built.meta.hRight.slice(0, 3);
      rec.hUp = built.meta.hUp.slice(0, 3);
      rec.hBack = built.meta.hBack.slice(0, 3);
      rec.cableInfo = built.meta.cableInfo || null;
    }
    if (rec.hasTripod && built.tripod) {
      const footInfo = extractTripodFeet(built.tripod, rec.tD2w);
      rec.tripodCenter = footInfo.center;
      rec.tripodFeet = footInfo.feet;
    } else {
      rec.tripodCenter = [rec.tD2w[0], rec.tD2w[2]];
      rec.tripodFeet = [
        [rec.tD2w[0], rec.tD2w[2]],
        [rec.tD2w[0], rec.tD2w[2]],
        [rec.tD2w[0], rec.tD2w[2]],
      ];
    }
  }

  _rebuildLiveSensorFrustum(rec) {
    this._deleteMesh(rec.frustumLine);
    this._deleteMesh(rec.frustumCone);
    rec.frustumLine = null;
    rec.frustumCone = null;
    if (!this._isGlReady() || !rec.calib || !rec.calib.xyTable) return;
    const g2w = composeGridToWorld(rec.calib.extrinsic || null, rec.displayRig, this._liveCaptureMat);
    const clipFloor = Boolean(rec.calibrated || this._hasFloorSnap);
    const frustum = buildFrustumGeometry(
      { gridToWorld: g2w },
      rec.calib.xyTable,
      { nearM: 0.50, midM: 2.18, farM: 2.85, floorY: 0, clipFloor },
    );
    const { line, cone } = this._uploadFrustum(frustum);
    rec.frustumLine = line;
    rec.frustumCone = cone;
  }

  _rebuildLiveCables() {
    this._deleteMesh(this._liveCablesMesh);
    this._liveCablesMesh = null;
    if (!this._isGlReady()) return;
    const entries = [];
    for (let i = 0; i < this._liveSorted.length; i++) {
      const r = this._liveSorted[i];
      if (r.hasTripod && r.calibrated && r.cableInfo && r.cableInfo.outerLeg) {
        entries.push(r.cableInfo);
      }
    }
    if (entries.length < 2) return;
    const mesh = buildSyncCables(entries, { floorY: 0, includeUsb: false });
    this._liveCablesMesh = this._uploadPbrMesh(mesh);
  }

  _rebuildAllLiveRigs() {
    for (let i = 0; i < this._liveSorted.length; i++) {
      const rec = this._liveSorted[i];
      this._rebuildLiveSensorRig(rec);
      this._rebuildLiveSensorFrustum(rec);
    }
    this._rebuildLiveCables();
  }

  _destroyLiveSensorGpu(rec) {
    this._deleteMesh(rec.housing);
    this._deleteMesh(rec.tripod);
    this._deleteMesh(rec.emissiveLens);
    this._deleteMesh(rec.frustumLine);
    this._deleteMesh(rec.frustumCone);
    rec.housing = null;
    rec.tripod = null;
    rec.emissiveLens = null;
    rec.frustumLine = null;
    rec.frustumCone = null;
    if (rec.xyTex && rec.xyTex.tex && this.gl && !this._contextLost) {
      this.gl.deleteTexture(rec.xyTex.tex);
    }
    rec.xyTex = null;
    rec.xyKey = null;
    this._deleteBeamGpu(rec.beam);
    rec.beam = null;
  }

  _destroyLiveGpu() {
    this._deleteMesh(this._liveCablesMesh);
    this._liveCablesMesh = null;
    for (const rec of this._liveSensors.values()) {
      this._destroyLiveSensorGpu(rec);
    }
  }

  _syncGravityVectors() {
    if (!this._overlays) return;
    const entries = [];
    for (let i = 0; i < this._liveSorted.length; i++) {
      const rec = this._liveSorted[i];
      if (!rec.gravityCap || !v3IsFinite(rec.gravityCap)) continue;
      const gWorld = m4TransformDir(this._liveCaptureMat, rec.gravityCap);
      if (v3Len(gWorld) < 1e-6) continue;
      entries.push({
        origin: [rec.tD2w[0], rec.tD2w[1], rec.tD2w[2]],
        down: v3Norm(gWorld, [0, -1, 0]),
        color: rec.style.srgb.slice(),
      });
    }
    this._overlays.setGravityVectors(entries);
  }

  _prepareCalib(sid, rawCalib, existingCalib = null) {
    if (!rawCalib || typeof rawCalib !== 'object') return null;
    let calib = rawCalib;
    if (!calib.key && calib.depth) {
      const norm = normalizeSensorCalib({ ...rawCalib, sensorId: sid }, existingCalib);
      if (norm) calib = norm;
    } else if (
      existingCalib &&
      existingCalib.key &&
      calib.key === existingCalib.key &&
      existingCalib.xyTable &&
      !calib.xyTable
    ) {
      calib = { ...calib, xyTable: existingCalib.xyTable };
    }
    ensureCalibXyTable(calib);
    return calib;
  }

  setLiveSensorCalib(sensorId, normalizedCalib) {
    if (this._disposed) return;
    const sid = Number(sensorId);
    if (!Number.isFinite(sid)) return;

    if (!normalizedCalib) {
      const rec = this._liveSensors.get(sid);
      if (!rec) return;
      rec.calib = null;
      if (rec.xyTex && rec.xyTex.tex && this._isGlReady()) {
        this.gl.deleteTexture(rec.xyTex.tex);
      }
      rec.xyTex = null;
      rec.xyKey = null;
      this._deleteMesh(rec.frustumLine);
      this._deleteMesh(rec.frustumCone);
      rec.frustumLine = null;
      rec.frustumCone = null;
      if (this._liveLayer) this._liveLayer.setSensorCalib(sid, null);
      if (this.state.source === 'live') this._emitSensorsChange();
      return;
    }

    const { rec, isNew } = this._ensureLiveSensor(sid);
    const prevCalib = rec.calib;
    const prevHadCalib = Boolean(prevCalib && prevCalib.depth && prevCalib.xyTable);
    const prevW = prevCalib && prevCalib.depth ? prevCalib.depth.w : 0;
    const prevH = prevCalib && prevCalib.depth ? prevCalib.depth.h : 0;
    const prevExt = prevCalib ? prevCalib.extrinsic || null : null;
    const prevRig = rec.rig;
    const prevDisplayRig = rec.displayRig;
    const prevRot = rec.rotation;
    const prevRotMode = rec.rotationMode;

    const prepared = this._prepareCalib(sid, normalizedCalib, prevCalib);
    if (!prepared) return;

    const hasExplicitRig = normalizedCalib.rig !== undefined;
    let nextRig = prevRig;
    if (hasExplicitRig) {
      nextRig = safeCloneRigidPose(normalizedCalib.rig);
      if (nextRig) {
        const prevMeta = this._liveRigPoses.get(sid);
        const samePose = prevMeta && sameRigidPose(prevMeta, nextRig);
        rec.rms = samePose ? prevMeta.rms : null;
        rec.pairs = samePose ? prevMeta.pairs : null;
        this._liveRigPoses.set(sid, {
          R: nextRig.R.slice(),
          t: nextRig.t.slice(),
          rms: rec.rms,
          pairs: rec.pairs,
        });
      } else {
        this._liveRigPoses.delete(sid);
        rec.rms = null;
        rec.pairs = null;
      }
    }

    const nextCalib = prepared.rig === nextRig ? prepared : { ...prepared, rig: nextRig };
    rec.calib = nextCalib;
    rec.rig = nextRig;

    const rawRotMode = normalizedCalib.rotationMode !== undefined
      ? normalizedCalib.rotationMode
      : normalizedCalib.rotation_mode;
    const parsedRotMode = parseRotationMode(rawRotMode);
    if (parsedRotMode !== null) {
      rec.rotationMode = parsedRotMode;
      if (parsedRotMode === 'auto') {
        this._liveManualRotations.delete(sid);
      } else {
        this._liveManualRotations.set(sid, parsedRotMode);
      }
    }
    if (rec.rotationMode === 'auto') {
      if (normalizedCalib.rotation !== undefined && normalizedCalib.rotation !== null) {
        rec.autoRotation = normalizeRotationCw(normalizedCalib.rotation);
      }
      rec.rotation = rec.autoRotation;
    } else {
      rec.rotation = rec.rotationMode;
    }
    const nextDisplayRig = this._computeDisplayRig(rec);
    rec.displayRig = nextDisplayRig;

    let xyChanged = false;
    const xyTable = nextCalib.xyTable || null;
    const nextKey = nextCalib.key || null;
    if (xyTable && this._isGlReady()) {
      const sameKey = nextKey !== null && rec.xyKey === nextKey &&
        rec.xyTex && rec.xyTex.width === xyTable.width && rec.xyTex.height === xyTable.height;
      if (!sameKey) {
        rec.xyTex = uploadXyTableTexture(this.gl, xyTable, rec.xyTex);
        rec.xyKey = nextKey;
        xyChanged = true;
      }
    } else if (!xyTable && rec.xyTex) {
      if (this._isGlReady()) this.gl.deleteTexture(rec.xyTex.tex);
      rec.xyTex = null;
      rec.xyKey = null;
      xyChanged = true;
    }

    if (this._liveLayer) {
      this._liveLayer.setSensorCalib(sid, this._calibWithDisplayRig(rec), rec.xyTex);
    }

    const rigChanged = !sameRigidPose(prevRig, nextRig);
    const displayRigChanged = !sameRigidPose(prevDisplayRig, nextDisplayRig);
    const rotChanged = prevRot !== rec.rotation || prevRotMode !== rec.rotationMode;
    const extChanged = !sameRigidPose(prevExt, nextCalib.extrinsic || null);
    if (rigChanged || displayRigChanged) {
      this._rebuildLiveSensorRig(rec);
      this._rebuildLiveCables();
      if (rec.lastGravityRaw && rec.lastGravityRaw.kind === 'depth') {
        rec.gravityCap = gravityToCapture(rec.lastGravityRaw, { rig: nextDisplayRig });
      }
      this._syncGravityVectors();
      if (displayRigChanged && this._envLayer && this._envLayer.hasContent()) {
        this._syncEnvRigPoses();
      }
    }
    if (isNew || rigChanged || displayRigChanged || extChanged || xyChanged) {
      this._rebuildLiveSensorFrustum(rec);
    }
    if (xyChanged || isNew || displayRigChanged) {
      rec.beamDirty = true;
      if (this.state.source === 'live') this._subjectParticlesDirty = true;
    }

    const hasCalib = Boolean(nextCalib.depth && nextCalib.xyTable);
    const nextW = nextCalib.depth ? nextCalib.depth.w : 0;
    const nextH = nextCalib.depth ? nextCalib.depth.h : 0;
    if (
      this.state.source === 'live' &&
      (isNew || rigChanged || displayRigChanged || rotChanged || xyChanged || prevHadCalib !== hasCalib || prevW !== nextW || prevH !== nextH)
    ) {
      this._emitSensorsChange();
      this._emitStats(nowMs(), true);
    }
  }

  setLiveRigPoses(msg) {
    if (this._disposed) return;
    const nextMap = new Map();
    const rawRef = msg && msg.ref !== undefined && msg.ref !== null ? Number(msg.ref) : NaN;
    this._liveRigRef = Number.isFinite(rawRef) ? rawRef : null;

    const sensorsObj = (msg && msg.sensors && typeof msg.sensors === 'object') ? msg.sensors : null;
    if (sensorsObj) {
      const entries = sensorsObj instanceof Map ? sensorsObj.entries() : Object.entries(sensorsObj);
      for (const [k, v] of entries) {
        const sid = Number(k);
        if (!Number.isFinite(sid) || !v || !v.R) continue;
        const pose = safeCloneRigidPose(v);
        if (!pose) continue;
        nextMap.set(sid, {
          R: pose.R,
          t: pose.t,
          rms: Number.isFinite(v.rms) ? v.rms : null,
          pairs: Number.isFinite(v.pairs) ? v.pairs : null,
        });
      }
    }

    this._liveRigPoses = nextMap;
    this._refreshLiveOrder();

    for (let i = 0; i < this._liveSorted.length; i++) {
      const rec = this._liveSorted[i];
      const entry = nextMap.get(rec.sensorId) || null;
      const rig = entry ? { R: entry.R.slice(), t: entry.t.slice() } : null;
      rec.rig = rig;
      rec.displayRig = this._computeDisplayRig(rec);
      rec.rms = entry ? entry.rms : null;
      rec.pairs = entry ? entry.pairs : null;
      if (rec.calib) {
        rec.calib = { ...rec.calib, rig };
      }
      if (this._liveLayer) {
        this._liveLayer.setSensorRig(rec.sensorId, rec.displayRig);
      }
      if (rec.lastGravityRaw && rec.lastGravityRaw.kind === 'depth') {
        rec.gravityCap = gravityToCapture(rec.lastGravityRaw, { rig: rec.displayRig });
      }
    }

    this._syncEnvRigPoses();

    this._rebuildAllLiveRigs();
    this._syncGravityVectors();
    if (this.state.source === 'live') {
      this._subjectParticlesDirty = true;
      this._emitSensorsChange();
      this._emitStats(nowMs(), true);
    }
  }

  setLiveSensorRotations(rotMap) {
    if (this._disposed) return;
    const nextMap = new Map();
    if (rotMap && typeof rotMap === 'object') {
      const entries = rotMap instanceof Map ? rotMap.entries() : Object.entries(rotMap);
      for (const [k, v] of entries) {
        const sid = Number(k);
        const mode = parseRotationMode(v);
        if (Number.isFinite(sid) && typeof mode === 'number') {
          nextMap.set(sid, mode);
        }
      }
    }
    this._liveManualRotations = nextMap;

    let anyChanged = false;
    let anyDispChanged = false;
    for (let i = 0; i < this._liveSorted.length; i++) {
      const rec = this._liveSorted[i];
      const manual = nextMap.has(rec.sensorId) ? nextMap.get(rec.sensorId) : null;
      const nextMode = manual !== null ? manual : 'auto';
      const nextRot = manual !== null ? manual : rec.autoRotation;
      if (rec.rotationMode !== nextMode || rec.rotation !== nextRot) {
        rec.rotationMode = nextMode;
        rec.rotation = nextRot;
        anyChanged = true;
      }
      const prevDisp = rec.displayRig;
      const nextDisp = this._computeDisplayRig(rec);
      if (!sameRigidPose(prevDisp, nextDisp)) {
        rec.displayRig = nextDisp;
        anyDispChanged = true;
        if (this._liveLayer) {
          this._liveLayer.setSensorRig(rec.sensorId, nextDisp);
        }
        if (rec.lastGravityRaw && rec.lastGravityRaw.kind === 'depth') {
          rec.gravityCap = gravityToCapture(rec.lastGravityRaw, { rig: nextDisp });
        }
        this._rebuildLiveSensorRig(rec);
        this._rebuildLiveSensorFrustum(rec);
        rec.beamDirty = true;
      }
    }

    if (anyDispChanged) {
      this._rebuildLiveCables();
      this._syncGravityVectors();
      if (this._envLayer && this._envLayer.hasContent()) {
        this._syncEnvRigPoses();
      }
      if (this.state.source === 'live') {
        this._subjectParticlesDirty = true;
      }
    }
    if ((anyChanged || anyDispChanged) && this.state.source === 'live') {
      this._emitSensorsChange();
      this._emitStats(nowMs(), true);
    }
  }

  pushLiveFrame(sensorId, normalizedFrame) {
    if (this._disposed || !normalizedFrame) return;
    if (this.state && this.state.timeFreeze) return;
    const sid = Number(sensorId);
    if (!Number.isFinite(sid)) return;

    const { rec, isNew } = this._ensureLiveSensor(sid);
    let dimsChanged = false;
    if (!rec.calib || !rec.calib.depth || !rec.calib.depth.w) {
      const fw = normalizedFrame.kind === 'depth'
        ? (normalizedFrame.gridW || 0)
        : (normalizedFrame.grid ? normalizedFrame.grid.width || 0 : 0);
      const fh = normalizedFrame.kind === 'depth'
        ? (normalizedFrame.gridH || 0)
        : (normalizedFrame.grid ? normalizedFrame.grid.height || 0 : 0);
      if (fw !== rec.frameWidth || fh !== rec.frameHeight) {
        rec.frameWidth = fw;
        rec.frameHeight = fh;
        dimsChanged = true;
      }
    }

    if (this._liveLayer) {
      this._liveLayer.setFrame(sid, normalizedFrame, null);
    }

    let rotChanged = false;
    if (normalizedFrame.gravity && v3IsFinite(normalizedFrame.gravity)) {
      rec.lastGravityRaw = {
        kind: normalizedFrame.kind,
        gravity: [
          normalizedFrame.gravity[0],
          normalizedFrame.gravity[1],
          normalizedFrame.gravity[2],
        ],
      };
      if (normalizedFrame.kind === 'depth') {
        // CPV3/CPV4 carry raw view-frame gravity; CPV1/CPV2 are already rolled by the relay.
        const gRot = rotationFromGravityView(normalizedFrame.gravity);
        if (gRot !== null && gRot !== rec.autoRotation) {
          rec.autoRotation = gRot;
          if (rec.rotationMode === 'auto' && rec.rotation !== gRot) {
            rec.rotation = gRot;
            rotChanged = true;
            const prevDisp = rec.displayRig;
            rec.displayRig = this._computeDisplayRig(rec);
            if (!sameRigidPose(prevDisp, rec.displayRig)) {
              if (this._liveLayer) this._liveLayer.setSensorRig(sid, rec.displayRig);
              this._rebuildLiveSensorRig(rec);
              this._rebuildLiveSensorFrustum(rec);
              this._rebuildLiveCables();
              if (this._envLayer && this._envLayer.hasContent()) {
                this._syncEnvRigPoses();
              }
            }
          }
        }
        rec.gravityCap = gravityToCapture(normalizedFrame, { rig: rec.displayRig });
      } else {
        rec.gravityCap = gravityToCapture(normalizedFrame, null);
      }
      this._syncGravityVectors();
    }

    if (normalizedFrame.kind === 'depth') {
      rec.beamDirty = true;
    } else if (rec.beam) {
      rec.beam.beamCount = 0;
      rec.beam.rayCount = 0;
      rec.beamDirty = false;
    }

    if (this.state.source === 'live') {
      this._subjectParticlesDirty = true;
      if (isNew || dimsChanged || rotChanged) {
        this._emitSensorsChange();
      }
      if (isNew) {
        this._emitStats(nowMs(), true);
      }
    }
  }

  removeLiveSensor(sensorId) {
    if (this._disposed) return;
    const sid = Number(sensorId);
    const rec = this._liveSensors.get(sid);
    if (!rec) return;

    this._destroyLiveSensorGpu(rec);
    this._liveSensors.delete(sid);
    if (this._liveLayer) this._liveLayer.removeSensor(sid);
    this._refreshLiveOrder();

    if (this._hasFloorSnap && this._liveSensors.size === 1) {
      const only = this._liveSorted[0];
      this._rebuildLiveSensorRig(only);
      this._rebuildLiveSensorFrustum(only);
    }
    this._rebuildLiveCables();
    this._syncGravityVectors();

    if (this.state.source === 'live') {
      if (this._liveSensors.size === 0 && this._subjectParticles) {
        this._subjectParticles.clear();
        this._subjectParticlesNeedSeed = true;
        this._subjectParticlesDirty = false;
      } else {
        this._subjectParticlesDirty = true;
      }
      this._emitSensorsChange();
      this._emitStats(nowMs(), true);
    }
  }

  clearLive() {
    if (this._disposed) return;
    this._destroyLiveGpu();
    this._liveSensors.clear();
    this._liveSorted = [];
    this._liveRigPoses.clear();
    this._liveRigRef = null;
    this._liveManualRotations.clear();
    if (this._liveLayer) this._liveLayer.clear();
    if (this._liveVolume) this._liveVolume.clear();
    this.clearLiveSkeletons();
    if (this._overlays) {
      this._overlays.setCalibBalls(null);
      this._overlays.setAvatarGuide(null);
      this._overlays.setGravityVectors([]);
    }
    if (this.state.source === 'live') {
      if (this._subjectParticles) this._subjectParticles.clear();
      this._subjectParticlesNeedSeed = true;
      this._subjectParticlesDirty = false;
      this._clearLabelsOnce();
      this._emitSensorsChange();
      this._emitStats(nowMs(), true);
    }
  }

  clearLiveTextures() {
    if (this._liveLayer) this._liveLayer.clearTextures();
  }

  getLatestFrame(sensorId) {
    const sid = Number(sensorId);
    if (!Number.isFinite(sid)) return null;
    const layer = this._getActiveLayer();
    return layer ? layer.getLatestFrame(sid) : null;
  }

  getLiveSensorCalib(sensorId) {
    const sid = Number(sensorId);
    const rec = this._liveSensors.get(sid);
    return rec ? rec.calib : null;
  }

  getLiveSensorDisplayRig(sensorId) {
    const sid = Number(sensorId);
    if (!Number.isFinite(sid)) return null;
    const rec = this._liveSensors.get(sid);
    if (rec) return rec.displayRig ? cloneRigidPose(rec.displayRig) : null;
    const pose = this._liveRigPoses.get(sid);
    if (pose) return cloneRigidPose(pose);
    const manual = this._liveManualRotations.get(sid);
    return manual !== undefined ? rollPoseForRotation(manual) : null;
  }

  getLiveRigPoses() {
    const out = new Map();
    for (const [sid, v] of this._liveRigPoses) {
      out.set(sid, {
        R: v.R.slice(),
        t: v.t.slice(),
        rms: v.rms,
        pairs: v.pairs,
      });
    }
    return out;
  }

  // -------------------------------------------------------------------------
  // Simultaneous CPR1 playback layer
  // -------------------------------------------------------------------------

  setPlaybackCalibs(calibMap) {
    if (this._disposed) return;
    this._playbackCalibs.clear();
    if (!calibMap || typeof calibMap !== 'object') return;
    const entries = calibMap instanceof Map ? calibMap.entries() : Object.entries(calibMap);
    for (const [k, raw] of entries) {
      const sid = Number(k);
      if (!Number.isFinite(sid) || !raw) continue;
      const prepared = this._prepareCalib(sid, raw, null);
      if (!prepared) continue;
      this._playbackCalibs.set(sid, prepared);
      if (this._playbackLayer) {
        this._playbackLayer.setSensorStyle(sid, getSensorStyle(sid));
        this._playbackLayer.setSensorCalib(sid, prepared);
      }
    }
  }

  pushPlaybackFrame(sensorId, normalizedFrame, calib = null) {
    if (this._disposed) return;
    const sid = Number(sensorId);
    if (!Number.isFinite(sid)) return;

    if (calib) {
      const prepared = this._prepareCalib(sid, calib, this._playbackCalibs.get(sid) || null);
      if (prepared) {
        this._playbackCalibs.set(sid, prepared);
        if (this._playbackLayer) {
          this._playbackLayer.setSensorStyle(sid, getSensorStyle(sid));
          this._playbackLayer.setSensorCalib(sid, prepared);
        }
      }
    }

    if (this._playbackLayer) {
      this._playbackLayer.setFrame(sid, normalizedFrame, null);
    }
    if (normalizedFrame) {
      this._playbackHasFrames = true;
    } else if (this._playbackLayer) {
      this._playbackHasFrames = this._playbackLayer.getSensorIds().some(
        (id) => Boolean(this._playbackLayer.getLatestFrame(id)),
      );
    }
    this._playbackParticlesDirty = true;
  }

  setPlaybackOffset(tx = 0, ty = 0, tz = 0) {
    if (this._disposed) return;
    const x = Number.isFinite(tx) ? tx : 0;
    const y = Number.isFinite(ty) ? ty : 0;
    const z = Number.isFinite(tz) ? tz : 0;
    const m = this._playbackOffsetMat;
    if (m[12] === x && m[13] === y && m[14] === z) return;
    this._playbackOffsetMat = new Float32Array([
      1, 0, 0, 0,
      0, 1, 0, 0,
      0, 0, 1, 0,
      x, y, z, 1,
    ]);
    this._playbackParticlesNeedSeed = true;
  }

  setPlaybackSkeleton(joints, timestampMs = nowMs()) {
    if (this._disposed) return;
    if (!joints || typeof joints !== 'object') {
      this._playbackSkel = null;
      return;
    }
    const t = Number.isFinite(timestampMs) ? timestampMs : nowMs();
    this._playbackSkel = { joints, t };
  }

  resetPlaybackVolumeMemory() {
    if (this._disposed) return;
    if (this._playbackVolume && typeof this._playbackVolume.resetMemory === 'function') {
      this._playbackVolume.resetMemory();
    }
  }

  clearPlayback() {
    if (this._disposed) return;
    if (this._playbackLayer) this._playbackLayer.clear();
    if (this._playbackVolume) this._playbackVolume.clear();
    this._playbackCalibs.clear();
    this._playbackHasFrames = false;
    this._playbackOffsetMat = m4Identity();
    this._playbackSkel = null;
    if (this._playbackParticles) this._playbackParticles.clear();
    this._playbackParticlesDirty = false;
    this._playbackParticlesNeedSeed = true;
    this._emitStats(nowMs(), true);
  }

  setPlaybackVisible(visible) {
    if (this._disposed) return;
    const next = Boolean(visible);
    if (next === this._playbackVisible) return;
    this._playbackVisible = next;
    this._emitStats(nowMs(), true);
  }

  // -------------------------------------------------------------------------
  // Environment plate (frozen room)
  // -------------------------------------------------------------------------

  setEnvironmentSnapshots(entries) {
    if (this._disposed || !this._envLayer) return;
    const resolved = Array.isArray(entries)
      ? entries.map((e, i) => {
          if (!e || e.rigAtCapture !== undefined) return e;
          const sid = e.sensorId ?? (e.frame ? e.frame.sensorId : i);
          return { ...e, rigAtCapture: this.getLiveSensorDisplayRig(sid) };
        })
      : entries;
    this._envLayer.setSnapshots(resolved, {
      meshMaxEdge: this.state.meshMaxEdge,
      meshSmoothing: this.state.meshSmoothing,
    });
    if (this._envLayer.hasContent()) {
      if (this._envParticles && this._envParticles.getOptions().enabled && this._envParticles.isSupported()) {
        const pts = this._envLayer.getPoints();
        this._envParticles.seedFrom(pts.positions, pts.rgb, pts.count);
        this._envParticlesNeedSeed = false;
      } else {
        this._envParticlesNeedSeed = true;
      }
    } else {
      if (this._envParticles) this._envParticles.clear();
      this._envParticlesNeedSeed = false;
    }
    this._emitStats(nowMs(), true);
  }

  clearEnvironment() {
    if (this._disposed) return;
    if (this._envLayer) this._envLayer.clear();
    if (this._envParticles) this._envParticles.clear();
    this._envParticlesNeedSeed = false;
    this._emitStats(nowMs(), true);
  }

  getEnvironmentInfo() {
    if (!this._envLayer) {
      return { hasContent: false, hasMesh: false, pointCount: 0 };
    }
    return {
      hasContent: this._envLayer.hasContent(),
      hasMesh: this._envLayer.hasMesh(),
      pointCount: this._envLayer.getPointCount(),
    };
  }

  // -------------------------------------------------------------------------
  // Overlays
  // -------------------------------------------------------------------------

  updateLiveSkeleton(sensorOrFused, joints, timestampMs = nowMs()) {
    if (this._disposed) return;
    const t = Number.isFinite(timestampMs) ? timestampMs : nowMs();
    if (sensorOrFused === 'fused') {
      this._liveFusedSkel = { joints: joints || {}, t };
    } else {
      const sid = Number(sensorOrFused);
      if (!Number.isFinite(sid)) return;
      this._liveRawSkels.set(sid, { joints: joints || {}, t });
    }
    if (this._overlays && this.state.source === 'live') {
      this._overlays.updateLiveSkeleton(sensorOrFused, joints, t);
    }
  }

  resetLiveVolumeMemory() {
    if (this._disposed) return;
    if (this._liveVolume && typeof this._liveVolume.resetMemory === 'function') {
      this._liveVolume.resetMemory();
    }
    if (this._playbackVolume && typeof this._playbackVolume.resetMemory === 'function') {
      this._playbackVolume.resetMemory();
    }
  }

  _resolveFreshLiveSkeletonJoints(tMs) {
    if (this._liveFusedSkel && this._liveFusedSkel.joints &&
        Math.abs(tMs - this._liveFusedSkel.t) < SKELETON_STALE_MS) {
      return this._liveFusedSkel.joints;
    }
    if (this._liveRawSkels.size > 0) {
      for (const entry of this._liveRawSkels.values()) {
        if (entry && entry.joints && Math.abs(tMs - entry.t) < SKELETON_STALE_MS) {
          return entry.joints;
        }
      }
    }
    return null;
  }

  clearLiveSkeletons() {
    this._liveFusedSkel = null;
    this._liveRawSkels.clear();
    if (this.state.source === 'live') {
      this._avatarPose = null;
      this._avatarPoseDirty = true;
    }
    if (this._overlays) {
      this._overlays.clearSkeletons();
      if (this.state.source === 'demo') {
        this._syncDemoSkeleton();
      }
    }
  }

  _replayFreshLiveSkeletons(tMs) {
    if (!this._overlays) return;
    if (this._liveFusedSkel && tMs - this._liveFusedSkel.t < SKELETON_STALE_MS) {
      this._overlays.updateLiveSkeleton('fused', this._liveFusedSkel.joints, this._liveFusedSkel.t);
    }
    for (const [sid, entry] of this._liveRawSkels) {
      if (tMs - entry.t < SKELETON_STALE_MS) {
        this._overlays.updateLiveSkeleton(sid, entry.joints, entry.t);
      }
    }
  }

  setCalibBalls(ballsBySensor, radiusM = 0.10, timestampMs = nowMs()) {
    if (this._disposed || !this._overlays) return;
    this._overlays.setCalibBalls(ballsBySensor, radiusM, timestampMs);
  }

  setAvatarGuide(guide) {
    if (this._disposed || !this._overlays) return;
    this._overlays.setAvatarGuide(guide);
  }

  updateRemoteXrPose(sid, msg, timestampMs = nowMs()) {
    if (this._disposed || sid === undefined || sid === null) return;
    const t = Number.isFinite(timestampMs) ? timestampMs : nowMs();
    if (!msg || typeof msg !== 'object') {
      this._remoteXrTimes.delete(sid);
    } else {
      this._remoteXrTimes.set(sid, t);
    }
    if (this._overlays) {
      this._overlays.updateRemoteXrPose(sid, msg, t);
    }
  }

  _hasFreshRemoteXr(tMs) {
    if (this._remoteXrTimes.size === 0) return false;
    let any = false;
    for (const [sid, t] of this._remoteXrTimes) {
      if (tMs - t >= REMOTE_XR_TIMEOUT_MS) {
        this._remoteXrTimes.delete(sid);
      } else {
        any = true;
      }
    }
    return any;
  }

  // -------------------------------------------------------------------------
  // Floor detection & capture transform
  // -------------------------------------------------------------------------

  _sampleFloorWorldPoints(cap, { preferLive = false } = {}) {
    const sampleEnv = () => {
      if (!this._envLayer || !this._envLayer.hasContent()) return null;
      const env = this._envLayer.getPoints();
      const srcN = env ? env.count : 0;
      if (!(srcN > 0) || !env.positions) return null;
      const take = Math.min(srcN, FLOOR_SAMPLE_MAX);
      const takeAll = take === srcN;
      const positions = new Float32Array(take * 3);
      const sp = env.positions;
      const m0 = cap[0], m1 = cap[1], m2 = cap[2];
      const m4 = cap[4], m5 = cap[5], m6 = cap[6];
      const m8 = cap[8], m9 = cap[9], m10 = cap[10];
      const m12 = cap[12], m13 = cap[13], m14 = cap[14];
      for (let i = 0; i < take; i++) {
        const si = (takeAll ? i : Math.min(srcN - 1, Math.floor(((i + 0.5) * srcN) / take))) * 3;
        const x = sp[si], y = sp[si + 1], z = sp[si + 2];
        const di = i * 3;
        positions[di] = m0 * x + m4 * y + m8 * z + m12;
        positions[di + 1] = m1 * x + m5 * y + m9 * z + m13;
        positions[di + 2] = m2 * x + m6 * y + m10 * z + m14;
      }
      return { positions, count: take };
    };
    const sampleLive = () => {
      if (!this._liveLayer) return null;
      const sampled = this._liveLayer.sampleWorldPoints(FLOOR_SAMPLE_MAX, cap);
      return sampled && sampled.positions ? sampled : null;
    };

    if (preferLive) {
      const live = sampleLive();
      if (live && live.count >= 50) return live;
      return sampleEnv() || live || { positions: null, count: 0 };
    }
    return sampleEnv() || sampleLive() || { positions: null, count: 0 };
  }

  _computeFloorUpHint(cap) {
    let ux = 0, uy = 0, uz = 0;
    for (let i = 0; i < this._liveSorted.length; i++) {
      const gCap = this._effectiveGravityCap(this._liveSorted[i]);
      if (!gCap || !v3IsFinite(gCap)) continue;
      const gWorld = m4TransformDir(cap, gCap);
      const len = v3Len(gWorld);
      if (len < 1e-6) continue;
      ux -= gWorld[0] / len;
      uy -= gWorld[1] / len;
      uz -= gWorld[2] / len;
    }
    return Math.hypot(ux, uy, uz) > 1e-4 ? v3Norm([ux, uy, uz], WORLD_UP) : [0, 1, 0];
  }

  _applyFloorSnapPlane(plane, cap) {
    const tiltDeg = Math.acos(clamp(plane.normal[1], -1, 1)) * RAD2DEG;
    const shiftY = -plane.point[1];
    this._liveCaptureMat = computeFloorSnapTransform(plane, cap, 0);
    this._hasFloorSnap = true;
    this._rebuildAllLiveRigs();
    this._syncGravityVectors();

    if (this.state.source === 'live') {
      this._emitSensorsChange();
      this._emitStats(nowMs(), true);
    }

    const sign = shiftY >= 0 ? '+' : '';
    return {
      ok: true,
      message: `Floor snapped (tilt ${tiltDeg.toFixed(1)} deg, shift ${sign}${shiftY.toFixed(2)} m, ${plane.inliers} inliers).`,
      plane,
      tiltDeg,
      shiftY,
    };
  }

  detectAndSnapFloor() {
    if (this._disposed) return { ok: false, message: 'Engine is disposed.' };
    const cap = this._liveCaptureMat;
    const { positions, count } = this._sampleFloorWorldPoints(cap, { preferLive: false });

    if (!positions || count < 50) {
      return { ok: false, message: 'Not enough live or environment points to detect a floor plane.' };
    }

    const upHint = this._computeFloorUpHint(cap);
    const plane = detectFloorPlane(positions, count, upHint);
    if (!plane) {
      return { ok: false, message: 'No flat floor plane detected. Keep the floor visible and try again.' };
    }

    return this._applyFloorSnapPlane(plane, cap);
  }

  snapFloorAtSeed(sensorId, seedRawView) {
    if (this._disposed) return { ok: false, message: 'Engine is disposed.' };
    if (!v3IsFinite(seedRawView)) {
      return { ok: false, message: 'Invalid floor point.' };
    }
    const cap = this._liveCaptureMat;
    const { positions, count } = this._sampleFloorWorldPoints(cap, { preferLive: true });
    if (!positions || count < 50) {
      return { ok: false, message: 'Not enough live points to fit a floor plane.' };
    }

    const dispRig = this.getLiveSensorDisplayRig(sensorId);
    const mRig = dispRig ? m4FromRtRowMajor(dispRig.R, dispRig.t) : m4Identity();
    const v2w = m4Mul(cap, mRig);
    const seedWorld = m4TransformPoint(v2w, seedRawView);
    const cameraOrigin = m4TransformPoint(v2w, [0, 0, 0]);
    const upHint = this._computeFloorUpHint(cap);

    const plane = detectFloorPlaneAtSeed(positions, count, seedWorld, {
      cameraOrigin,
      upHint,
    });
    if (!plane) {
      return { ok: false, message: 'No flat floor plane found at that spot. Click a clear patch of floor.' };
    }

    return this._applyFloorSnapPlane(plane, cap);
  }

  resetFloorSnap() {
    if (this._disposed) return;
    this._liveCaptureMat = m4Identity();
    this._hasFloorSnap = false;
    this._rebuildAllLiveRigs();
    this._syncGravityVectors();
    if (this.state.source === 'live') {
      this._emitSensorsChange();
      this._emitStats(nowMs(), true);
    }
  }

  getCaptureMat() {
    return m4Clone(this._getActiveCaptureMat());
  }

  // -------------------------------------------------------------------------
  // GPU Particle fields
  // -------------------------------------------------------------------------

  setSubjectParticleOptions(partial) {
    if (!this._subjectParticles || !partial || typeof partial !== 'object') return;
    const wasEnabled = this._subjectParticles.getOptions().enabled;
    this._subjectParticles.setOptions(partial);
    if (this._playbackParticles) {
      this._playbackParticles.syncSettingsFrom(this._subjectParticles);
    }
    const nowEnabled = this._subjectParticles.getOptions().enabled;
    if (nowEnabled && (!wasEnabled || !this._subjectParticles.isSeeded())) {
      this._subjectParticlesNeedSeed = true;
      this._subjectParticlesDirty = true;
    } else if (nowEnabled && partial.density !== undefined) {
      this._subjectParticlesDirty = true;
    }
    if (this.state.playbackParticlesEnabled && partial.density !== undefined) {
      this._playbackParticlesDirty = true;
    }
    if (wasEnabled !== nowEnabled) {
      this._emitStats(nowMs(), true);
    }
  }

  getSubjectParticleOptions() {
    return this._subjectParticles
      ? this._subjectParticles.getOptions()
      : { ...SUBJECT_PARTICLE_DEFAULTS, tint: [...SUBJECT_PARTICLE_DEFAULTS.tint] };
  }

  setEnvParticleOptions(partial) {
    if (!this._envParticles || !partial || typeof partial !== 'object') return;
    const wasEnabled = this._envParticles.getOptions().enabled;
    this._envParticles.setOptions(partial);
    const nowEnabled = this._envParticles.getOptions().enabled;
    if (nowEnabled && this._envLayer && this._envLayer.hasContent() && this._envParticles.isSupported()) {
      if (!wasEnabled || !this._envParticles.isSeeded() || this._envParticlesNeedSeed) {
        const pts = this._envLayer.getPoints();
        this._envParticles.seedFrom(pts.positions, pts.rgb, pts.count);
        this._envParticlesNeedSeed = false;
      } else if (partial.density !== undefined) {
        const pts = this._envLayer.getPoints();
        this._envParticles.setHome(pts.positions, pts.rgb, pts.count);
      }
    }
    if (wasEnabled !== nowEnabled) {
      this._emitStats(nowMs(), true);
    }
  }

  getEnvParticleOptions() {
    return this._envParticles
      ? this._envParticles.getOptions()
      : { ...ENV_PARTICLE_DEFAULTS, tint: [...ENV_PARTICLE_DEFAULTS.tint] };
  }

  hitParticles(strength = 1.6, radius = 1.6) {
    if (this._disposed) return;
    const origin = this._computeLayerCentroid(this._getActiveLayer(), IDENTITY_M4, CENTROID_SAMPLE_MAX)
      || [0, 0.9, 0];
    if (this._subjectParticles && this._subjectParticles.getOptions().enabled) {
      this._subjectParticles.hit(origin, strength, radius);
    }
    if (this._envParticles && this._envParticles.getOptions().enabled && this.state.source === 'live') {
      this._envParticles.hit(origin, strength, radius);
    }
    if (this._playbackParticles && this._playbackParticles.getOptions().enabled && this._playbackVisible) {
      this._playbackParticles.hit(origin, strength, radius);
    }
  }

  // -------------------------------------------------------------------------
  // WebXR & flashlight
  // -------------------------------------------------------------------------

  async enterXr() {
    if (!this._xr || !this._isGlReady()) {
      throw new Error('WebGL2 context is not ready for WebXR.');
    }
    return this._xr.enter((time, xrFrame, views, baseLayer) => {
      this._onXrRenderFrame(time, xrFrame, views, baseLayer);
    });
  }

  async exitXr() {
    if (!this._xr) return;
    await this._xr.exit();
  }

  isXrPresenting() {
    return Boolean(this._xr && this._xr.isPresenting());
  }

  setXrHostKey(key) {
    return this._xr ? this._xr.setHostKey(key) : { x: 0, y: 0, z: 0, yaw: 0 };
  }

  setXrOffset(offset, persist = true) {
    return this._xr ? this._xr.setOffset(offset, persist) : false;
  }

  getXrOffset() {
    return this._xr ? this._xr.getOffset() : { x: 0, y: 0, z: 0, yaw: 0 };
  }

  resetXrOffset() {
    return this._xr ? this._xr.resetOffset() : { x: 0, y: 0, z: 0, yaw: 0 };
  }

  startOrFinishXrAlign() {
    return this._xr ? this._xr.startOrFinishAlign() : { ok: false, reason: 'unavailable' };
  }

  cancelXrAlign(reason = '') {
    return this._xr ? this._xr.cancelAlign(reason) : null;
  }

  getXrAlignState() {
    return this._xr ? this._xr.getAlignState() : { active: false, status: '', highlight: 'idle', breadcrumbs: [] };
  }

  setFlashlightOn(enabled) {
    const next = Boolean(enabled);
    this._desktopFlashOn = next;
    if (this._xr) {
      this._xr.setFlashlightOn(next);
    }
    this._emitXrFlashlight(next);
  }

  setFlashlightOptions(partial) {
    if (!partial || typeof partial !== 'object') return;
    const o = this._flashOpts;
    if (typeof partial.intensity === 'number' && Number.isFinite(partial.intensity)) {
      o.intensity = clamp(partial.intensity, 0, 20);
    }
    if (typeof partial.range === 'number' && Number.isFinite(partial.range)) {
      o.range = clamp(partial.range, 0, 50);
    }
    const hasInner = typeof partial.innerDeg === 'number' && Number.isFinite(partial.innerDeg);
    const hasOuter = typeof partial.outerDeg === 'number' && Number.isFinite(partial.outerDeg);
    if (hasInner) o.innerDeg = clamp(partial.innerDeg, 0.5, 85);
    if (hasOuter) o.outerDeg = clamp(partial.outerDeg, 1.0, 89);
    if (o.outerDeg < o.innerDeg + 0.5) {
      if (hasOuter && !hasInner) o.innerDeg = Math.max(0.5, o.outerDeg - 0.5);
      else o.outerDeg = Math.min(89, o.innerDeg + 0.5);
    }
    if (typeof partial.room === 'number' && Number.isFinite(partial.room)) {
      o.room = clamp(partial.room, 0, 1);
    }
  }

  // -------------------------------------------------------------------------
  // State, source, sensors, and playback controls
  // -------------------------------------------------------------------------

  setSource(source) {
    if (this._disposed) return;
    if (source !== 'demo' && source !== 'live') return;
    if (this.state.source === source) return;

    this.state.source = source;
    const t = nowMs();

    if (this._overlays) {
      this._overlays.clearSkeletons();
      if (source === 'demo') {
        this._syncDemoSkeleton();
      } else {
        this._replayFreshLiveSkeletons(t);
        this._syncGravityVectors();
      }
    }

    if (source === 'demo') {
      this._syncAvatarPoseForSource({ force: false });
    } else {
      this._avatarPose = (this._liveFusedSkel && this._liveFusedSkel.joints) ? this._liveFusedSkel.joints : null;
      this._avatarPoseDirty = true;
    }

    if (source === 'demo' && this._dataset) {
      this._syncDemoFrame(false);
    }

    if (this._subjectParticles) {
      this._subjectParticles.clear();
    }
    this._subjectParticlesNeedSeed = true;
    this._subjectParticlesDirty = true;

    // Clear stale sensor-specific preset if the target sensor does not exist in the new source.
    if (this._activePreset && /^k\d+_(hw|pov)$/.test(this._activePreset)) {
      const m = /^k(\d+)_(hw|pov)$/.exec(this._activePreset);
      if (m && !this._getActiveCamById(Number(m[1]))) {
        this._setActivePreset(null);
      }
    }

    this._lastRenderedMode = '';
    this._lastFallbackReason = null;
    if (this._getActiveCams().length === 0) {
      this._clearLabelsOnce();
    }
    this._emitSensorsChange();
    this._emitStats(t, true);
  }

  setState(partial) {
    if (this._disposed || !partial || typeof partial !== 'object') return;

    const requestedSource = (partial.source === 'demo' || partial.source === 'live')
      ? partial.source
      : null;

    const prev = this.state;
    const next = { ...prev };
    let frameChanged = false;
    let demoSyncDirty = false;
    let sensorsDirty = false;
    let statsDirty = false;

    const setBool = (k, markStats = false) => {
      if (typeof partial[k] === 'boolean' && partial[k] !== prev[k]) {
        next[k] = partial[k];
        if (markStats) statsDirty = true;
        return true;
      }
      return false;
    };
    const setNum = (k, lo, hi, { round = false, markStats = false } = {}) => {
      const raw = partial[k];
      if (typeof raw === 'number' && Number.isFinite(raw)) {
        const v = clamp(round ? Math.round(raw) : raw, lo, hi);
        if (v !== prev[k]) {
          next[k] = v;
          if (markStats) statsDirty = true;
          return true;
        }
      }
      return false;
    };

    if (typeof partial.renderMode === 'string' && VALID_RENDER_MODES.has(partial.renderMode)) {
      if (partial.renderMode !== prev.renderMode) {
        next.renderMode = partial.renderMode;
        statsDirty = true;
      }
    }
    if (typeof partial.colorMode === 'string' && Object.prototype.hasOwnProperty.call(COLOR_MODE_MAP, partial.colorMode)) {
      next.colorMode = partial.colorMode;
    }
    setNum('pointSize', 0.25, 3.0);
    setBool('cloudAsParticles');
    setNum('shellSeparation', 0.0, 1.2);

    if (typeof partial.beamStyle === 'string' && VALID_BEAM_STYLES.has(partial.beamStyle)) {
      next.beamStyle = partial.beamStyle;
    }
    setNum('beamIntensity', 0.0, 2.5);

    setBool('showSubject', true);
    setBool('showEnvironment', true);
    if (typeof partial.envRenderMode === 'string' && VALID_ENV_MODES.has(partial.envRenderMode)) {
      next.envRenderMode = partial.envRenderMode;
    }
    setBool('showFloor');
    setBool('showGrid');
    setBool('showFrustums');
    setBool('showFloorCloud');
    setBool('showSkeleton');
    setBool('perCameraSkeletons');
    const labelsChanged = setBool('showLabels');
    setBool('showGravity');
    setBool('showXrGizmo');
    setBool('autoOrbit');

    if (partial.depthMode === MODE_UNBINNED || partial.depthMode === MODE_BINNED) {
      if (partial.depthMode !== prev.depthMode) {
        next.depthMode = partial.depthMode;
        demoSyncDirty = true;
        statsDirty = true;
        if (prev.source === 'demo') sensorsDirty = true;
      }
    }
    if (partial.unprojection === 'brown-conrady' || partial.unprojection === 'pinhole') {
      if (partial.unprojection !== prev.unprojection) {
        next.unprojection = partial.unprojection;
        statsDirty = true;
      }
    }
    setNum('noiseScale', 0.0, 4.0, { markStats: true });
    setBool('flyingPixels', true);

    if (typeof partial.playing === 'boolean') {
      next.playing = partial.playing;
      if (!next.playing) this._frameAccum = 0;
    }
    setNum('speed', 0.05, 4.0);
    if (typeof partial.frameIndex === 'number' && Number.isFinite(partial.frameIndex)) {
      const n = this._dataset ? Math.max(1, this._dataset.nFrames || 1) : 32;
      const fi = ((Math.round(partial.frameIndex) % n) + n) % n;
      if (fi !== prev.frameIndex) {
        next.frameIndex = fi;
        frameChanged = true;
        demoSyncDirty = true;
        statsDirty = true;
      }
      this._frameAccum = 0;
    }

    const irChanged = setBool('irMode', true);
    const texChanged = setBool('meshTextureEnabled', true);

    setNum('meshMaxEdge', 0.005, 1.0);
    setNum('meshSmoothing', 0, 4, { round: true });
    setBool('fusionEnabled');
    setNum('fusionEps', 0.001, 0.2);
    setNum('fusionFeather', 1, 16, { round: true });
    setNum('fusionAnglePow', 0.1, 10.0);
    setBool('fusionDebug');
    setBool('liveGapFill');
    setNum('liveGapRadiusPx', 0, 32, { round: true });
    setNum('liveHoleFillRadius', 0, 6, { round: true });
    setBool('liveExposureMatch');
    setBool('liveTemporalMemory');

    setNum('splatScale', 0.2, 6.0);
    setNum('splatEps', 0.001, 0.2);
    setNum('splatSharp', 0.2, 16.0);
    setNum('splatCore', 0.0, 1.0);
    setNum('splatMaxEdge', 0.005, 1.0);
    setBool('splatBlend');

    setNum('voxelSize', 0.002, 0.2);
    setNum('voxelFill', 0.2, 4.0);
    setNum('voxelFaceShade', 0.0, 1.0);

    setNum('persistPosEase', 0.1, 60.0);
    setNum('persistColorEase', 0.1, 60.0);
    setNum('persistSnap', 0.005, 2.0);
    setNum('persistAcquire', 0.1, 60.0);
    setNum('persistFade', 0.05, 30.0);
    setNum('persistMinConf', 0.0, 1.0);
    if (typeof partial.persistBlend === 'string' && VALID_PERSIST_BLENDS.has(partial.persistBlend)) {
      next.persistBlend = partial.persistBlend;
    }

    setNum('exposure', 0.1, 4.0);
    setNum('bloomStrength', 0.0, 3.0);
    setNum('vignette', 0.0, 2.0);
    setBool('shaded');
    setNum('ambient', 0.0, 2.0);
    setNum('baseLight', 0.0, 2.0);
    setNum('roomBrightness', 0.0, 4.0);
    setBool('spotlight');
    setNum('spotIntensity', 0.0, 10.0);
    setNum('spotRoom', 0.0, 1.0);

    const hasDMin = setNum('depthMinM', 0.0, 20.0);
    const hasDMax = setNum('depthMaxM', 0.05, 30.0);
    if ((hasDMin || hasDMax) && next.depthMaxM < next.depthMinM + 0.01) {
      if (hasDMax && !hasDMin) next.depthMinM = Math.max(0.0, next.depthMaxM - 0.05);
      else next.depthMaxM = Math.min(30.0, next.depthMinM + 0.05);
    }

    const pbPartChanged = setBool('playbackParticlesEnabled', true);
    const xrSkelChanged = setBool('xrUseSkeleton');
    const xrMirrorChanged = setBool('xrDesktopMirror');

    if (typeof partial.avatarMode === 'string' && VALID_AVATAR_MODES.has(partial.avatarMode)) {
      next.avatarMode = partial.avatarMode;
    }
    if (typeof partial.avatarTier === 'string' && VALID_AVATAR_TIERS.has(partial.avatarTier)) {
      next.avatarTier = partial.avatarTier;
    }
    setNum('avatarOpacity', 0.0, 1.0);
    setNum('avatarDepthBiasM', 0.0, 0.10);
    if (typeof partial.avatarId === 'string') {
      next.avatarId = partial.avatarId;
    }
    let worldMorphChanged = false;
    if (typeof partial.worldMorph === 'string' && VALID_WORLD_MORPH.has(partial.worldMorph)) {
      if (partial.worldMorph !== prev.worldMorph) {
        next.worldMorph = partial.worldMorph;
        worldMorphChanged = true;
      }
    }
    const morphAmtChanged = setNum('worldMorphAmount', 0.0, 1.0);

    const trailEnChanged = setBool('timeTrailEnabled');
    if (typeof partial.timeTrailStyle === 'string' && VALID_TRAIL_STYLES.has(partial.timeTrailStyle)) {
      next.timeTrailStyle = partial.timeTrailStyle;
    }
    setNum('timeTrailGhosts', 2, 12, { round: true });
    setNum('timeTrailInterval', 0.1, 1.5);
    setBool('timeFreeze');
    const echoSpeedChanged = setNum('echoSpeed', 0.25, 2.0);
    const echoOpacityChanged = setNum('echoOpacity', 0.1, 1.0);

    setNum('parallelCloneCount', 1, 3, { round: true });
    let cloneStyleChanged = false;
    if (typeof partial.parallelCloneStyle === 'string' && VALID_CLONE_STYLES.has(partial.parallelCloneStyle)) {
      if (partial.parallelCloneStyle !== prev.parallelCloneStyle) {
        next.parallelCloneStyle = partial.parallelCloneStyle;
        cloneStyleChanged = true;
      }
    }

    let perspChanged = false;
    if (typeof partial.perspectiveMode === 'string' && VALID_PERSPECTIVES.has(partial.perspectiveMode)) {
      if (partial.perspectiveMode !== prev.perspectiveMode) {
        next.perspectiveMode = partial.perspectiveMode;
        perspChanged = true;
      }
    }
    const dhScaleChanged = setNum('dollhouseScale', 0.08, 0.6);

    this.state = next;

    if (this._worldMorph) {
      if (worldMorphChanged) {
        const originXZ = [this._lastSubjectCentroid[0], this._lastSubjectCentroid[2]];
        this._worldMorph.setPreset(next.worldMorph, originXZ);
      }
      if (morphAmtChanged) {
        this._worldMorph.setMorphAmount(next.worldMorphAmount);
      }
    }
    if (this._timeTrails) {
      this._timeTrails.enabled = Boolean(next.timeTrailEnabled);
      this._timeTrails.style = next.timeTrailStyle;
      this._timeTrails.maxGhosts = next.timeTrailGhosts;
      this._timeTrails.intervalSec = next.timeTrailInterval;
      this._timeTrails.timeFreeze = Boolean(next.timeFreeze);
      if (trailEnChanged && !next.timeTrailEnabled) {
        this._timeTrails.clear();
      }
    }
    if ((echoSpeedChanged || echoOpacityChanged) && this._echoManager) {
      const list = this._echoManager.getEchoes();
      for (let i = 0; i < list.length; i++) {
        this._echoManager.updateEcho(list[i].id, {
          speed: next.echoSpeed,
          opacity: next.echoOpacity,
        });
      }
    }
    if (cloneStyleChanged && this._parallelPaths) {
      this._parallelPaths.setBlendStyle(next.parallelCloneStyle);
    }
    if (this._perspective) {
      if (dhScaleChanged) this._perspective.setDollhouseScale(next.dollhouseScale);
      if (perspChanged) {
        this._perspective.setMode(next.perspectiveMode, {
          dollhouseScale: next.dollhouseScale,
        });
      }
    }

    if (irChanged && next.irMode) {
      this.clearLiveTextures();
    }
    if (texChanged && !next.meshTextureEnabled) {
      this.clearLiveTextures();
      if (this._playbackLayer) this._playbackLayer.clearTextures();
    }
    if (pbPartChanged && this._playbackParticles) {
      this._playbackParticles.setOptions({ enabled: next.playbackParticlesEnabled });
      if (next.playbackParticlesEnabled && !this._playbackParticles.isSeeded()) {
        this._playbackParticlesNeedSeed = true;
        this._playbackParticlesDirty = true;
      }
    }
    if (xrSkelChanged && this._xr) {
      this._xr.setUseSkeleton(next.xrUseSkeleton);
    }
    if (xrMirrorChanged && this._xr) {
      this._xr.setDesktopMirror(next.xrDesktopMirror);
    }
    if (labelsChanged && !next.showLabels) {
      this._clearLabelsOnce();
    }
    if (demoSyncDirty && this._dataset && next.source === 'demo') {
      this._syncDemoFrame(false);
    }
    if (frameChanged && this._onFrameChange) {
      this._onFrameChange(next.frameIndex);
    }

    if (requestedSource && requestedSource !== next.source) {
      this.setSource(requestedSource);
      return;
    }

    if (sensorsDirty) this._emitSensorsChange();
    if (statsDirty) this._emitStats(nowMs(), true);
  }

  getState() {
    return { ...this.state };
  }

  stepFrame(delta = 1) {
    if (this._disposed) return;
    const n = this._dataset ? Math.max(1, this._dataset.nFrames || 1) : 32;
    const d = Math.trunc(delta) || 0;
    this.state.playing = false;
    this._frameAccum = 0;
    const nextFi = (((this.state.frameIndex + d) % n) + n) % n;
    this.state.frameIndex = nextFi;
    if (this._dataset && this.state.source === 'demo') {
      this._syncDemoFrame(false);
    }
    if (this._onFrameChange) this._onFrameChange(nextFi);
    this._emitStats(nowMs(), true);
  }

  triggerRebeam() {
    this._rebeamStartMs = nowMs();
    this._assemble = 0.0;
  }

  setSensorVisible(sensorId, visible) {
    if (this._disposed) return;
    const sid = Number(sensorId);
    if (!Number.isFinite(sid)) return;
    const vis = Boolean(visible);

    if (this.state.source === 'live') {
      this._liveVis.set(sid, vis);
      const rec = this._liveSensors.get(sid);
      if (rec) {
        rec.visible = vis;
        if (this._liveLayer) this._liveLayer.setSensorVisible(sid, vis);
      }
    } else {
      this._demoVis.set(sid, vis);
      const rec = this._demoCamsById.get(sid);
      if (rec) {
        rec.visible = vis;
        if (this._demoLayer) this._demoLayer.setSensorVisible(sid, vis);
      }
    }
    this._subjectParticlesDirty = true;
    this._emitSensorsChange();
    this._emitStats(nowMs(), true);
  }

  getSensors() {
    const isLive = this.state.source === 'live';
    const cams = this._getActiveCams();
    const out = new Array(cams.length);
    for (let i = 0; i < cams.length; i++) {
      const c = cams[i];
      if (isLive) {
        const d = c.calib && c.calib.depth ? c.calib.depth : null;
        out[i] = {
          sensorId: c.sensorId,
          slotIndex: c.slotIndex,
          label: c.label,
          role: c.role,
          hex: c.colorHex,
          visible: Boolean(c.visible),
          calibrated: Boolean(c.calibrated),
          hasTripod: Boolean(c.hasTripod),
          syncDelayUsec: c.syncDelayUsec,
          hasCalib: Boolean(d && c.calib.xyTable),
          width: (d && d.w) || c.frameWidth || 0,
          height: (d && d.h) || c.frameHeight || 0,
          rms: c.rms ?? null,
          pairs: c.pairs ?? null,
          rotation: c.rotation || 0,
          rotationMode: c.rotationMode ?? 'auto',
        };
      } else {
        const mc = c.modes[this.state.depthMode] || c.modes[MODE_UNBINNED] || null;
        out[i] = {
          sensorId: c.sensorId,
          slotIndex: c.slotIndex,
          label: c.label,
          role: c.role,
          hex: c.colorHex,
          visible: Boolean(c.visible),
          calibrated: true,
          hasTripod: Boolean(c.hasTripod),
          syncDelayUsec: c.syncDelayUsec,
          hasCalib: true,
          width: mc ? mc.w : 0,
          height: mc ? mc.h : 0,
          rms: null,
          pairs: null,
          rotation: 0,
          rotationMode: 'auto',
        };
      }
    }
    return out;
  }

  _emitSensorsChange() {
    if (this._onSensorsChange) {
      this._onSensorsChange(this.getSensors());
    }
  }

  // -------------------------------------------------------------------------
  // Camera presets & controls
  // -------------------------------------------------------------------------

  _setActivePreset(id) {
    if (this._activePreset === id) return;
    this._activePreset = id;
    if (this._onPresetChange) this._onPresetChange(id);
  }

  getCameraPresets() {
    const presets = [
      { id: 'hero', label: 'Hero 3/4' },
      { id: 'closeup', label: 'Close-Up' },
      { id: 'top', label: 'Top-Down' },
      { id: 'low', label: 'Low Stage' },
    ];
    const cams = this._getActiveCams();
    if (cams.length >= 1) {
      const first = cams[0];
      presets.push({ id: `k${first.sensorId}_hw`, label: `${first.label} Hardware` });
      for (let i = 0; i < cams.length; i++) {
        const s = cams[i];
        presets.push({ id: `k${s.sensorId}_pov`, label: `${s.label} POV` });
      }
    }
    return presets;
  }

  _fitRigDistance(baseDist, az, el, target, aspect, padX, padY, includeFullFeet = true) {
    const fovY = computeFovYRad(aspect);
    const ty = Math.tan(fovY * 0.5);
    const tx = ty * Math.max(aspect, 0.25);
    const f = [-Math.cos(el) * Math.sin(az), -Math.sin(el), -Math.cos(el) * Math.cos(az)];
    const r = v3Norm(v3Cross(f, WORLD_UP), [1, 0, 0]);
    const u = v3Cross(r, f);

    const pts = [
      [0, 1.84, 0],
      [0, 0.0, 0],
    ];
    const footScale = includeFullFeet ? 1.0 : 0.45;
    const cams = this._getActiveCams();
    if (cams.length > 0) {
      for (const c of cams) {
        pts.push([c.tD2w[0], c.tD2w[1] + 0.22, c.tD2w[2]]);
        if (c.hasTripod && c.tripodFeet) {
          for (const ft of c.tripodFeet) {
            const fx = c.tripodCenter[0] + (ft[0] - c.tripodCenter[0]) * footScale;
            const fz = c.tripodCenter[1] + (ft[1] - c.tripodCenter[1]) * footScale;
            pts.push([fx, 0, fz]);
          }
        }
      }
    } else {
      for (const deg of [-35, 85, 205]) {
        const a = deg * DEG2RAD;
        const cx = 2.18 * Math.sin(a);
        const cz = 2.18 * Math.cos(a);
        pts.push([cx, 1.46, cz]);
        const fr = 0.36 * footScale;
        pts.push([cx + fr * Math.sin(a), 0, cz + fr * Math.cos(a)]);
      }
    }

    let dist = baseDist;
    for (const p of pts) {
      const rel = v3Sub(p, target);
      const pr = Math.abs(v3Dot(rel, r));
      const pu = Math.abs(v3Dot(rel, u));
      const pf = v3Dot(rel, f);
      const reqX = pr / Math.max(tx * padX, 1e-4) - pf;
      const reqY = pu / Math.max(ty * padY, 1e-4) - pf;
      if (reqX > dist) dist = reqX;
      if (reqY > dist) dist = reqY;
    }
    return clamp(dist, 0.2, 22.0);
  }

  _sphericalFromEyeTarget(eye, target) {
    const d = v3Sub(eye, target);
    const dist = Math.max(v3Len(d), 0.16);
    const el = Math.asin(clamp(d[1] / dist, -0.995, 0.995));
    const az = Math.atan2(d[0], d[2]);
    return { target: target.slice(0, 3), az, el, dist };
  }

  _eyeFromSpherical(s) {
    const ce = Math.cos(s.el);
    const eye = [
      s.target[0] + s.dist * ce * Math.sin(s.az),
      s.target[1] + s.dist * Math.sin(s.el),
      s.target[2] + s.dist * ce * Math.cos(s.az),
    ];
    const minY = this._isLiveUncalibrated() ? -3.0 : 0.04;
    if (eye[1] < minY) eye[1] = minY;
    return eye;
  }

  _computePreset(id) {
    if (typeof id !== 'string') return null;
    const aspect = Math.max(this._cssW / Math.max(this._cssH, 1), 0.25);
    const isPortrait = aspect < 0.85;
    const uncalLive = this._isLiveUncalibrated() && this._liveSorted.length > 0;

    if (id === 'hero') {
      if (uncalLive) {
        const cent = this._computeLayerCentroid(this._liveLayer, this._liveCaptureMat, 2000);
        if (cent && cent[2] < -0.2) {
          const dist = clamp(Math.max(3.2, Math.abs(cent[2]) * 1.35), 2.4, 9.0);
          return {
            target: [cent[0], cent[1], cent[2]],
            az: 24 * DEG2RAD,
            el: 12 * DEG2RAD,
            dist: isPortrait ? dist * 1.25 : dist,
          };
        }
        return {
          target: [0, 0.0, -2.0],
          az: 24 * DEG2RAD,
          el: 12 * DEG2RAD,
          dist: isPortrait ? 4.6 : 3.8,
        };
      }
      const az = 45 * DEG2RAD;
      const el = 20 * DEG2RAD;
      const shift = isPortrait ? -0.28 : 0.0;
      const target = isPortrait
        ? [Math.cos(az) * shift, 0.10, -Math.sin(az) * shift]
        : [0, 0.74, 0];
      const dist = this._fitRigDistance(
        5.35,
        az,
        el,
        target,
        aspect,
        isPortrait ? 0.84 : 0.86,
        0.81,
        true,
      );
      return { target, az, el, dist };
    }
    if (id === 'closeup') {
      if (uncalLive) {
        const cent = this._computeLayerCentroid(this._liveLayer, this._liveCaptureMat, 2000);
        if (cent) {
          return {
            target: [cent[0], cent[1], cent[2]],
            az: 20 * DEG2RAD,
            el: 6 * DEG2RAD,
            dist: isPortrait ? 3.2 : 2.2,
          };
        }
      }
      const target = [0, 0.85, 0];
      const az = 36 * DEG2RAD;
      const el = 8 * DEG2RAD;
      const dist = isPortrait ? clamp(2.86 / Math.max(aspect * 1.45, 0.65), 2.86, 4.1) : 2.86;
      return { target, az, el, dist };
    }
    if (id === 'top') {
      const target = uncalLive ? [0, 0.0, -1.8] : [0, 0.36, 0];
      const az = 25 * DEG2RAD;
      const el = 72 * DEG2RAD;
      const dist = uncalLive
        ? 5.6
        : this._fitRigDistance(
            6.4,
            az,
            el,
            target,
            aspect,
            isPortrait ? 0.90 : 0.85,
            0.78,
            true,
          );
      return { target, az, el, dist };
    }
    if (id === 'low') {
      const target = uncalLive ? [0, 0.0, -2.0] : [0, 0.90, 0];
      const az = 34 * DEG2RAD;
      const el = -2.5 * DEG2RAD;
      const dist = uncalLive
        ? 3.8
        : this._fitRigDistance(
            4.2,
            az,
            el,
            target,
            aspect,
            isPortrait ? 0.84 : 0.86,
            0.80,
            true,
          );
      return { target, az, el, dist };
    }

    const hwMatch = /^k(\d+)_hw$/.exec(id);
    if (hwMatch) {
      const sid = Number(hwMatch[1]);
      const c = this._getActiveCamById(sid);
      if (c) {
        const target = v3Add(
          c.lensOrigin,
          v3Add(v3Scale(c.hRight, 0.012), v3Add(v3Scale(c.hUp, -0.010), v3Scale(c.hBack, 0.026))),
        );
        const eye = v3Add(
          c.lensOrigin,
          v3Add(v3Scale(c.hRight, 0.215), v3Add(v3Scale(c.hUp, 0.125), v3Scale(c.hBack, -0.205))),
        );
        return this._sphericalFromEyeTarget(eye, target);
      }
      if (sid === 0 && this.state.source === 'demo') {
        return { target: [-1.25, 1.24, 1.79], az: 15 * DEG2RAD, el: 20 * DEG2RAD, dist: 0.34 };
      }
      return null;
    }

    const povMatch = /^k(\d+)_pov$/.exec(id);
    if (povMatch) {
      const sid = Number(povMatch[1]);
      const c = this._getActiveCamById(sid);
      const stageTarget = [0, 0.76, 0];
      if (c) {
        const horizR = Math.hypot(c.tD2w[0], c.tD2w[2]);
        const toStage = v3Norm(v3Sub(stageTarget, c.tD2w), c.dFwd);
        if (this.state.source === 'demo' || (c.calibrated && horizR > 0.25 && v3Dot(c.dFwd, toStage) > 0.2)) {
          const radial = v3Norm([c.tD2w[0], 0, c.tD2w[2]], [-c.dFwd[0], 0, -c.dFwd[2]]);
          const eye = [
            c.tD2w[0] + radial[0] * 0.76,
            c.tD2w[1] + 0.60,
            c.tD2w[2] + radial[2] * 0.76,
          ];
          return this._sphericalFromEyeTarget(eye, stageTarget);
        }
        const eye = v3Add(c.tD2w, v3Add(v3Scale(c.dFwd, -0.76), [0, 0.35, 0]));
        const target = v3Add(c.tD2w, v3Scale(c.dFwd, 2.0));
        return this._sphericalFromEyeTarget(eye, target);
      }
      if (this.state.source === 'demo' && sid < 3) {
        const deg = [-35, 85, 205][sid] * DEG2RAD;
        const eye = [2.94 * Math.sin(deg), 1.84, 2.94 * Math.cos(deg)];
        return this._sphericalFromEyeTarget(eye, stageTarget);
      }
      return null;
    }

    return null;
  }

  setCameraPreset(id, { instant = false } = {}) {
    const spec = this._computePreset(id);
    if (!spec) return false;
    this._setActivePreset(id);
    this._camGoal = {
      target: spec.target.slice(),
      az: spec.az,
      el: spec.el,
      dist: spec.dist,
    };
    if (instant) {
      this._camCur = {
        target: spec.target.slice(),
        az: spec.az,
        el: spec.el,
        dist: spec.dist,
      };
      this._camEye = this._eyeFromSpherical(this._camCur);
      this._camTransitioning = false;
    } else {
      this._camTransitioning = true;
    }
    return true;
  }

  resetCamera() {
    return this.setCameraPreset('hero', { instant: false });
  }

  // -------------------------------------------------------------------------
  // Lifecycle: resize, start, stop, dispose
  // -------------------------------------------------------------------------

  resize() {
    if (this._disposed) return;
    const rect = typeof this.canvas.getBoundingClientRect === 'function'
      ? this.canvas.getBoundingClientRect()
      : { width: 0, height: 0 };
    const cssW = Math.max(1, Math.round(rect.width || this.canvas.clientWidth || 1280));
    const cssH = Math.max(1, Math.round(rect.height || this.canvas.clientHeight || 800));
    const rawDpr = (typeof window !== 'undefined' && window.devicePixelRatio) || 1;
    this._isMobile = detectMobile();
    this._maxDpr = this._isMobile ? 1.25 : 1.5;
    const dpr = clamp(rawDpr, 1, this._maxDpr);
    const w = Math.max(1, Math.round(cssW * dpr));
    const h = Math.max(1, Math.round(cssH * dpr));

    const prevAspect = this._lastAspect;
    this._cssW = cssW;
    this._cssH = cssH;
    this._dpr = dpr;
    this._lastAspect = cssW / cssH;

    if (w !== this._width || h !== this._height || !this._fbo) {
      this._width = w;
      this._height = h;
      if (this.canvas.width !== w) this.canvas.width = w;
      if (this.canvas.height !== h) this.canvas.height = h;
      if (this._isGlReady()) {
        this._buildFbos(w, h);
      }
    }

    if (Math.abs(this._lastAspect - prevAspect) > 0.04 &&
        (this._activePreset === 'hero' || this._activePreset === 'top' || this._activePreset === 'low')) {
      this.setCameraPreset(this._activePreset, { instant: true });
    }
  }

  _scheduleDesktopRaf() {
    if (this._rafId || !this._running || this._disposed || this.isXrPresenting()) return;
    if (typeof requestAnimationFrame !== 'function') return;
    const tick = (tMs) => {
      this._rafId = 0;
      if (!this._running || this._disposed || this.isXrPresenting()) return;
      this._renderDesktopFrame(tMs, { invokeTick: true });
      if (this._running && !this._disposed && !this.isXrPresenting()) {
        this._rafId = requestAnimationFrame(tick);
      }
    };
    this._rafId = requestAnimationFrame(tick);
  }

  _cancelDesktopRaf() {
    if (this._rafId) {
      if (typeof cancelAnimationFrame === 'function') {
        cancelAnimationFrame(this._rafId);
      }
      this._rafId = 0;
    }
  }

  start() {
    if (this._running || this._disposed) return;
    this._running = true;
    this._lastNowMs = null;
    if (!this.isXrPresenting()) {
      this._scheduleDesktopRaf();
    }
  }

  stop() {
    this._running = false;
    this._cancelDesktopRaf();
    this._lastNowMs = null;
  }

  // -------------------------------------------------------------------------
  // Simulation step & frame rendering
  // -------------------------------------------------------------------------

  _advanceClock(tMs) {
    let rawDt = 0;
    if (this._lastNowMs !== null && tMs > this._lastNowMs) {
      rawDt = (tMs - this._lastNowMs) * 0.001;
      if (rawDt > 0.0005 && rawDt < 1.0) {
        const inst = 1.0 / rawDt;
        this._fpsSmooth = this._fpsSmooth * 0.9 + inst * 0.1;
      }
    }
    this._lastNowMs = tMs;
    const dt = clamp(rawDt, 0, 0.1);
    this._animTime += dt;
    return dt;
  }

  _updateCamera(dt) {
    const minTargetY = this._isLiveUncalibrated() ? -3.0 : 0.05;

    // Smooth WASD + Q/E movement.
    if (this._keys.size > 0) {
      let fwdIn = 0;
      let rightIn = 0;
      let upIn = 0;
      if (this._keys.has('KeyW')) fwdIn += 1;
      if (this._keys.has('KeyS')) fwdIn -= 1;
      if (this._keys.has('KeyD')) rightIn += 1;
      if (this._keys.has('KeyA')) rightIn -= 1;
      if (this._keys.has('KeyE')) upIn += 1;
      if (this._keys.has('KeyQ')) upIn -= 1;
      if (fwdIn !== 0 || rightIn !== 0 || upIn !== 0) {
        this._setActivePreset(null);
        this._camTransitioning = false;
        const speed = clamp(this._camGoal.dist * 0.65, 0.3, 5.5) * dt;
        const sinA = Math.sin(this._camGoal.az);
        const cosA = Math.cos(this._camGoal.az);
        const fwd = [-sinA, 0, -cosA];
        const right = [cosA, 0, -sinA];
        const move = [
          fwd[0] * fwdIn + right[0] * rightIn,
          upIn,
          fwd[2] * fwdIn + right[2] * rightIn,
        ];
        const ml = v3Len(move);
        if (ml > 1e-5) {
          const s = speed / ml;
          this._camGoal.target[0] = clamp(this._camGoal.target[0] + move[0] * s, -8, 8);
          this._camGoal.target[1] = clamp(this._camGoal.target[1] + move[1] * s, minTargetY, 5.0);
          this._camGoal.target[2] = clamp(this._camGoal.target[2] + move[2] * s, -8, 8);
        }
      }
    }

    // Optional gentle auto-orbit when not dragging.
    if (this.state.autoOrbit && this._pointers.size === 0 && !this._camTransitioning) {
      this._camGoal.az = wrapAngle(this._camGoal.az + dt * 0.22);
      this._setActivePreset(null);
    }

    // Smooth exponential damping (log-space distance for macro <-> hero flights).
    const rate = this._camTransitioning ? 7.5 : 13.0;
    const t = dt > 0 ? (1 - Math.exp(-rate * dt)) : 0;
    if (t > 0) {
      this._camCur.target = v3Lerp(this._camCur.target, this._camGoal.target, t);
      this._camCur.az = wrapAngle(lerpAngle(this._camCur.az, this._camGoal.az, t));
      this._camCur.el = this._camCur.el + (this._camGoal.el - this._camCur.el) * t;
      const logC = Math.log(Math.max(this._camCur.dist, 0.05));
      const logG = Math.log(Math.max(this._camGoal.dist, 0.05));
      this._camCur.dist = Math.exp(logC + (logG - logC) * t);

      if (this._camTransitioning) {
        const dT = v3Len(v3Sub(this._camCur.target, this._camGoal.target));
        const dA = Math.abs(wrapAngle(this._camGoal.az - this._camCur.az));
        const dE = Math.abs(this._camGoal.el - this._camCur.el);
        const dD = Math.abs(this._camGoal.dist - this._camCur.dist) / Math.max(this._camGoal.dist, 0.2);
        if (dT < 0.001 && dA < 0.001 && dE < 0.001 && dD < 0.001) {
          this._camCur.target = this._camGoal.target.slice();
          this._camCur.az = this._camGoal.az;
          this._camCur.el = this._camGoal.el;
          this._camCur.dist = this._camGoal.dist;
          this._camTransitioning = false;
        }
      }
    }
    this._camEye = this._eyeFromSpherical(this._camCur);
  }

  _getBeamColor(cam) {
    const mode = this.state.colorMode;
    if (mode === 'hologram') return v3Lerp(cam.colorLin, ICE_LIN, 0.72);
    if (mode === 'ir') return v3Lerp(cam.colorLin, IR_LIN, 0.68);
    if (mode === 'rgb') return v3Scale(cam.colorLin, 0.85);
    return cam.colorLin;
  }

  _getBouncePalette(cams) {
    const mode = this.state.colorMode;
    const n = cams.length;
    const b = new Array(n);
    let gain = 1.05;
    let contactShadow = 0.14;

    if (mode === 'hologram') {
      gain = 1.15;
      contactShadow = 0.14;
      for (let i = 0; i < n; i++) b[i] = v3Lerp(cams[i].colorLin, ICE_LIN, 0.78);
    } else if (mode === 'rgb') {
      gain = 0.36;
      contactShadow = 0.52;
      for (let i = 0; i < n; i++) b[i] = RGB_BOUNCE;
    } else if (mode === 'depth') {
      gain = 0.82;
      contactShadow = 0.20;
      for (let i = 0; i < n; i++) b[i] = DEPTH_BOUNCE[i % DEPTH_BOUNCE.length];
    } else if (mode === 'ir') {
      gain = 0.72;
      contactShadow = 0.22;
      for (let i = 0; i < n; i++) b[i] = IR_BOUNCE;
    } else {
      for (let i = 0; i < n; i++) b[i] = cams[i].colorLin;
    }
    return { b, gain, contactShadow };
  }

  _getEffectiveExposure(isDirect = false) {
    const isHdr = isDirect || this._hdrMode === 'RGBA16F';
    const base = isHdr ? 1.04 : 1.12;
    return base * this.state.exposure;
  }

  _buildLighting(camPos, camFwd, viewProj, isXr) {
    const s = this.state;
    const L = {
      shaded: s.shaded ? 1 : 0,
      ambient: s.ambient,
      baseLight: s.baseLight,
      roomBrightness: s.roomBrightness,
      spotOn: 0,
      spotPos: [camPos[0], camPos[1], camPos[2]],
      spotDir: [camFwd[0], camFwd[1], camFwd[2]],
      spotInnerDeg: DEFAULT_LIGHTING.spotInnerDeg,
      spotOuterDeg: DEFAULT_LIGHTING.spotOuterDeg,
      spotIntensity: s.spotIntensity,
      spotRoom: s.spotRoom,
      flashOn: 0,
      flashPos: [1e6, 1e6, 1e6],
      flashDir: [0, 0, -1],
      flashInnerDeg: this._flashOpts.innerDeg,
      flashOuterDeg: this._flashOpts.outerDeg,
      flashIntensity: this._flashOpts.intensity,
      flashRange: this._flashOpts.range,
      flashRoom: this._flashOpts.room,
    };

    if (s.spotlight && !isXr && viewProj) {
      const invVp = m4Invert(viewProj);
      if (invVp) {
        const worldPt = m4TransformPoint(invVp, [this._pointerNdc[0], this._pointerNdc[1], 0.5]);
        L.spotOn = 1;
        L.spotDir = v3Norm(v3Sub(worldPt, camPos), camFwd);
      }
    }

    if (this.isXrPresenting()) {
      const fs = this._xr.getFlashlightState();
      if (fs && fs.on) {
        L.flashOn = 1;
        L.flashPos = fs.pos;
        L.flashDir = v3Norm(fs.dir, [0, 0, -1]);
      }
    } else if (this._desktopFlashOn) {
      L.flashOn = 1;
      L.flashPos = [camPos[0], camPos[1], camPos[2]];
      L.flashDir = [camFwd[0], camFwd[1], camFwd[2]];
    }

    return L;
  }

  _buildRenderOptions(cycle, wavePhases, repellersWorld) {
    const s = this.state;
    return {
      renderMode: s.renderMode,
      colorMode: s.colorMode,
      pointSize: s.pointSize,
      cloudAsParticles: s.cloudAsParticles,
      shellSeparation: s.shellSeparation,
      unprojection: s.unprojection,
      noiseScale: s.noiseScale,
      flyingPixels: s.flyingPixels,
      beamIntensity: s.beamStyle === 'off' ? 0.0 : s.beamIntensity,
      assemble: this._assemble,
      wavePhase: cycle,
      wavePhases,
      irMode: s.irMode,
      meshTextureEnabled: s.meshTextureEnabled,
      meshMaxEdge: s.meshMaxEdge,
      meshSmoothing: s.meshSmoothing,
      fusionEnabled: s.fusionEnabled,
      fusionEps: s.fusionEps,
      fusionFeather: s.fusionFeather,
      fusionAnglePow: s.fusionAnglePow,
      fusionDebug: s.fusionDebug,
      liveGapFill: s.liveGapFill,
      liveGapRadiusPx: s.liveGapRadiusPx,
      liveHoleFillRadius: s.liveHoleFillRadius,
      liveExposureMatch: s.liveExposureMatch,
      liveTemporalMemory: s.liveTemporalMemory,
      showFloor: s.showFloor,
      splatScale: s.splatScale,
      splatEps: s.splatEps,
      splatSharp: s.splatSharp,
      splatCore: s.splatCore,
      splatMaxEdge: s.splatMaxEdge,
      splatBlend: s.splatBlend,
      voxelSize: s.voxelSize,
      voxelFill: s.voxelFill,
      voxelFaceShade: s.voxelFaceShade,
      persistPosEase: s.persistPosEase,
      persistColorEase: s.persistColorEase,
      persistSnap: s.persistSnap,
      persistAcquire: s.persistAcquire,
      persistFade: s.persistFade,
      persistMinConf: s.persistMinConf,
      persistBlend: s.persistBlend,
      repellers: repellersWorld,
      repelRadius: 0.18,
      repelStrength: repellersWorld.length > 0 ? 0.16 : 0.0,
      depthMinM: s.depthMinM,
      depthMaxM: s.depthMaxM,
    };
  }

  _resolveFeet(isDemo, captureMat, tMs, baseContactShadow) {
    if (!this.state.showSubject) {
      return { footL: PARKED_FOOT, footR: PARKED_FOOT, contactShadow: 0.0 };
    }
    if (isDemo) {
      if (!this._dataset) {
        return { footL: PARKED_FOOT, footR: PARKED_FOOT, contactShadow: 0.0 };
      }
      const sk = this._getDemoSkeletonFrame(this.state.frameIndex);
      const joints = sk ? sk.joints : null;
      const footL = (joints && joints[19]) || [0.1, 0.02, 0.1];
      const footR = (joints && joints[23]) || [-0.1, 0.02, -0.1];
      return { footL, footR, contactShadow: baseContactShadow };
    }

    // Live: derive from fresh fused or first fresh per-sensor COCO-17 ankles (15/16).
    let chosen = null;
    if (this._liveFusedSkel && tMs - this._liveFusedSkel.t < SKELETON_STALE_MS) {
      chosen = this._liveFusedSkel.joints;
    } else if (this._liveRawSkels.size > 0) {
      for (const [sid, entry] of this._liveRawSkels) {
        if (tMs - entry.t >= SKELETON_STALE_MS) {
          this._liveRawSkels.delete(sid);
          continue;
        }
        if (!chosen) chosen = entry.joints;
      }
    }
    if (!chosen) {
      return { footL: PARKED_FOOT, footR: PARKED_FOOT, contactShadow: 0.0 };
    }
    const aL = readAnkleJoint(chosen, 15);
    const aR = readAnkleJoint(chosen, 16);
    if (!aL && !aR) {
      return { footL: PARKED_FOOT, footR: PARKED_FOOT, contactShadow: 0.0 };
    }
    return {
      footL: aL ? m4TransformPoint(captureMat, aL) : PARKED_FOOT,
      footR: aR ? m4TransformPoint(captureMat, aR) : PARKED_FOOT,
      contactShadow: baseContactShadow,
    };
  }

  _stepParticles(dt, captureMat, repellersWorld, activeLayer, isDemo) {
    const subj = this._subjectParticles;
    const env = this._envParticles;
    const pb = this._playbackParticles;

    const subjOn = Boolean(subj && subj.isSupported() && subj.getOptions().enabled);
    const envOn = Boolean(
      !isDemo && env && env.isSupported() && env.getOptions().enabled &&
      this._envLayer && this._envLayer.hasContent(),
    );
    const pbOn = Boolean(
      pb && pb.isSupported() && this._playbackVisible && this._playbackHasFrames &&
      this.state.playbackParticlesEnabled && pb.getOptions().enabled,
    );
    if (!subjOn && !envOn && !pbOn) return;

    let repellersCap = [];
    if (repellersWorld.length > 0) {
      const invCap = m4InvertRigid(captureMat);
      repellersCap = repellersWorld.map((p) => m4TransformPoint(invCap, p));
    }

    if (subjOn) {
      if (this._subjectParticlesNeedSeed || this._subjectParticlesDirty || !subj.isSeeded()) {
        const wantReset = this._subjectParticlesNeedSeed || !subj.isSeeded();
        const didGpu = activeLayer && typeof activeLayer.scatterParticlesHome === 'function'
          ? activeLayer.scatterParticlesHome(subj, IDENTITY_M4, { reset: wantReset })
          : false;
        if (didGpu) {
          this._subjectParticlesNeedSeed = false;
        } else {
          const sample = activeLayer ? activeLayer.sampleWorldPoints(SUBJECT_PARTICLE_CAP, IDENTITY_M4) : null;
          if (sample && sample.count > 0) {
            if (wantReset) {
              subj.seedFrom(sample.positions, sample.rgb, sample.count);
            } else {
              subj.setHome(sample.positions, sample.rgb, sample.count);
            }
            this._subjectParticlesNeedSeed = false;
          }
        }
        this._subjectParticlesDirty = false;
      }
      subj.setRepellers(repellersCap);
      subj.step(dt, this._animTime);
    }

    if (envOn) {
      if (this._envParticlesNeedSeed || !env.isSeeded()) {
        const pts = this._envLayer.getPoints();
        if (pts && pts.count > 0) {
          env.seedFrom(pts.positions, pts.rgb, pts.count);
          this._envParticlesNeedSeed = false;
        }
      }
      env.setRepellers(repellersCap);
      env.step(dt, this._animTime);
    }

    if (pbOn) {
      if (this._playbackParticlesNeedSeed || this._playbackParticlesDirty || !pb.isSeeded()) {
        const wantReset = this._playbackParticlesNeedSeed || !pb.isSeeded();
        const didGpu = this._playbackLayer && typeof this._playbackLayer.scatterParticlesHome === 'function'
          ? this._playbackLayer.scatterParticlesHome(pb, this._playbackOffsetMat, { reset: wantReset })
          : false;
        if (didGpu) {
          this._playbackParticlesNeedSeed = false;
        } else {
          const sample = this._playbackLayer
            ? this._playbackLayer.sampleWorldPoints(SUBJECT_PARTICLE_CAP, this._playbackOffsetMat)
            : null;
          if (sample && sample.count > 0) {
            if (wantReset) {
              pb.seedFrom(sample.positions, sample.rgb, sample.count);
            } else {
              pb.setHome(sample.positions, sample.rgb, sample.count);
            }
            this._playbackParticlesNeedSeed = false;
          }
        }
        this._playbackParticlesDirty = false;
      }
      pb.setRepellers(repellersCap);
      pb.step(dt, this._animTime);
    }
  }

  _stepSimulation(dt, tMs, { updateDesktopCam = true } = {}) {
    // Re-beam sweep progress (runs even while demo playback is paused).
    if (this._rebeamStartMs !== null) {
      const elapsed = tMs - this._rebeamStartMs;
      if (elapsed >= REBEAM_DURATION_MS) {
        this._assemble = 1.0;
        this._rebeamStartMs = null;
      } else {
        this._assemble = clamp(elapsed / REBEAM_DURATION_MS, 0.0, 1.0);
      }
    } else {
      this._assemble = 1.0;
    }

    const s = this.state;
    const isDemo = s.source === 'demo';

    // Advance demo walk-cycle frame when playing in demo mode.
    if (isDemo && this._dataset && s.playing && !s.timeFreeze && dt > 0) {
      const fps = this._dataset.fps || 30;
      const nFrames = Math.max(1, this._dataset.nFrames || 1);
      this._frameAccum += dt * fps * s.speed;
      if (this._frameAccum >= 1.0) {
        const step = Math.floor(this._frameAccum);
        this._frameAccum -= step;
        const nextFi = (s.frameIndex + step) % nFrames;
        if (nextFi !== s.frameIndex) {
          s.frameIndex = nextFi;
          if (this._onFrameChange) this._onFrameChange(nextFi);
        }
      }
    }

    if (updateDesktopCam) {
      this._updateCamera(dt);
    }

    if (isDemo && this._dataset) {
      this._syncDemoFrame(false);
    }

    const cams = this._getActiveCams();
    const activeLayer = this._getActiveLayer();
    const captureMat = this._getActiveCaptureMat();
    const cycle = this._animTime * 0.62;
    const denom = Math.max(cams.length, 3);
    const wavePhases = new Array(cams.length);
    for (let i = 0; i < cams.length; i++) {
      wavePhases[i] = (((cycle - i / denom) % 1) + 1) % 1;
    }

    const repellersWorld = this._xr ? this._xr.getRepellersWorld() : [];
    const subjectOpts = this._buildRenderOptions(cycle, wavePhases, repellersWorld);
    const playbackOpts = {
      ...subjectOpts,
      irMode: false,
      assemble: 1.0,
      beamIntensity: 0.0,
    };
    const envOpts = {
      visible: s.showEnvironment,
      renderMode: s.envRenderMode,
      pointSize: s.pointSize,
      cloudAsParticles: s.cloudAsParticles,
      colorMode: s.colorMode,
      repellers: repellersWorld,
      repelRadius: 0.18,
      repelStrength: repellersWorld.length > 0 ? 0.16 : 0.0,
      depthMinM: s.depthMinM,
      depthMaxM: s.depthMaxM,
      worldMorph: this._worldMorphUniforms,
    };

    // Step SubjectLayers once per frame (before any WebXR stereo eye loop).
    if (activeLayer) {
      activeLayer.tick(dt, subjectOpts, captureMat);
    }
    const drawPlayback = Boolean(this._playbackLayer && this._playbackVisible && this._playbackHasFrames);
    const playbackCaptureMat = drawPlayback ? m4Mul(captureMat, this._playbackOffsetMat) : captureMat;
    if (drawPlayback) {
      this._playbackLayer.tick(dt, playbackOpts, playbackCaptureMat);
    }

    // Step GPU particle fields once per frame (before eye loop).
    this._stepParticles(dt, captureMat, repellersWorld, activeLayer, isDemo);

    // Prepare active beam sources and lazily refresh dirty beam VBOs once per frame.
    const beamsOn = s.beamStyle !== 'off' && s.beamIntensity > 0.001 && s.showSubject && cams.length > 0;
    const beamSources = [];
    const beamSourceById = new Map();
    if (beamsOn && activeLayer) {
      const rawSources = activeLayer.getBeamSources(captureMat);
      for (let i = 0; i < rawSources.length; i++) {
        const src = rawSources[i];
        if (!src.visible || !src.frame || src.frame.kind !== 'depth' || !(src.frame.count > 0)) continue;
        if (!src.xyTex || !src.xyTex.tex) continue;
        const cam = this._getActiveCamById(src.sensorId);
        if (!cam || !cam.visible) continue;
        if (!cam.beam) {
          cam.beam = this._createBeamGpu();
          cam.beamDirty = true;
        }
        if (cam.beamDirty) {
          this._uploadBeamBuffer(cam.beam, src.frame, cam.slotIndex);
          cam.beamDirty = false;
        }
        const entry = {
          src,
          cam,
          rG2w: m3FromM4(src.g2w),
          tG2w: [src.g2w[12], src.g2w[13], src.g2w[14]],
          sensorOrigin: [src.d2w[12], src.d2w[13], src.d2w[14]],
        };
        beamSources.push(entry);
        beamSourceById.set(src.sensorId, entry);
      }
    }

    // Compute floor bounce palette and stage tint.
    const bounce = this._getBouncePalette(cams);
    let activeCount = 0;
    let stR = 0, stG = 0, stB = 0;
    for (let i = 0; i < cams.length; i++) {
      if (!cams[i].visible) continue;
      activeCount += 1;
      stR += bounce.b[i][0];
      stG += bounce.b[i][1];
      stB += bounce.b[i][2];
    }
    const activeSum = Math.max(activeCount, 1.0);
    const stageTint = [stR / activeSum, stG / activeSum, stB / activeSum];

    // Check whether live room is empty so we do not project a glowing puddle on an empty floor.
    let bounceGain = s.showSubject ? bounce.gain : 0.0;
    if (!isDemo && s.showSubject) {
      const st = activeLayer ? activeLayer.getStatus() : null;
      const pbSt = drawPlayback ? this._playbackLayer.getStatus() : null;
      if ((!st || st.totalPoints === 0) && (!pbSt || pbSt.totalPoints === 0)) {
        bounceGain = 0.0;
      }
    }
    const feet = this._resolveFeet(isDemo, captureMat, tMs, bounce.contactShadow);

    // Step World Morph radial wave (anchored to subject feet XZ).
    if (feet && feet.footL && feet.footL[1] < 10.0 && feet.footR && feet.footR[1] < 10.0) {
      this._lastSubjectCentroid[0] = (feet.footL[0] + feet.footR[0]) * 0.5;
      this._lastSubjectCentroid[2] = (feet.footL[2] + feet.footR[2]) * 0.5;
    }
    if (this._worldMorph) {
      this._worldMorph.setOrigin([this._lastSubjectCentroid[0], this._lastSubjectCentroid[2]]);
      this._worldMorphUniforms = this._worldMorph.update(dt);
      envOpts.worldMorph = this._worldMorphUniforms;
    }

    // Step Time Trails (throttled capture on intervalSec, 0 CPU sampling when off).
    const nowSec = tMs * 0.001;
    if (this._timeTrails && s.timeTrailEnabled && !s.timeFreeze &&
        nowSec - this._lastTrailCaptureSec >= Math.max(0.1, s.timeTrailInterval || 0.35)) {
      const sample = this.sampleActiveCloud(20000);
      if (sample && sample.count > 0) {
        if (this._timeTrails.capture(sample.positions, sample.rgb, sample.count, nowSec)) {
          this._lastTrailCaptureSec = nowSec;
        }
      }
    }

    // Step Multi-Self Echoes and Parallel Path counterfactual clones.
    if (this._echoManager && this._echoManager.getCount() > 0) {
      this._activeEchoBatches = this._echoManager.step(dt);
    } else if (this._activeEchoBatches && this._activeEchoBatches.length > 0) {
      this._activeEchoBatches = [];
    }
    if (this._parallelPaths && this._parallelPaths.getActiveCount() > 0) {
      this._parallelPaths.update(dt);
    }

    // Step Out-of-Body / Perspective controller.
    if (this._perspective) {
      const subjectPose = this._resolveSubjectPose(isDemo, captureMat, tMs);
      const echoPose = this._echoManager ? this._echoManager.getEchoHeadPose() : null;
      this._perspectiveView = this._perspective.update(dt, {
        subjectPose,
        echoPose,
        baseCamera: { eye: this._camEye, target: this._camCur.target },
      });
    }

    // Update local XR gizmo visibility (remote peers stay visible independently when fresh).
    const alignState = this._xr ? this._xr.getAlignState() : null;
    const showLocalXr = Boolean(s.showXrGizmo || this.isXrPresenting() || (alignState && alignState.active));
    const hasRemoteXr = this._hasFreshRemoteXr(tMs);
    if (this._overlays) {
      if (showLocalXr && this._xr) {
        const gs = this._xr.getGizmoState();
        gs.visible = true;
        this._overlays.setLocalXrGizmo(gs);
      } else {
        this._overlays.setLocalXrGizmo(null);
      }
    }

    return {
      isDemo,
      cams,
      activeLayer,
      captureMat,
      wavePhases,
      subjectOpts,
      playbackOpts,
      envOpts,
      drawPlayback,
      drawEnv: Boolean(!isDemo && s.showEnvironment && this._envLayer && this._envLayer.hasContent()),
      beamsOn,
      beamSources,
      beamSourceById,
      bounce,
      bounceGain,
      stageTint,
      feet,
      showXrGizmo: showLocalXr || hasRemoteXr,
    };
  }

  _setBeamUnprojectUniforms(u, entry) {
    const gl = this.gl;
    const { src, cam, rG2w, tG2w, sensorOrigin } = entry;
    const frame = src.frame;
    const xyTex = src.xyTex;
    const d = src.calib && src.calib.depth ? src.calib.depth : null;
    const isDemo = Boolean(frame.isDemo);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, xyTex.tex);
    u1i(gl, u.uXyTable, 0);
    u2i(gl, u.uTexSize, xyTex.width, xyTex.height);
    u2f(gl, u.uGridStep, Math.max(1, frame.stepU || 1), Math.max(1, frame.stepV || 1));
    if (d) {
      u2f(gl, u.uPrincipal, d.cx, d.cy);
      u2f(gl, u.uFocal, d.fx, d.fy);
    } else {
      u2f(gl, u.uPrincipal, 0, 0);
      u2f(gl, u.uFocal, 1, 1);
    }
    u1f(gl, u.uPinhole, this.state.unprojection === 'pinhole' ? 1.0 : 0.0);
    u1f(gl, u.uNoiseScale, isDemo ? this.state.noiseScale : 0.0);
    if (isDemo) u2f(gl, u.uDepthRangeMm, 500.0, 5460.0);
    else u2f(gl, u.uDepthRangeMm, 1.0, 65535.0);
    u1f(gl, u.uShellSep, this.state.shellSeparation);
    uMat3(gl, u.uR_d2w, rG2w);
    u3f(gl, u.uT_d2w, tG2w[0], tG2w[1], tG2w[2]);
    u3f(gl, u.uSensorOrigin, sensorOrigin[0], sensorOrigin[1], sensorOrigin[2]);
    u1f(gl, u.uCamIndex, cam.slotIndex);
    u1f(gl, u.uAssemble, this._assemble);
  }

  _renderScene(ctx, fs, tMs) {
    const gl = this.gl;
    const P = this._programs;
    const s = this.state;
    const {
      isDemo,
      cams,
      activeLayer,
      wavePhases,
      subjectOpts,
      playbackOpts,
      envOpts,
      drawPlayback,
      drawEnv,
      beamsOn,
      beamSources,
      beamSourceById,
      bounce,
      bounceGain,
      stageTint,
      feet,
      showXrGizmo,
    } = fs;

    const view = ctx.view;
    const proj = ctx.proj;
    const viewProj = ctx.viewProj;
    const eye = ctx.camPos;
    const direct = Boolean(ctx.directOutput);
    const exposure = ctx.exposure;

    // Transpose upper-left 3x3 of orthonormal view matrix (column-major).
    const ivr = this._invViewRot;
    ivr[0] = view[0]; ivr[1] = view[4]; ivr[2] = view[8];
    ivr[3] = view[1]; ivr[4] = view[5]; ivr[5] = view[9];
    ivr[6] = view[2]; ivr[7] = view[6]; ivr[8] = view[10];

    // 1. Honed-basalt studio floor (y = 0, opaque; writes depth for Early-Z sky).
    if (s.showFloor && P.floor) {
      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LESS);
      gl.depthMask(true);
      gl.disable(gl.BLEND);
      gl.disable(gl.CULL_FACE);
      gl.useProgram(P.floor.prog);
      const u = P.floor.u;

      if (this._basaltTex) {
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, this._basaltTex);
        u1i(gl, u.uBasaltTex, 0);
      }

      const fPos = this._floorSensorPos;
      const fCol = this._floorSensorCol;
      const fAct = this._floorSensorActive;
      const fBnc = this._floorSensorBounce;
      const fTc = this._floorTripodCenter;
      const fHasT = this._floorSensorHasTripod;
      const fFeet = this._floorTripodFeet;
      fPos.fill(0);
      fCol.fill(0);
      fAct.fill(0);
      fBnc.fill(0);
      fTc.fill(0);
      fHasT.fill(0);
      fFeet.fill(0);

      // Preserve exact order for <= MAX_SHADER_SENSORS; prioritize visible sensors when > 8.
      let floorCount = 0;
      const writeFloorSensor = (idx) => {
        const c = cams[idx];
        const b = bounce.b[idx];
        const o = floorCount;
        const o3 = o * 3;
        const o2 = o * 2;
        const o6 = o * 6;
        fPos[o3] = c.tD2w[0]; fPos[o3 + 1] = c.tD2w[1]; fPos[o3 + 2] = c.tD2w[2];
        fCol[o3] = c.colorLin[0]; fCol[o3 + 1] = c.colorLin[1]; fCol[o3 + 2] = c.colorLin[2];
        fAct[o] = c.visible ? 1.0 : 0.0;
        fBnc[o3] = b[0]; fBnc[o3 + 1] = b[1]; fBnc[o3 + 2] = b[2];
        fTc[o2] = c.tripodCenter[0]; fTc[o2 + 1] = c.tripodCenter[1];
        fHasT[o] = c.hasTripod ? 1.0 : 0.0;
        const tf = c.tripodFeet;
        fFeet[o6 + 0] = tf[0][0]; fFeet[o6 + 1] = tf[0][1];
        fFeet[o6 + 2] = tf[1][0]; fFeet[o6 + 3] = tf[1][1];
        fFeet[o6 + 4] = tf[2][0]; fFeet[o6 + 5] = tf[2][1];
        floorCount++;
      };
      if (cams.length <= MAX_SHADER_SENSORS) {
        for (let i = 0; i < cams.length; i++) writeFloorSensor(i);
      } else {
        for (let i = 0; i < cams.length && floorCount < MAX_SHADER_SENSORS; i++) {
          if (cams[i].visible) writeFloorSensor(i);
        }
        for (let i = 0; i < cams.length && floorCount < MAX_SHADER_SENSORS; i++) {
          if (!cams[i].visible) writeFloorSensor(i);
        }
      }

      uMat4(gl, u.uViewProj, viewProj);
      u3f(gl, u.uCamPos, eye[0], eye[1], eye[2]);
      u1i(gl, u.uSensorCount, floorCount);
      u3fv(gl, u.uSensorPos, fPos);
      u3fv(gl, u.uSensorCol, fCol);
      u1fv(gl, u.uSensorActive, fAct);
      u3fv(gl, u.uSensorBounce, fBnc);
      u2fv(gl, u.uTripodCenter, fTc);
      u1fv(gl, u.uSensorHasTripod, fHasT);
      u2fv(gl, u.uTripodFeet, fFeet);
      u1f(gl, u.uBounceGain, bounceGain);
      u1f(gl, u.uContactShadow, feet.contactShadow);
      u1f(gl, u.uShellSep, s.shellSeparation);
      u1f(gl, u.uAssemble, this._assemble);
      u3f(gl, u.uFootL, feet.footL[0], feet.footL[1], feet.footL[2]);
      u3f(gl, u.uFootR, feet.footR[0], feet.footR[1], feet.footR[2]);
      u3f(gl, u.uStageTint, stageTint[0], stageTint[1], stageTint[2]);
      u1f(gl, u.uShowGrid, s.showGrid ? 1.0 : 0.0);
      bindLightingUniforms(gl, u, ctx.lighting);
      bindWorldMorphUniforms(gl, u, this._worldMorphUniforms);
      bindDirectOutputUniforms(gl, u, direct, exposure);
      gl.bindVertexArray(this._floorVao);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    }

    const hasAvatar = Boolean(this._avatarRenderer && this._avatarRenderer.hasAvatar());
    const drawAvatar = Boolean(s.showSubject && hasAvatar && (s.avatarMode === 'hybrid' || s.avatarMode === 'avatar'));
    const drawSubjectCloud = Boolean(s.showSubject && activeLayer && !(s.avatarMode === 'avatar' && hasAvatar));

    // 3. Mirrored soft floor reflection (after floor, before rig & opaque).
    if (s.showFloor && !ctx.isXr && eye[1] > 0.02) {
      const reflCtx = { ...ctx, isReflection: true };
      if (drawSubjectCloud) {
        activeLayer.renderReflection(reflCtx, subjectOpts);
      }
      if (drawPlayback) {
        const pbReflCtx = { ...reflCtx, captureMat: m4Mul(reflCtx.captureMat, this._playbackOffsetMat) };
        this._playbackLayer.renderReflection(pbReflCtx, playbackOpts);
      }
    }

    // 4. Hardware PBR (cables, tripods, Azure Kinect DK housings, emissive lenses).
    const cablesMesh = this._getActiveCablesMesh();
    if (P.pbr && (cams.length > 0 || cablesMesh)) {
      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LESS);
      gl.depthMask(true);
      gl.disable(gl.BLEND);
      gl.enable(gl.CULL_FACE);
      gl.cullFace(gl.BACK);
      gl.frontFace(gl.CCW);
      gl.useProgram(P.pbr.prog);
      const u = P.pbr.u;
      uMat4(gl, u.uViewProj, viewProj);
      u3f(gl, u.uCamPos, eye[0], eye[1], eye[2]);
      bindLightingUniforms(gl, u, ctx.lighting);
      bindDirectOutputUniforms(gl, u, direct, exposure);

      if (cablesMesh) {
        u1f(gl, u.uEmissiveScale, 0.0);
        u1f(gl, u.uLensSpill, 0.0);
        gl.bindVertexArray(cablesMesh.vao);
        gl.drawElements(gl.TRIANGLES, cablesMesh.count, cablesMesh.indexType, 0);
      }

      for (let i = 0; i < cams.length; i++) {
        const c = cams[i];
        const isOn = Boolean(c.visible);
        const wp = wavePhases[i] ?? 0;
        const pulse = 0.90 + 0.18 * Math.exp(-Math.pow((wp - 0.08) / 0.14, 2));
        u3f(gl, u.uLensPos, c.lensOrigin[0], c.lensOrigin[1], c.lensOrigin[2]);
        u3f(gl, u.uLensColor, c.colorLin[0], c.colorLin[1], c.colorLin[2]);

        if (c.tripod) {
          u1f(gl, u.uEmissiveScale, isOn ? 0.8 : 0.05);
          u1f(gl, u.uLensSpill, 0.0);
          gl.bindVertexArray(c.tripod.vao);
          gl.drawElements(gl.TRIANGLES, c.tripod.count, c.tripod.indexType, 0);
        }
        if (c.housing) {
          u1f(gl, u.uEmissiveScale, isOn ? 1.0 : 0.05);
          u1f(gl, u.uLensSpill, isOn ? 0.24 * pulse : 0.0);
          gl.bindVertexArray(c.housing.vao);
          gl.drawElements(gl.TRIANGLES, c.housing.count, c.housing.indexType, 0);
        }
        if (c.emissiveLens) {
          u1f(gl, u.uEmissiveScale, isOn ? 1.55 * pulse : 0.04);
          u1f(gl, u.uLensSpill, 0.0);
          gl.bindVertexArray(c.emissiveLens.vao);
          gl.drawElements(gl.TRIANGLES, c.emissiveLens.count, c.emissiveLens.indexType, 0);
        }
      }
      gl.disable(gl.CULL_FACE);
    }

    // 4. Opaque capture layers (environment, active subject, simultaneous playback).
    const pbCtx = drawPlayback ? { ...ctx, captureMat: m4Mul(ctx.captureMat, this._playbackOffsetMat) } : ctx;
    if (drawEnv) {
      this._envLayer.renderOpaque(ctx, envOpts);
    }
    const targetFbo = (ctx.targetFbo !== undefined)
      ? ctx.targetFbo
      : ((!direct && this._fbo) ? (this._fbo.msaaFbo || this._fbo.sceneFbo) : null);
    const gapFillModeOk = s.renderMode === 'mesh' || s.renderMode === 'splats' ||
      (s.renderMode === 'points' && !s.cloudAsParticles);
    const wantLiveVol = Boolean(
      !isDemo && s.liveGapFill && s.liveGapRadiusPx > 0 && s.shellSeparation <= 0.001 &&
      gapFillModeOk && (drawSubjectCloud || drawPlayback)
    );
    const wantLiveGapFallback = Boolean(
      !direct && !ctx.isXr && !isDemo && s.liveGapFill && s.liveGapRadiusPx > 0 &&
      gapFillModeOk && (drawSubjectCloud || drawPlayback)
    );
    const includeTranspInGapFill = s.renderMode === 'mesh' || s.renderMode === 'splats';

    // Prefer real-time GPU 3D Visual-Hull + Normal-Weighted Temporal TSDF +
    // Stage 3 Fusion4D skeleton-warped canonical 4D memory when >= 2 CPV4 cameras
    // are active (desktop HDR AND WebXR stereo!).
    let usedVolSubject = false;
    let usedVolPlayback = false;
    if (wantLiveVol) {
      if (drawSubjectCloud && this._liveVolume && this._liveVolume.isSupported() &&
          typeof activeLayer.getGpuVolumeData === 'function') {
        const liveSkelJoints = this._resolveFreshLiveSkeletonJoints(tMs);
        const volOpts = liveSkelJoints
          ? { ...subjectOpts, skeletonJoints: liveSkelJoints }
          : subjectOpts;
        const volData = activeLayer.getGpuVolumeData(volOpts, ctx.captureMat);
        if (volData && this._liveVolume.render(volData.items, ctx, volOpts, targetFbo, volData.buildSig)) {
          usedVolSubject = true;
        }
      }
      if (drawPlayback && this._playbackVolume && this._playbackVolume.isSupported() &&
          typeof this._playbackLayer.getGpuVolumeData === 'function') {
        const pbSkelJoints = (this._playbackSkel && this._playbackSkel.joints &&
          Math.abs(tMs - this._playbackSkel.t) < SKELETON_STALE_MS * 2)
          ? this._playbackSkel.joints
          : null;
        const pbVolOpts = pbSkelJoints
          ? { ...playbackOpts, skeletonJoints: pbSkelJoints }
          : playbackOpts;
        const pbVolData = this._playbackLayer.getGpuVolumeData(pbVolOpts, pbCtx.captureMat);
        if (pbVolData && this._playbackVolume.render(pbVolData.items, pbCtx, pbVolOpts, targetFbo, pbVolData.buildSig)) {
          usedVolPlayback = true;
        }
      }
    }

    const remSubject = drawSubjectCloud && !usedVolSubject;
    const remPlayback = drawPlayback && !usedVolPlayback;
    let usedGapFillSubject = false;
    let usedGapFillPlayback = false;
    if (wantLiveGapFallback && (remSubject || remPlayback) &&
        this._gapFill && this._gapFill.isSupported() &&
        this._gapFill.beginCapture(ctx.viewportW, ctx.viewportH, targetFbo)) {
      if (remSubject) {
        usedGapFillSubject = true;
        activeLayer.renderOpaque(ctx, subjectOpts);
        if (includeTranspInGapFill) {
          activeLayer.renderTransparent(ctx, subjectOpts);
        }
      }
      if (remPlayback) {
        usedGapFillPlayback = true;
        this._playbackLayer.renderOpaque(pbCtx, playbackOpts);
        if (includeTranspInGapFill) {
          this._playbackLayer.renderTransparent(pbCtx, playbackOpts);
        }
      }
      this._gapFill.finishAndComposite(targetFbo, proj, { radiusPx: s.liveGapRadiusPx });
    } else {
      if (remSubject) {
        activeLayer.renderOpaque(ctx, subjectOpts);
      }
      if (remPlayback) {
        this._playbackLayer.renderOpaque(pbCtx, playbackOpts);
      }
    }

    // 5. Cyclorama backdrop at z = 1.0 with LEQUAL depth test (Early-Z culls
    //    every pixel already covered by floor, hardware rig, or opaque capture).
    if (P.sky) {
      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LEQUAL);
      gl.depthMask(false);
      gl.disable(gl.BLEND);
      gl.disable(gl.CULL_FACE);
      gl.useProgram(P.sky.prog);
      const u = P.sky.u;
      const tanX = Math.abs(proj[0]) > 1e-6 ? 1.0 / proj[0] : 1.0;
      const tanY = Math.abs(proj[5]) > 1e-6 ? 1.0 / proj[5] : 1.0;
      uMat3(gl, u.uInvViewRot, ivr);
      u2f(gl, u.uTanHalfFov, tanX, tanY);
      u2f(gl, u.uProjOffset, proj[8], proj[9]);
      u3f(gl, u.uCamPos, eye[0], eye[1], eye[2]);
      u3f(gl, u.uStageTint, stageTint[0], stageTint[1], stageTint[2]);
      bindLightingUniforms(gl, u, ctx.lighting);
      bindWorldMorphUniforms(gl, u, this._worldMorphUniforms);
      bindDirectOutputUniforms(gl, u, direct, exposure);
      gl.bindVertexArray(this._emptyVao);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }

    // 6. Optional demo ToF floor cloud (additive; drawn after sky so it stays visible when floor is off).
    if (isDemo && s.showFloorCloud && P.floorCloud && cams.length > 0) {
      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LEQUAL);
      gl.depthMask(false);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE);
      gl.useProgram(P.floorCloud.prog);
      const u = P.floorCloud.u;
      uMat4(gl, u.uViewProj, viewProj);
      u3f(gl, u.uCamPos, eye[0], eye[1], eye[2]);
      u1f(gl, u.uPinhole, s.unprojection === 'pinhole' ? 1.0 : 0.0);
      u1f(gl, u.uProjScale, ctx.projScale);
      u1f(gl, u.uDpr, ctx.dpr);
      u1f(gl, u.uPointSize, s.pointSize);
      bindDirectOutputUniforms(gl, u, direct, exposure);

      for (let i = 0; i < cams.length; i++) {
        const c = cams[i];
        if (!c.visible) continue;
        const xyU = c.xyTex[MODE_UNBINNED];
        if (!xyU) continue;
        const fc = this._ensureFloorCloud(c, s.frameIndex);
        if (!fc || fc.count === 0) continue;
        const mc = c.modes[MODE_UNBINNED];
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, xyU.tex);
        u1i(gl, u.uXyTable, 0);
        u2i(gl, u.uTexSize, xyU.width, xyU.height);
        if (mc) {
          u2f(gl, u.uPrincipal, mc.cx, mc.cy);
          u2f(gl, u.uFocal, mc.fx, mc.fy);
        }
        uMat3(gl, u.uR_d2w, c.rMat3);
        u3f(gl, u.uT_d2w, c.tD2w[0], c.tD2w[1], c.tD2w[2]);
        const fCol = s.colorMode === 'ir'
          ? v3Lerp(c.colorLin, IR_LIN, 0.75)
          : (s.colorMode === 'hologram' ? v3Lerp(c.colorLin, ICE_LIN, 0.55) : c.colorLin);
        u3f(gl, u.uColor, fCol[0], fCol[1], fCol[2]);
        gl.bindVertexArray(fc.vao);
        gl.drawArrays(gl.POINTS, 0, fc.count);
      }
    }

    // 7. Transparent capture layers (before additive ParticleFields and beams).
    if (drawEnv) {
      this._envLayer.renderTransparent(ctx, envOpts);
    }
    // In Hybrid Fill, render the 3DGS avatar BEFORE transparent live modes
    // (splats/persist) so live depth/splats always stay in front of the fill.
    const avatarBeforeLiveTransp = drawAvatar && s.avatarMode === 'hybrid';
    const renderAvatarPass = () => {
      this._avatarDepthRange[0] = s.depthMinM;
      this._avatarDepthRange[1] = s.depthMaxM;
      this._avatarRenderer.render(ctx, {
        mode: s.avatarMode,
        opacity: s.avatarOpacity,
        depthBiasM: s.avatarDepthBiasM,
        modelMat: ctx.captureMat,
        colorMode: s.colorMode,
        lighting: ctx.lighting,
        directOutput: direct,
        exposure,
        viewportW: ctx.viewportW,
        viewportH: ctx.viewportH,
        view: ctx.view,
        proj: ctx.proj,
        camPos: eye,
        depthRangeM: this._avatarDepthRange,
        time: ctx.time,
        autoSort: false,
      });
    };
    if (avatarBeforeLiveTransp) {
      renderAvatarPass();
    }
    if (drawSubjectCloud && !usedVolSubject && !(usedGapFillSubject && includeTranspInGapFill)) {
      activeLayer.renderTransparent(ctx, subjectOpts);
    }
    if (drawAvatar && !avatarBeforeLiveTransp) {
      renderAvatarPass();
    }
    if (drawPlayback && !usedVolPlayback && !(usedGapFillPlayback && includeTranspInGapFill)) {
      this._playbackLayer.renderTransparent(pbCtx, playbackOpts);
    }

    // 7b. 3D Chronophotography Time Trails, Multi-Self Echoes, and Parallel Path Clones.
    const hasTrails = Boolean(this._timeTrails && this._timeTrails.enabled && this._timeTrails.getActiveGhostCount() > 0);
    const hasEchoes = Boolean(this._timeTrails && this._activeEchoBatches && this._activeEchoBatches.length > 0);
    if (hasTrails || hasEchoes) {
      this._timeTrails.render(viewProj, {
        echoBatches: hasEchoes ? this._activeEchoBatches : null,
        camPos: eye,
        projScale: ctx.projScale,
        dpr: ctx.dpr,
        pointSize: s.pointSize,
        time: ctx.time,
        directOutput: direct,
        exposure,
      });
    }
    if (this._parallelPaths && this._parallelPaths.getActiveCount() > 0) {
      this._parallelPaths.render(viewProj, {
        camPos: eye,
        projScale: ctx.projScale,
        dpr: ctx.dpr,
        pointSize: s.pointSize,
        time: ctx.time,
        directOutput: direct,
        exposure,
        lighting: ctx.lighting,
        blendStyle: s.parallelCloneStyle,
      });
    }

    // 8. GPU particle fields (can also remain visible when solid subject/env is hidden).
    if (!isDemo && this._envParticles && this._envLayer && this._envLayer.hasContent()) {
      this._envParticles.render(ctx);
    }
    if (this._subjectParticles) {
      this._subjectParticles.render(ctx);
    }
    if (drawPlayback && s.playbackParticlesEnabled && this._playbackParticles) {
      this._playbackParticles.render(ctx);
    }

    // 9. Curved FOV frustum wireframe.
    if (s.showFrustums && P.line && cams.length > 0) {
      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LEQUAL);
      gl.depthMask(false);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.useProgram(P.line.prog);
      const u = P.line.u;
      uMat4(gl, u.uViewProj, viewProj);
      u2f(gl, u.uFadeRange, 0.55, 2.85);
      bindDirectOutputUniforms(gl, u, direct, exposure);
      for (let i = 0; i < cams.length; i++) {
        const c = cams[i];
        if (!c.visible || !c.frustumLine) continue;
        const clipFloor = s.showFloor && (isDemo || c.calibrated || this._hasFloorSnap);
        u1f(gl, u.uClipFloor, clipFloor ? 1.0 : 0.0);
        const col = this._getBeamColor(c);
        u3f(gl, u.uColor, col[0], col[1], col[2]);
        u3f(gl, u.uFadeOrigin, c.tD2w[0], c.tD2w[1], c.tD2w[2]);
        u1f(gl, u.uOpacity, 0.19);
        gl.bindVertexArray(c.frustumLine.vao);
        gl.drawArrays(gl.LINES, 0, c.frustumLine.count);
      }
    }

    // 10. Additive optical beaming (cone, gossamer rays, in-flight point packets).
    if (beamsOn) {
      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LEQUAL);
      gl.depthMask(false);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE);
      gl.disable(gl.CULL_FACE);

      // 10a. Curved volumetric FOV cone haze.
      if (P.cone) {
        gl.useProgram(P.cone.prog);
        const u = P.cone.u;
        uMat4(gl, u.uViewProj, viewProj);
        u3f(gl, u.uCamPos, eye[0], eye[1], eye[2]);
        bindDirectOutputUniforms(gl, u, direct, exposure);
        const coneGain = 0.014 * s.beamIntensity;
        for (let i = 0; i < cams.length; i++) {
          const c = cams[i];
          if (!c.visible || !c.frustumCone) continue;
          if (!isDemo && !beamSourceById.has(c.sensorId)) continue;
          const col = this._getBeamColor(c);
          u3f(gl, u.uColor, col[0], col[1], col[2]);
          u1f(gl, u.uIntensity, coneGain);
          u1f(gl, u.uWavePhase, wavePhases[i] ?? 0);
          gl.bindVertexArray(c.frustumCone.vao);
          gl.drawElements(gl.TRIANGLES, c.frustumCone.count, c.frustumCone.indexType, 0);
        }
      }

      // 10b. Gossamer optical projection rays (instanced GL_LINES).
      if ((s.beamStyle === 'both' || s.beamStyle === 'rays') && P.beamRay && beamSources.length > 0) {
        gl.useProgram(P.beamRay.prog);
        const u = P.beamRay.u;
        uMat4(gl, u.uViewProj, viewProj);
        u1f(gl, u.uBeamIntensity, s.beamIntensity);
        bindDirectOutputUniforms(gl, u, direct, exposure);
        const baseRayGain = (s.beamStyle === 'rays' ? 1.25 : 0.88) * (this._isMobile ? 1.35 : 1.0);
        for (let i = 0; i < beamSources.length; i++) {
          const entry = beamSources[i];
          const c = entry.cam;
          if (!c.beam || c.beam.rayCount <= 0) continue;
          const lensDist = v3Len(v3Sub(eye, c.lensOrigin));
          const macroT = clamp((lensDist - 0.28) / 1.05, 0, 1);
          const macroBoost = 1.65 - 0.65 * (macroT * macroT * (3 - 2 * macroT));
          u1f(gl, u.uRayGain, baseRayGain * macroBoost);
          this._setBeamUnprojectUniforms(u, entry);
          const col = this._getBeamColor(c);
          u3f(gl, u.uBeamColor, col[0], col[1], col[2]);
          u1f(gl, u.uWavePhase, wavePhases[c.slotIndex] ?? 0);
          gl.bindVertexArray(c.beam.beamRayVao);
          gl.drawArraysInstanced(gl.LINES, 0, 2, c.beam.rayCount);
        }
      }

      // 10c. In-flight beamed point packets.
      if ((s.beamStyle === 'both' || s.beamStyle === 'points') && P.beamPacket && beamSources.length > 0) {
        gl.useProgram(P.beamPacket.prog);
        const u = P.beamPacket.u;
        uMat4(gl, u.uViewProj, viewProj);
        u3f(gl, u.uCamPos, eye[0], eye[1], eye[2]);
        u1f(gl, u.uTime, ctx.time);
        u1f(gl, u.uProjScale, ctx.projScale);
        u1f(gl, u.uDpr, ctx.dpr);
        bindDirectOutputUniforms(gl, u, direct, exposure);
        const basePktInt = s.beamIntensity * (s.beamStyle === 'points' ? 1.25 : 1.0);
        for (let i = 0; i < beamSources.length; i++) {
          const entry = beamSources[i];
          const c = entry.cam;
          if (!c.beam || c.beam.beamCount <= 0) continue;
          const lensDist = v3Len(v3Sub(eye, c.lensOrigin));
          const macroT = clamp((lensDist - 0.28) / 1.05, 0, 1);
          const macroBoost = 2.0 - 1.0 * (macroT * macroT * (3 - 2 * macroT));
          u1f(gl, u.uBeamIntensity, basePktInt * macroBoost);
          this._setBeamUnprojectUniforms(u, entry);
          const col = this._getBeamColor(c);
          u3f(gl, u.uBeamColor, col[0], col[1], col[2]);
          u1f(gl, u.uWavePhase, wavePhases[c.slotIndex] ?? 0);
          gl.bindVertexArray(c.beam.beamPacketVao);
          gl.drawArrays(gl.POINTS, 0, c.beam.beamCount);
        }
      }
    }

    // 11. Floating studio dust motes + crisp active D0 lens-flare glints (Layer 4).
    if (P.sprite) {
      this._drawPreparedDustAndGlints(ctx);
    }

    // 12. 3D overlays (skeletons, calibration balls, XR gizmos, gravity vectors).
    if (this._overlays) {
      this._overlays.render(ctx, {
        showSkeleton: s.showSkeleton,
        perCameraSkeletons: s.perCameraSkeletons,
        showXrGizmo,
        showGravity: s.showGravity && !isDemo,
        nowMs: tMs,
        prepared: true,
      });
    }

    gl.bindVertexArray(null);
    gl.activeTexture(gl.TEXTURE0);
  }

  _ensureSpriteCapacity(needed) {
    if (needed <= this._spriteCap) return;
    let cap = this._spriteCap;
    while (cap < needed) cap *= 2;
    this._spriteCap = cap;
    this._spriteData = new Float32Array(cap * 9);
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, this._spriteVbo);
    gl.bufferData(gl.ARRAY_BUFFER, this._spriteData.byteLength, gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
  }

  _prepareDustAndGlints(eye, dpr, t, L, cams, wavePhases) {
    const gl = this.gl;
    this._ensureSpriteCapacity(this._dust.length + cams.length);
    const data = this._spriteData;
    const s = this.state;
    const maxPt = this._maxPointSize;
    let n = 0;

    let anyOn = false;
    for (let i = 0; i < cams.length; i++) {
      if (cams[i].visible) { anyOn = true; break; }
    }
    let roomFactor = 1.0;
    if (L) {
      if (L.flashOn) roomFactor *= L.flashRoom;
      if (L.spotOn) roomFactor *= L.spotRoom;
    }
    const dustScale = (anyOn ? clamp(0.45 + 0.55 * s.beamIntensity, 0.25, 1.3) : 0.2) * roomFactor;
    const nCams = cams.length;

    for (let i = 0; i < this._dust.length; i++) {
      const d = this._dust[i];
      const px = d.x + Math.sin(t * d.speed + d.phase) * 0.08;
      const py = d.y + Math.cos(t * d.speed * 0.7 + d.phase * 1.3) * 0.06;
      const pz = d.z + Math.cos(t * d.speed * 0.85 + d.phase) * 0.08;
      const cam = nCams > 0 ? cams[d.seedIdx % nCams] : null;
      const useCam = Boolean(cam && cam.visible);
      const col = useCam
        ? v3Lerp(this._getBeamColor(cam), [0.8, 0.88, 0.96], 0.55)
        : [0.55, 0.65, 0.78];
      const tw = 0.65 + 0.35 * Math.sin(t * 1.4 + d.phase * 2.1);
      const o = n * 9;
      data[o + 0] = px;
      data[o + 1] = py;
      data[o + 2] = pz;
      data[o + 3] = col[0];
      data[o + 4] = col[1];
      data[o + 5] = col[2];
      data[o + 6] = Math.min(d.size * dpr, maxPt);
      data[o + 7] = d.alpha * tw * dustScale;
      data[o + 8] = 0.0;
      n++;
    }

    // Crisp additive optical glint at each active D0 ToF lens.
    for (let i = 0; i < nCams; i++) {
      const c = cams[i];
      if (!c.visible) continue;
      const gx = c.lensOrigin[0] + c.dFwd[0] * 0.006;
      const gy = c.lensOrigin[1] + c.dFwd[1] * 0.006;
      const gz = c.lensOrigin[2] + c.dFwd[2] * 0.006;
      const toCam = [eye[0] - gx, eye[1] - gy, eye[2] - gz];
      const dist = v3Len(toCam);
      if (dist < 0.05) continue;
      const facing = (toCam[0] * c.dFwd[0] + toCam[1] * c.dFwd[1] + toCam[2] * c.dFwd[2]) / dist;
      const faceFade = clamp((facing + 0.04) / 0.38, 0, 1);
      if (faceFade <= 0.001) continue;

      const distT = clamp((dist - 0.35) / 3.2, 0, 1);
      const sizePx = Math.min((22 + distT * 20) * dpr, maxPt);
      const macroAtt = 0.55 + 0.45 * clamp((dist - 0.28) / 0.9, 0, 1);
      const wp = wavePhases[i] ?? 0;
      const pulse = 0.88 + 0.38 * Math.exp(-Math.pow((wp - 0.05) / 0.10, 2));
      const beamMul = s.beamStyle === 'off' ? 0.55 : clamp(0.65 + 0.55 * s.beamIntensity, 0.4, 1.5);
      const col = this._getBeamColor(c);
      const o = n * 9;
      data[o + 0] = gx;
      data[o + 1] = gy;
      data[o + 2] = gz;
      data[o + 3] = col[0];
      data[o + 4] = col[1];
      data[o + 5] = col[2];
      data[o + 6] = sizePx;
      data[o + 7] = 1.15 * faceFade * macroAtt * pulse * beamMul;
      data[o + 8] = 1.0;
      n++;
    }

    this._spriteCount = n;
    if (n > 0) {
      gl.bindBuffer(gl.ARRAY_BUFFER, this._spriteVbo);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, data, 0, n * 9);
      gl.bindBuffer(gl.ARRAY_BUFFER, null);
    }
  }

  _drawPreparedDustAndGlints(ctx) {
    const n = this._spriteCount;
    if (n === 0) return;
    const gl = this.gl;
    const P = this._programs.sprite;
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.depthMask(false);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE);
    gl.useProgram(P.prog);
    uMat4(gl, P.u.uViewProj, ctx.viewProj);
    bindDirectOutputUniforms(gl, P.u, Boolean(ctx.directOutput), ctx.exposure);
    gl.bindVertexArray(this._spriteVao);
    gl.drawArrays(gl.POINTS, 0, n);
  }

  _renderPost(W, H) {
    const gl = this.gl;
    const fbo = this._fbo;
    const P = this._programs;
    const isHdr = this._hdrMode === 'RGBA16F';

    gl.disable(gl.DEPTH_TEST);
    gl.depthMask(false);
    gl.disable(gl.BLEND);
    gl.disable(gl.CULL_FACE);
    gl.disable(gl.SCISSOR_TEST);
    gl.bindVertexArray(this._emptyVao);

    const canBloom = Boolean(fbo.bloom.length === 3 && P.bloomPrefilter && P.bloomBlur);
    let bloomStr = 0.28;
    if (this.state.colorMode === 'rgb') bloomStr = 0.14;
    else if (this.state.colorMode === 'hologram') bloomStr = 0.34;
    else if (this.state.colorMode === 'ir' || this.state.colorMode === 'depth') bloomStr = 0.20;
    if (!isHdr) bloomStr *= 0.65;
    bloomStr *= this.state.bloomStrength;
    const runBloom = canBloom && bloomStr > 0.0001;
    if (!runBloom) bloomStr = 0.0;

    if (runBloom) {
      const b0 = fbo.bloom[0];
      const b1 = fbo.bloom[1];
      const b2 = fbo.bloom[2];

      // Half-res soft-knee bright-pass.
      gl.bindFramebuffer(gl.FRAMEBUFFER, b0.fboA);
      gl.viewport(0, 0, b0.w, b0.h);
      gl.useProgram(P.bloomPrefilter.prog);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, fbo.sceneTex);
      u1i(gl, P.bloomPrefilter.u.uSource, 0);
      u2f(gl, P.bloomPrefilter.u.uTexelSize, 1.0 / W, 1.0 / H);
      u1f(gl, P.bloomPrefilter.u.uThreshold, isHdr ? 1.18 : 0.76);
      u1f(gl, P.bloomPrefilter.u.uKnee, isHdr ? 0.50 : 0.24);
      gl.drawArrays(gl.TRIANGLES, 0, 3);

      // Separable Gaussian blur across 3 mip levels.
      gl.useProgram(P.bloomBlur.prog);
      u1i(gl, P.bloomBlur.u.uSource, 0);
      const blurLevel = (srcTex, lvl, radius) => {
        gl.viewport(0, 0, lvl.w, lvl.h);
        gl.bindFramebuffer(gl.FRAMEBUFFER, lvl.fboB);
        gl.bindTexture(gl.TEXTURE_2D, srcTex);
        u2f(gl, P.bloomBlur.u.uStep, radius / lvl.w, 0.0);
        gl.drawArrays(gl.TRIANGLES, 0, 3);

        gl.bindFramebuffer(gl.FRAMEBUFFER, lvl.fboA);
        gl.bindTexture(gl.TEXTURE_2D, lvl.texB);
        u2f(gl, P.bloomBlur.u.uStep, 0.0, radius / lvl.h);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
      };
      blurLevel(b0.texA, b0, 1.0);
      blurLevel(b0.texA, b1, 1.15);
      blurLevel(b1.texA, b2, 1.3);
    }

    // Final AgX tone-mapped composite to canvas backbuffer.
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, W, H);
    if (P.composite) {
      gl.useProgram(P.composite.prog);
      const u = P.composite.u;
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, fbo.sceneTex);
      u1i(gl, u.uScene, 0);

      const t0 = runBloom ? fbo.bloom[0].texA : fbo.sceneTex;
      const t1 = runBloom ? fbo.bloom[1].texA : fbo.sceneTex;
      const t2 = runBloom ? fbo.bloom[2].texA : fbo.sceneTex;
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, t0);
      u1i(gl, u.uBloom0, 1);
      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, t1);
      u1i(gl, u.uBloom1, 2);
      gl.activeTexture(gl.TEXTURE3);
      gl.bindTexture(gl.TEXTURE_2D, t2);
      u1i(gl, u.uBloom2, 3);

      u1f(gl, u.uBloomStrength, bloomStr);
      u1f(gl, u.uExposure, this._getEffectiveExposure(false));
      u1f(gl, u.uVignette, this.state.vignette);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.activeTexture(gl.TEXTURE0);
    }
    gl.bindVertexArray(null);
  }

  _renderDesktopPass(fs, dt, tMs, { forceSyncSort = false } = {}) {
    const gl = this.gl;
    const fbo = this._fbo;
    if (!fbo) return null;

    const W = this._width;
    const H = this._height;
    const aspect = W / Math.max(H, 1);
    const fovY = computeFovYRad(aspect);
    let eye = this._camEye;
    let target = this._camCur.target;
    const pv = this._perspectiveView;
    if (pv && pv.active) {
      const ws = Math.max(0.05, pv.worldScale || 1.0);
      eye = [pv.eye[0] / ws, pv.eye[1] / ws, pv.eye[2] / ws];
      target = [pv.target[0] / ws, pv.target[1] / ws, pv.target[2] / ws];
    }
    const view = m4LookAt(eye, target, WORLD_UP);
    const proj = m4Perspective(fovY, aspect, NEAR_PLANE, FAR_PLANE);
    const viewProj = m4Mul(proj, view);
    const projScale = H * 0.5 * proj[5];
    const camFwd = v3Norm(v3Sub(target, eye), [0, 0, -1]);
    const lighting = this._buildLighting(eye, camFwd, viewProj, false);

    const ctx = {
      gl,
      view,
      proj,
      viewProj,
      camPos: eye,
      viewportX: 0,
      viewportY: 0,
      viewportW: W,
      viewportH: H,
      targetFbo: fbo.msaaFbo || fbo.sceneFbo,
      projScale,
      dpr: this._dpr,
      time: this._animTime,
      dt,
      captureMat: fs.captureMat,
      directOutput: false,
      exposure: this._getEffectiveExposure(false),
      lighting,
      isReflection: false,
      isXr: false,
      isMobile: this._isMobile,
    };

    if (this._programs.sprite) {
      this._prepareDustAndGlints(eye, this._dpr, this._animTime, lighting, fs.cams, fs.wavePhases);
    }
    if (this._overlays) {
      this._overlays.prepare(ctx, {
        showSkeleton: this.state.showSkeleton,
        perCameraSkeletons: this.state.perCameraSkeletons,
        showXrGizmo: fs.showXrGizmo,
        showGravity: this.state.showGravity && !fs.isDemo,
        nowMs: tMs,
      });
    }

    if (this._shouldDrawAvatar()) {
      this._flushAvatarPose();
      this._avatarRenderer.prepareSort(view, fs.captureMat);
    }

    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo.msaaFbo || fbo.sceneFbo);
    gl.viewport(0, 0, W, H);
    gl.depthMask(true);
    gl.colorMask(true, true, true, true);
    gl.disable(gl.SCISSOR_TEST);
    gl.clearColor(0.0, 0.0, 0.0, 1.0);
    gl.clearDepth(1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    this._renderScene(ctx, fs, tMs);

    if (fbo.msaaFbo) {
      gl.disable(gl.SCISSOR_TEST);
      gl.bindFramebuffer(gl.READ_FRAMEBUFFER, fbo.msaaFbo);
      gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, fbo.sceneFbo);
      gl.blitFramebuffer(0, 0, W, H, 0, 0, W, H, gl.COLOR_BUFFER_BIT, gl.NEAREST);
    }

    this._renderPost(W, H);
    return { viewProj, eye };
  }

  _finishFrameStats(fs, tMs) {
    this._lastRenderedMode = this.state.renderMode;
    const st = fs.activeLayer ? fs.activeLayer.getStatus() : null;
    const fb = st ? st.fallbackReason : null;
    const force = fb !== this._lastFallbackReason;
    this._lastFallbackReason = fb;
    this._emitStats(tMs, force);
  }

  _renderDesktopFrame(tMs, { invokeTick = true } = {}) {
    if (!this._isGlReady() || !this._fbo) return;
    const dt = this._advanceClock(tMs);
    if (invokeTick && this._onTick) {
      this._onTick(dt, tMs);
      if (!this._isGlReady() || !this._fbo) return;
    }

    const fs = this._stepSimulation(dt, tMs, { updateDesktopCam: true });
    const cam = this._renderDesktopPass(fs, dt, tMs);
    if (cam && !this.isXrPresenting()) {
      this._emitLabels(cam.viewProj, cam.eye, fs.cams, fs.isDemo);
    }
    this._finishFrameStats(fs, tMs);
  }

  renderOnce(tMs = nowMs()) {
    if (this.isXrPresenting()) return;
    this._renderDesktopFrame(tMs, { invokeTick: true });
  }

  _onXrRenderFrame(time, _xrFrame, views, baseLayer) {
    if (!this._isGlReady()) return;
    const gl = this.gl;
    const tMs = Number.isFinite(time) ? time : nowMs();
    const dt = this._advanceClock(tMs);

    if (this._onTick) {
      this._onTick(dt, tMs);
      if (!this._isGlReady()) return;
    }

    const wantMirror = Boolean(this.state.xrDesktopMirror && baseLayer && baseLayer.framebuffer !== null && this._fbo);
    const fs = this._stepSimulation(dt, tMs, { updateDesktopCam: wantMirror });

    const xrFbo = baseLayer ? baseLayer.framebuffer : null;
    gl.bindFramebuffer(gl.FRAMEBUFFER, xrFbo);
    gl.disable(gl.SCISSOR_TEST);
    gl.depthMask(true);
    gl.colorMask(true, true, true, true);
    gl.clearColor(0.0, 0.0, 0.0, 1.0);
    gl.clearDepth(1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    const effectiveExposure = this._getEffectiveExposure(true);

    // Prepare dynamic per-frame VBOs (dust/glints + overlays) ONCE before the
    // stereo eye loop using the mid-eye head pose so left and right eyes reuse
    // the uploaded GPU buffers without duplicate CPU work or bufferSubData.
    let headX = 0, headY = 0, headZ = 0, validViews = 0;
    let firstView = null;
    for (let i = 0; i < views.length; i++) {
      const view = views[i];
      const vp = view && view.viewport;
      if (!vp || vp.width <= 0 || vp.height <= 0) continue;
      if (!firstView) firstView = view;
      headX += view.camPos[0];
      headY += view.camPos[1];
      headZ += view.camPos[2];
      validViews++;
    }
    if (validViews > 0 && firstView) {
      const headPos = [headX / validViews, headY / validViews, headZ / validViews];
      const headFwd = v3Norm(
        [-firstView.viewMat[2], -firstView.viewMat[6], -firstView.viewMat[10]],
        [0, 0, -1],
      );
      const headLighting = this._buildLighting(headPos, headFwd, firstView.viewProj, true);
      const headProjScale = firstView.viewport.height * 0.5 * firstView.projMat[5];
      if (this._programs.sprite) {
        this._prepareDustAndGlints(headPos, 1, this._animTime, headLighting, fs.cams, fs.wavePhases);
      }
      if (this._overlays) {
        this._overlays.prepare(
          {
            gl,
            camPos: headPos,
            projScale: headProjScale,
            dpr: 1,
            time: this._animTime,
            captureMat: fs.captureMat,
            isReflection: false,
            isXr: true,
          },
          {
            showSkeleton: this.state.showSkeleton,
            perCameraSkeletons: this.state.perCameraSkeletons,
            showXrGizmo: fs.showXrGizmo,
            showGravity: this.state.showGravity && !fs.isDemo,
            nowMs: tMs,
          },
        );
      }
      if (this._shouldDrawAvatar()) {
        this._flushAvatarPose();
        const midView = this._xrMidView;
        midView.set(firstView.viewMat);
        let zx = 0, zy = 0, zz = 0;
        for (let i = 0; i < views.length; i++) {
          const v = views[i];
          const vp = v && v.viewport;
          if (!vp || vp.width <= 0 || vp.height <= 0 || !v.viewMat) continue;
          zx += v.viewMat[2];
          zy += v.viewMat[6];
          zz += v.viewMat[10];
        }
        const zLen = Math.hypot(zx, zy, zz);
        if (zLen > 1e-6) {
          midView[2] = zx / zLen;
          midView[6] = zy / zLen;
          midView[10] = zz / zLen;
        }
        midView[12] = -(midView[0] * headPos[0] + midView[4] * headPos[1] + midView[8] * headPos[2]);
        midView[13] = -(midView[1] * headPos[0] + midView[5] * headPos[1] + midView[9] * headPos[2]);
        midView[14] = -(midView[2] * headPos[0] + midView[6] * headPos[1] + midView[10] * headPos[2]);
        midView[15] = 1;
        this._avatarRenderer.prepareSort(midView, fs.captureMat);
      }
    } else {
      this._spriteCount = 0;
    }

    gl.enable(gl.SCISSOR_TEST);
    try {
      for (let i = 0; i < views.length; i++) {
        const view = views[i];
        const vp = view && view.viewport;
        if (!vp || vp.width <= 0 || vp.height <= 0) continue;
        gl.viewport(vp.x, vp.y, vp.width, vp.height);
        gl.scissor(vp.x, vp.y, vp.width, vp.height);
        const projScale = vp.height * 0.5 * view.projMat[5];
        const camFwd = v3Norm(
          [-view.viewMat[2], -view.viewMat[6], -view.viewMat[10]],
          [0, 0, -1],
        );
        const lighting = this._buildLighting(view.camPos, camFwd, view.viewProj, true);
        const ctx = {
          gl,
          view: view.viewMat,
          proj: view.projMat,
          viewProj: view.viewProj,
          camPos: view.camPos,
          viewportX: vp.x,
          viewportY: vp.y,
          viewportW: vp.width,
          viewportH: vp.height,
          targetFbo: xrFbo,
          projScale,
          dpr: 1,
          time: this._animTime,
          dt,
          captureMat: fs.captureMat,
          directOutput: true,
          exposure: effectiveExposure,
          lighting,
          isReflection: false,
          isXr: true,
          isMobile: this._isMobile,
        };
        this._renderScene(ctx, fs, tMs);
      }
    } finally {
      gl.disable(gl.SCISSOR_TEST);
    }

    if (wantMirror) {
      try {
        this._renderDesktopPass(fs, dt, tMs);
      } finally {
        gl.bindFramebuffer(gl.FRAMEBUFFER, baseLayer.framebuffer);
      }
    }

    this._clearLabelsOnce();
    this._finishFrameStats(fs, tMs);
  }

  // -------------------------------------------------------------------------
  // Labels, stats, export, and diagnostics
  // -------------------------------------------------------------------------

  _clearLabelsOnce() {
    if (this._labelsCleared) return;
    this._labelsCleared = true;
    if (this._onLabels) this._onLabels([]);
  }

  _emitLabels(viewProj, eye, cams, isDemo) {
    if (!this._onLabels) return;
    if (!this.state.showLabels || this.isXrPresenting() || cams.length === 0) {
      this._clearLabelsOnce();
      return;
    }

    const cssW = this._cssW;
    const cssH = this._cssH;
    const preset = this._activePreset;
    let anyOn = false;
    for (let i = 0; i < cams.length; i++) {
      if (cams[i].visible) { anyOn = true; break; }
    }
    const checkDemoOcclusion = isDemo && anyOn && this.state.showSubject && this.state.shellSeparation < 0.2;

    const items = new Array(cams.length);
    for (let i = 0; i < cams.length; i++) {
      const c = cams[i];
      const presetId = `k${c.sensorId}_pov`;
      const item = {
        sensorId: c.sensorId,
        label: c.label,
        hex: c.colorHex,
        x: 0,
        y: 0,
        visible: false,
        presetId,
      };
      items[i] = item;

      if (preset === presetId || preset === `k${c.sensorId}_hw`) continue;
      if (v3Len(v3Sub(eye, c.lensOrigin)) < 1.05) continue;

      if (checkDemoOcclusion) {
        const rx = c.labelAnchor[0] - eye[0];
        const rz = c.labelAnchor[2] - eye[2];
        const len2 = rx * rx + rz * rz;
        if (len2 > 1e-4) {
          const tHit = -(eye[0] * rx + eye[2] * rz) / len2;
          if (tHit > 0.08 && tHit < 0.92) {
            const cx = eye[0] + rx * tHit;
            const cz = eye[2] + rz * tHit;
            const cy = eye[1] + (c.labelAnchor[1] - eye[1]) * tHit;
            if (cx * cx + cz * cz < 0.28 * 0.28 && cy >= 0.0 && cy <= 1.82) {
              continue;
            }
          }
        }
      }

      const clip = projectClip(viewProj, c.labelAnchor);
      if (clip[3] <= 0.08) continue;
      const ndcX = clip[0] / clip[3];
      const ndcY = clip[1] / clip[3];
      const x = (ndcX * 0.5 + 0.5) * cssW;
      const y = (1.0 - (ndcY * 0.5 + 0.5)) * cssH;
      item.x = Math.round(x * 10) / 10;
      item.y = Math.round(y * 10) / 10;
      item.visible = x >= 30 && x <= cssW - 30 && y >= 78 && y <= cssH - 58;
    }

    this._labelsCleared = false;
    this._onLabels(items);
  }

  _emitStats(tMs, force = false) {
    if (!this._onStats || this._disposed) return;
    if (!force && tMs - this._lastStatsMs < STATS_INTERVAL_MS) return;
    this._lastStatsMs = tMs;

    const s = this.state;
    const isDemo = s.source === 'demo';
    const activeLayer = this._getActiveLayer();
    const layerStatus = activeLayer ? activeLayer.getStatus() : null;

    const perSensorPoints = {};
    let visibleSubjectPoints = 0;
    let allSubjectPoints = 0;

    if (isDemo && this._dataset && typeof this._dataset.getFrame === 'function') {
      const nData = this._dataset.nCams ?? this._demoCams.length;
      const keepFlying = s.flyingPixels;
      for (let i = 0; i < this._demoCams.length; i++) {
        const cam = this._demoCams[i];
        const fr = i < nData ? this._dataset.getFrame(s.depthMode, s.frameIndex, i) : null;
        const c = fr ? Math.max(0, fr.count - (keepFlying ? 0 : (fr.flyingCount || 0))) : 0;
        perSensorPoints[cam.sensorId] = c;
        allSubjectPoints += c;
        if (cam.visible) visibleSubjectPoints += c;
      }
    } else if (layerStatus) {
      for (const [sid, c] of layerStatus.perSensorPoints) {
        perSensorPoints[sid] = c;
        allSubjectPoints += c;
      }
      visibleSubjectPoints = layerStatus.totalPoints;
    }

    const pbStatus = (this._playbackLayer && this._playbackHasFrames)
      ? this._playbackLayer.getStatus()
      : null;
    const playbackPoints = (pbStatus && this._playbackVisible) ? pbStatus.totalPoints : 0;
    const activePoints = (s.showSubject ? visibleSubjectPoints : 0) + playbackPoints;
    const envPoints = this._envLayer ? this._envLayer.getPointCount() : 0;
    const totalPoints = allSubjectPoints + playbackPoints + (!isDemo ? envPoints : 0);

    const modeSynced = this._lastRenderedMode === s.renderMode && Boolean(layerStatus);
    const renderMode = modeSynced ? layerStatus.activeMode : s.renderMode;
    const fallbackReason = modeSynced ? layerStatus.fallbackReason : null;
    const hasAnyTexture = Boolean(
      (layerStatus && layerStatus.hasAnyTexture) ||
      (pbStatus && this._playbackVisible && pbStatus.hasAnyTexture),
    );

    const subjectParticleCount = (this._subjectParticles && this._subjectParticles.getOptions().enabled)
      ? this._subjectParticles.getActiveCount()
      : 0;
    const envParticleCount = (!isDemo && this._envParticles && this._envParticles.getOptions().enabled)
      ? this._envParticles.getActiveCount()
      : 0;

    this._onStats({
      fps: Math.round(this._fpsSmooth),
      activePoints,
      totalPoints,
      playbackPoints,
      envPoints,
      perSensorPoints,
      renderMode,
      fallbackReason,
      hasAnyTexture,
      preset: this._activePreset,
      dpr: this._dpr,
      source: s.source,
      presenting: this.isXrPresenting(),
      hasFloorSnap: this._hasFloorSnap,
      subjectParticleCount,
      envParticleCount,
      floatFboSupported: this._isFloatFboSupported(),
    });
  }

  sampleActiveCloud(maxPoints = 300000) {
    const layer = this._getActiveLayer();
    if (!layer) return { positions: new Float32Array(0), rgb: null, count: 0 };
    return layer.sampleWorldPoints(maxPoints, this._getActiveCaptureMat());
  }

  _resolveSubjectPose(isDemo, captureMat, tMs) {
    if (isDemo && this._dataset) {
      const sk = this._getDemoSkeletonFrame(this.state.frameIndex);
      if (sk && sk.joints) {
        const j = sk.joints;
        const head = j[26] || j[3] || [0, 1.55, 0];
        const torso = j[1] || j[0] || [0, 1.05, 0];
        const fwd = [0, 0, 1];
        if (j[26] && j[27]) {
          const dx = j[27][0] - j[26][0];
          const dz = j[27][2] - j[26][2];
          if (Math.hypot(dx, dz) > 0.01) {
            const n = v3Norm([dx, 0, dz], [0, 0, 1]);
            fwd[0] = n[0]; fwd[2] = n[2];
          }
        }
        return { head, torso, position: torso, forward: fwd };
      }
    }
    let joints = null;
    if (this._liveFusedSkel && tMs - this._liveFusedSkel.t < SKELETON_STALE_MS) {
      joints = this._liveFusedSkel.joints;
    } else if (this._liveRawSkels.size > 0) {
      for (const entry of this._liveRawSkels.values()) {
        if (tMs - entry.t < SKELETON_STALE_MS) { joints = entry.joints; break; }
      }
    }
    if (joints) {
      const p = extractPoseFromSkeleton(joints, captureMat);
      if (p) return p;
    }
    const c = this._lastSubjectCentroid;
    return { head: [c[0], 1.55, c[2]], torso: [c[0], 1.05, c[2]], position: [c[0], 1.05, c[2]], forward: [0, 0, 1] };
  }

  _createDemoEchoPlayer(timeOffsetSec = 1.2) {
    const ds = this._dataset;
    if (!ds || !(ds.nFrames > 0)) return null;
    const fps = ds.fps || 30;
    const nFrames = ds.nFrames;
    const mode = this.state.depthMode || MODE_UNBINNED;
    const layer = new SubjectLayer(this.gl, { id: 'demo_echo', enableFusion: false, enableBeams: false });
    for (let i = 0; i < this._demoCams.length; i++) {
      const cam = this._demoCams[i];
      const cal = k4aCameraToSensorCalib(cam.rawCam, mode, i, ds);
      layer.setSensorCalib(i, cal, cam.xyTex[mode] || null);
    }
    let tAccum = timeOffsetSec;
    let speed = 1.0;
    let lastFi = -1;
    const captureMat = this._getActiveCaptureMat();
    return {
      setSpeed(s) {
        if (Number.isFinite(s)) speed = clamp(s, 0, 4);
      },
      update(dtSec, onFrame) {
        tAccum += dtSec * speed;
        const fi = ((Math.floor(tAccum * fps) % nFrames) + nFrames) % nFrames;
        if (fi === lastFi) return;
        lastFi = fi;
        for (let i = 0; i < ds.nCams; i++) {
          const nf = k4aFrameToNormalized(ds, mode, fi, i);
          if (nf) layer.setFrame(i, nf);
        }
        const sample = layer.sampleWorldPoints(14000, captureMat);
        if (sample && sample.count > 0 && typeof onFrame === 'function') {
          onFrame(
            {
              kind: 'xyz',
              sensorId: 0,
              positions: sample.positions,
              rgb: sample.rgb,
              count: sample.count,
            },
            null,
            { sensorId: 0 },
          );
        }
      },
      dispose() {
        layer.dispose();
      },
    };
  }

  _createLiveSnapshotEchoPlayer(snapshot, orbitRadius = 0.0) {
    if (!snapshot || !(snapshot.count > 0)) return null;
    const pos = snapshot.positions.slice();
    const rgb = snapshot.rgb ? snapshot.rgb.slice() : null;
    const count = snapshot.count;
    let tAccum = 0;
    let emitted = false;
    return {
      update(dtSec, onFrame) {
        tAccum += dtSec;
        if (!emitted && typeof onFrame === 'function') {
          emitted = true;
          onFrame(
            { kind: 'xyz', sensorId: 0, positions: pos, rgb, count, t: tAccum, orbitRadius },
            null,
            { sensorId: 0 },
          );
        }
      },
    };
  }

  addEcho(opts = {}) {
    if (this._disposed || !this._echoManager) return null;
    const idx = ++this._demoEchoCounter;
    const existing = this._echoManager.getCount();
    const offsets = [
      { x: -0.65, z: -0.35, mirror: false, style: 'hologram', dt: 0.45 },
      { x: 0.65, z: -0.35, mirror: true, style: 'marble', dt: 0.90 },
      { x: -0.45, z: 0.55, mirror: false, style: 'ghost', dt: 1.35 },
      { x: 0.45, z: 0.55, mirror: true, style: 'real', dt: 1.80 },
    ];
    const slot = offsets[existing % offsets.length];
    let player = opts.player || null;
    let name = opts.name || `Echo ${idx}`;
    if (!player) {
      if (this.state.source === 'demo' && this._dataset) {
        player = this._createDemoEchoPlayer(opts.timeOffsetSec ?? slot.dt);
        name = opts.name || `Demo Echo ${idx}`;
      } else {
        const snap = this.sampleActiveCloud(16000);
        if (!snap || snap.count === 0) return null;
        player = this._createLiveSnapshotEchoPlayer(snap);
        name = opts.name || `Live Echo ${idx}`;
      }
    }
    if (!player) return null;
    return this._echoManager.addEcho({
      id: opts.id || `echo-${idx}`,
      name,
      player,
      speed: opts.speed ?? this.state.echoSpeed ?? 1.0,
      opacity: opts.opacity ?? this.state.echoOpacity ?? 0.78,
      style: opts.style ?? slot.style,
      offsetX: opts.offsetX ?? slot.x,
      offsetZ: opts.offsetZ ?? slot.z,
      mirror: opts.mirror ?? slot.mirror,
    });
  }

  clearEchoes() {
    if (!this._echoManager) return;
    const list = this._echoManager.getEchoes();
    for (let i = 0; i < list.length; i++) {
      const p = list[i].player;
      if (p && typeof p.dispose === 'function') p.dispose();
    }
    this._echoManager.clear();
    this._activeEchoBatches = [];
  }

  getEchoCount() {
    return this._echoManager ? this._echoManager.getCount() : 0;
  }

  forkParallelPaths(opts = {}) {
    if (this._disposed || !this._parallelPaths) return 0;
    const sample = this.sampleActiveCloud(24000);
    if (!sample || !(sample.count > 0)) return 0;
    const tMs = nowMs();
    const isDemo = this.state.source === 'demo';
    const captureMat = this._getActiveCaptureMat();
    let skeleton = null;
    if (!isDemo && this._liveFusedSkel && tMs - this._liveFusedSkel.t < SKELETON_STALE_MS) {
      skeleton = this._liveFusedSkel.joints;
    }
    const count = this._parallelPaths.forkFromCapture({
      positions: sample.positions,
      rgb: sample.rgb,
      count: sample.count,
      centroid: this._lastSubjectCentroid,
      skeleton,
      branches: opts.branches || null,
      cloneCount: opts.cloneCount ?? this.state.parallelCloneCount ?? 2,
      blendStyle: opts.blendStyle ?? this.state.parallelCloneStyle ?? 'hologram',
      loop: opts.loop !== false,
      lifetimeSec: opts.lifetimeSec ?? 6.0,
    });
    return count;
  }

  clearParallelPaths() {
    if (this._parallelPaths) this._parallelPaths.clear();
  }

  getParallelPathCount() {
    return this._parallelPaths ? this._parallelPaths.getActiveCount() : 0;
  }

  clearTimeTrails() {
    if (this._timeTrails) this._timeTrails.clear();
  }

  // -------------------------------------------------------------------------
  // 3DGS rigged human avatar
  // -------------------------------------------------------------------------

  _shouldDrawAvatar() {
    const s = this.state;
    return Boolean(
      s.showSubject &&
      (s.avatarMode === 'hybrid' || s.avatarMode === 'avatar') &&
      this._avatarRenderer &&
      this._avatarRenderer.hasAvatar()
    );
  }

  _flushAvatarPose() {
    if (!this._avatarPoseDirty || !this._avatarRenderer || !this._avatarRenderer.hasAvatar()) return;
    this._avatarPoseDirty = false;
    this._avatarRenderer.setPose(this._avatarPose);
  }

  _syncAvatarPoseForSource({ force = false } = {}) {
    if (this.state.source === 'demo') {
      const frames = this._demoAvatarSkeletons;
      let joints = null;
      if (Array.isArray(frames) && frames.length > 0) {
        const fi = ((this.state.frameIndex % frames.length) + frames.length) % frames.length;
        const entry = frames[fi];
        if (entry && typeof entry === 'object') {
          joints = (entry.joints && typeof entry.joints === 'object') ? entry.joints : entry;
        }
      }
      this._avatarPose = joints;
      this._avatarPoseDirty = true;
    } else {
      if (this._avatarPose === null && this._liveFusedSkel && this._liveFusedSkel.joints) {
        this._avatarPose = this._liveFusedSkel.joints;
      }
      this._avatarPoseDirty = true;
    }
    if (force) this._flushAvatarPose();
  }

  loadAvatar(parsedCpg1, info = {}) {
    if (this._disposed) return false;
    if (!parsedCpg1 || !(parsedCpg1.count > 0)) {
      this.clearAvatar();
      return false;
    }
    const meta = (parsedCpg1.meta && typeof parsedCpg1.meta === 'object') ? parsedCpg1.meta : {};
    const extra = (info && typeof info === 'object') ? info : {};
    let ok = false;
    if (this._avatarRenderer && this._isGlReady()) {
      ok = Boolean(this._avatarRenderer.loadAvatar(parsedCpg1));
    } else if (this._contextLost) {
      ok = true;
    }
    if (!ok) {
      this._avatarData = null;
      this._avatarInfo = null;
      return false;
    }
    this._avatarData = parsedCpg1;
    const count = (this._avatarRenderer && this._avatarRenderer.hasAvatar())
      ? this._avatarRenderer.getCount()
      : (parsedCpg1.count | 0);
    const id = String(extra.id ?? meta.id ?? '');
    this._avatarInfo = {
      id,
      name: String(extra.name ?? meta.name ?? id),
      tier: String(extra.tier ?? meta.tier ?? 'high'),
      backend: String(extra.backend ?? meta.backend ?? ''),
      source: String(extra.source ?? this.state.source),
      count,
      numBones: parsedCpg1.numBones | 0,
      meta,
    };
    this._syncAvatarPoseForSource({ force: true });
    return true;
  }

  clearAvatar() {
    this._avatarData = null;
    this._avatarInfo = null;
    this._avatarPoseDirty = false;
    if (this._avatarRenderer) this._avatarRenderer.clear();
  }

  setAvatarPose(joints) {
    if (this._disposed) return;
    // Match pushLiveFrame(): hold the frozen live pose during Time Freeze so
    // Hybrid Fill and Avatar Only stay locked to the frozen point cloud.
    if (this.state && this.state.source === 'live' && this.state.timeFreeze && this._avatarPose !== null) {
      return;
    }
    this._avatarPose = (joints && typeof joints === 'object') ? joints : null;
    this._avatarPoseDirty = true;
    if (this._shouldDrawAvatar()) {
      this._flushAvatarPose();
    }
  }

  setDemoAvatarSkeletons(docOrFrames) {
    if (this._disposed) return;
    if (Array.isArray(docOrFrames)) {
      this._demoAvatarSkeletons = docOrFrames;
    } else if (docOrFrames && Array.isArray(docOrFrames.frames)) {
      this._demoAvatarSkeletons = docOrFrames.frames;
    } else {
      this._demoAvatarSkeletons = null;
    }
    if (this.state.source === 'demo') {
      this._syncAvatarPoseForSource({ force: this._shouldDrawAvatar() });
    }
  }

  getAvatarInfo() {
    if (!this._avatarInfo) return null;
    return {
      ...this._avatarInfo,
      loaded: Boolean(this._avatarRenderer && this._avatarRenderer.hasAvatar()),
      stats: this._avatarRenderer ? this._avatarRenderer.getStats() : null,
    };
  }

  getDebugInfo() {
    const allEngineProgs = EXPECTED_PROGRAM_NAMES.every(
      (k) => Boolean(this._programs[k] && this._programs[k].prog),
    );
    const shadersCompiled = Boolean(
      this.gl &&
      !this._contextLost &&
      allEngineProgs &&
      this._overlays &&
      this._shaderErrors.length === 0,
    );
    return {
      glRenderer: this._renderer,
      hasFloatFbo: this._isFloatFboSupported(),
      msaaSamples: this._msaa,
      activeSource: this.state.source,
      sensorCount: this._getActiveCams().length,
      shadersCompiled,
      hdrMode: this._hdrMode,
      shaderErrors: this._shaderErrors.slice(),
      avatar: this.getAvatarInfo(),
    };
  }

  // -------------------------------------------------------------------------
  // Pointer, wheel, keyboard, resize, and context-loss handling
  // -------------------------------------------------------------------------

  _panByPixels(dx, dy) {
    const aspect = this._cssW / Math.max(this._cssH, 1);
    const fovY = computeFovYRad(aspect);
    const scale = (2 * this._camGoal.dist * Math.tan(fovY * 0.5)) / Math.max(this._cssH, 1);
    const ce = Math.cos(this._camGoal.el);
    const se = Math.sin(this._camGoal.el);
    const sa = Math.sin(this._camGoal.az);
    const ca = Math.cos(this._camGoal.az);
    const right = [ca, 0, -sa];
    const up = [-se * sa, ce, -se * ca];
    const minY = this._isLiveUncalibrated() ? -3.0 : 0.02;
    this._camGoal.target[0] = clamp(this._camGoal.target[0] - (right[0] * dx - up[0] * dy) * scale, -8, 8);
    this._camGoal.target[1] = clamp(this._camGoal.target[1] - (right[1] * dx - up[1] * dy) * scale, minY, 5.0);
    this._camGoal.target[2] = clamp(this._camGoal.target[2] - (right[2] * dx - up[2] * dy) * scale, -8, 8);
  }

  _clampGoalElevation() {
    const uncal = this._isLiveUncalibrated();
    const floorLimit = uncal ? -3.0 : 0.05;
    const minAngle = uncal ? -1.35 : -0.35;
    const minSin = (floorLimit - this._camGoal.target[1]) / Math.max(this._camGoal.dist, 0.16);
    const minEl = Math.max(minAngle, Math.asin(clamp(minSin, -0.95, 0.95)));
    this._camGoal.el = clamp(this._camGoal.el, minEl, 1.49);
  }

  _updatePointerNdc(e) {
    if (!e || typeof this.canvas.getBoundingClientRect !== 'function') return;
    const rect = this.canvas.getBoundingClientRect();
    if (rect.width > 0 && rect.height > 0) {
      this._pointerNdc[0] = clamp(((e.clientX - rect.left) / rect.width) * 2 - 1, -1, 1);
      this._pointerNdc[1] = clamp(1 - ((e.clientY - rect.top) / rect.height) * 2, -1, 1);
    }
  }

  _bindEvents() {
    const c = this.canvas;
    if (typeof c.addEventListener !== 'function') return;

    this._onPointerDown = (e) => {
      this._updatePointerNdc(e);
      if (e.pointerType === 'mouse' && e.button > 2) return;
      if (typeof document !== 'undefined' && document.activeElement &&
          document.activeElement !== c && typeof document.activeElement.blur === 'function') {
        document.activeElement.blur();
      }
      if (e.pointerType === 'mouse') {
        // A mouse has only one active pointer; clear any stale entries so
        // missed pointerup/capture events can never lock out orbiting.
        this._pointers.clear();
        this._prevPinchDist = 0;
        this._prevPinchMid = null;
      }
      this._pointers.set(e.pointerId, {
        x: e.clientX,
        y: e.clientY,
        button: e.button,
        shift: e.shiftKey,
        type: e.pointerType || 'mouse',
      });
      try {
        if (typeof c.setPointerCapture === 'function') {
          c.setPointerCapture(e.pointerId);
        }
      } catch {
        // Ignore if synthetic pointer event cannot be captured.
      }
      if (this._pointers.size === 2) {
        const [a, b] = Array.from(this._pointers.values());
        this._prevPinchDist = Math.hypot(b.x - a.x, b.y - a.y);
        this._prevPinchMid = { x: (a.x + b.x) * 0.5, y: (a.y + b.y) * 0.5 };
      }
    };

    this._onPointerMove = (e) => {
      this._updatePointerNdc(e);
      if (e.pointerType === 'mouse' && typeof e.buttons === 'number' && e.buttons === 0) {
        if (this._pointers.has(e.pointerId)) {
          this._pointers.delete(e.pointerId);
          if (this._pointers.size < 2) {
            this._prevPinchDist = 0;
            this._prevPinchMid = null;
          }
        }
        return;
      }
      const prev = this._pointers.get(e.pointerId);
      if (!prev) return;
      if (e.pointerType === 'mouse' && this._pointers.size > 1) {
        this._pointers.clear();
        this._pointers.set(e.pointerId, prev);
        this._prevPinchDist = 0;
        this._prevPinchMid = null;
      }
      const dx = e.clientX - prev.x;
      const dy = e.clientY - prev.y;
      prev.x = e.clientX;
      prev.y = e.clientY;

      if (this._pointers.size === 1) {
        if (dx === 0 && dy === 0) return;
        this._setActivePreset(null);
        this._camTransitioning = false;
        const isPan = prev.button === 2 || prev.button === 1 || e.shiftKey || prev.shift;
        if (isPan) {
          this._panByPixels(dx, dy);
        } else {
          const rotSpeed = 0.0062;
          this._camGoal.az = wrapAngle(this._camGoal.az - dx * rotSpeed);
          this._camGoal.el = this._camGoal.el + dy * rotSpeed;
          this._clampGoalElevation();
        }
      } else if (this._pointers.size === 2) {
        const [a, b] = Array.from(this._pointers.values());
        const dist = Math.hypot(b.x - a.x, b.y - a.y);
        const mid = { x: (a.x + b.x) * 0.5, y: (a.y + b.y) * 0.5 };
        this._setActivePreset(null);
        this._camTransitioning = false;
        if (this._prevPinchDist > 4 && dist > 4) {
          const ratio = this._prevPinchDist / dist;
          this._camGoal.dist = clamp(this._camGoal.dist * ratio, 0.16, 24.0);
          this._clampGoalElevation();
        }
        if (this._prevPinchMid) {
          this._panByPixels(mid.x - this._prevPinchMid.x, mid.y - this._prevPinchMid.y);
        }
        this._prevPinchDist = dist;
        this._prevPinchMid = mid;
      }
    };

    const endPointer = (e) => {
      this._pointers.delete(e.pointerId);
      if (this._pointers.size < 2) {
        this._prevPinchDist = 0;
        this._prevPinchMid = null;
      }
    };
    this._onPointerUp = endPointer;
    this._onPointerCancel = endPointer;
    this._onLostCapture = endPointer;

    this._onWheel = (e) => {
      if (typeof e.preventDefault === 'function') e.preventDefault();
      this._setActivePreset(null);
      this._camTransitioning = false;
      const delta = e.deltaMode === 1 ? e.deltaY * 16 : (e.deltaMode === 2 ? e.deltaY * 120 : e.deltaY);
      const factor = Math.exp(clamp(delta, -240, 240) * 0.0014);
      this._camGoal.dist = clamp(this._camGoal.dist * factor, 0.16, 24.0);
      this._clampGoalElevation();
    };

    this._onContextMenu = (e) => {
      if (typeof e.preventDefault === 'function') e.preventDefault();
    };

    this._onKeyDown = (e) => {
      if (e.defaultPrevented || e.ctrlKey || e.metaKey || e.altKey) return;
      const activeEl = typeof document !== 'undefined' ? document.activeElement : null;
      if (isInteractiveElement(e.target) || isInteractiveElement(activeEl)) return;
      if (e.code === 'KeyW' || e.code === 'KeyA' || e.code === 'KeyS' ||
          e.code === 'KeyD' || e.code === 'KeyQ' || e.code === 'KeyE') {
        this._keys.add(e.code);
      }
    };

    this._onKeyUp = (e) => {
      this._keys.delete(e.code);
    };

    this._onBlur = () => {
      this._keys.clear();
      this._pointers.clear();
      this._prevPinchDist = 0;
      this._prevPinchMid = null;
    };

    this._onResize = () => this.resize();

    this._onContextLost = (e) => {
      if (e && typeof e.preventDefault === 'function') e.preventDefault();
      this._contextLost = true;
      this._reportError('WebGL2 context was lost. Waiting to restore.');
    };

    this._onContextRestored = () => {
      if (this._disposed || !this.gl) return;
      this._contextLost = false;
      this._fbo = null;
      this._basaltTex = null;
      this._demoCams = [];
      this._demoCamsById.clear();
      this._demoCablesMesh = null;
      this._demoSyncedMode = '';
      this._demoSyncedKey = '';
      this._liveCablesMesh = null;

      // Snapshot CPU-side frames & particle options before recreating GPU subsystems.
      const savedLiveFrames = new Map();
      if (this._liveLayer) {
        for (const sid of this._liveSensors.keys()) {
          const fr = this._liveLayer.getLatestFrame(sid);
          if (fr) savedLiveFrames.set(sid, fr);
        }
      }
      const savedPbFrames = new Map();
      if (this._playbackLayer) {
        for (const sid of this._playbackLayer.getSensorIds()) {
          const fr = this._playbackLayer.getLatestFrame(sid);
          if (fr) savedPbFrames.set(sid, fr);
        }
      }
      const savedParticleOpts = {
        subject: this.getSubjectParticleOptions(),
        env: this.getEnvParticleOptions(),
      };

      // Clear stale GPU handles on live sensor records without deleting invalidated objects.
      for (const rec of this._liveSensors.values()) {
        rec.housing = null;
        rec.tripod = null;
        rec.emissiveLens = null;
        rec.frustumLine = null;
        rec.frustumCone = null;
        rec.xyTex = null;
        rec.xyKey = null;
        rec.beam = null;
        rec.beamDirty = true;
      }

      if (this._avatarRenderer) {
        this._avatarRenderer.dispose();
        this._avatarRenderer = null;
      }
      if (this._gapFill) {
        this._gapFill.dispose();
        this._gapFill = null;
      }
      if (this._liveVolume) {
        this._liveVolume.dispose();
        this._liveVolume = null;
      }
      if (this._playbackVolume) {
        this._playbackVolume.dispose();
        this._playbackVolume = null;
      }
      disposeCachedRendererPrograms(this.gl);
      this._drainGlErrors();
      this._probeContextCaps();
      this._initPrograms();
      this._initStaticGeometry();
      this._initSubsystems(savedParticleOpts);
      if (this._xr) this._xr.gl = this.gl;
      this._buildFbos(this._width, this._height);

      if (this._dataset) {
        this._rebuildDemoGpu();
      }

      // Restore live sensors and latest frames.
      for (const rec of this._liveSorted) {
        if (rec.calib && rec.calib.xyTable) {
          rec.xyTex = uploadXyTableTexture(this.gl, rec.calib.xyTable);
          rec.xyKey = rec.calib.key || null;
        }
        this._liveLayer.setSensorStyle(rec.sensorId, rec.style, rec.slotIndex);
        this._liveLayer.setSensorVisible(rec.sensorId, rec.visible);
        if (rec.calib) {
          this._liveLayer.setSensorCalib(rec.sensorId, this._calibWithDisplayRig(rec), rec.xyTex);
        } else if (rec.displayRig) {
          this._liveLayer.setSensorRig(rec.sensorId, rec.displayRig);
        }
        const fr = savedLiveFrames.get(rec.sensorId);
        if (fr) this._liveLayer.setFrame(rec.sensorId, fr, null);
      }
      this._rebuildAllLiveRigs();
      this._syncGravityVectors();

      // Restore playback calibrations and latest frames.
      for (const [sid, cal] of this._playbackCalibs) {
        this._playbackLayer.setSensorStyle(sid, getSensorStyle(sid));
        this._playbackLayer.setSensorCalib(sid, cal);
      }
      for (const [sid, fr] of savedPbFrames) {
        this._playbackLayer.setFrame(sid, fr, null);
      }
      this._playbackHasFrames = savedPbFrames.size > 0;
      if (this._playbackHasFrames) {
        this._playbackParticlesNeedSeed = true;
        this._playbackParticlesDirty = true;
      }

      if (this._avatarData && this._avatarRenderer) {
        this._avatarRenderer.loadAvatar(this._avatarData);
        this._syncAvatarPoseForSource({ force: true });
      }

      const t = nowMs();
      if (this.state.source === 'demo') {
        this._syncDemoSkeleton();
      } else {
        this._replayFreshLiveSkeletons(t);
      }
      this._emitSensorsChange();
      this._emitStats(t, true);
    };

    c.addEventListener('pointerdown', this._onPointerDown);
    c.addEventListener('pointermove', this._onPointerMove);
    c.addEventListener('pointerup', this._onPointerUp);
    c.addEventListener('pointercancel', this._onPointerCancel);
    c.addEventListener('lostpointercapture', this._onLostCapture);
    c.addEventListener('wheel', this._onWheel, { passive: false });
    c.addEventListener('contextmenu', this._onContextMenu);
    c.addEventListener('webglcontextlost', this._onContextLost);
    c.addEventListener('webglcontextrestored', this._onContextRestored);

    if (typeof window !== 'undefined' && typeof window.addEventListener === 'function') {
      window.addEventListener('pointerup', this._onPointerUp);
      window.addEventListener('pointercancel', this._onPointerCancel);
      window.addEventListener('keydown', this._onKeyDown);
      window.addEventListener('keyup', this._onKeyUp);
      window.addEventListener('blur', this._onBlur);
      window.addEventListener('resize', this._onResize);
    }
    if (typeof document !== 'undefined' && typeof document.addEventListener === 'function') {
      document.addEventListener('visibilitychange', this._onBlur);
    }
    if (typeof ResizeObserver !== 'undefined') {
      try {
        this._resizeObserver = new ResizeObserver(() => this.resize());
        this._resizeObserver.observe(c);
      } catch {
        this._resizeObserver = null;
      }
    }
  }

  dispose() {
    if (this._disposed) return;
    this.stop();
    this._disposed = true;

    if (this._xr) {
      this._xr.dispose();
      this._xr = null;
    }

    const c = this.canvas;
    if (c && typeof c.removeEventListener === 'function' && this._onPointerDown) {
      c.removeEventListener('pointerdown', this._onPointerDown);
      c.removeEventListener('pointermove', this._onPointerMove);
      c.removeEventListener('pointerup', this._onPointerUp);
      c.removeEventListener('pointercancel', this._onPointerCancel);
      c.removeEventListener('lostpointercapture', this._onLostCapture);
      c.removeEventListener('wheel', this._onWheel);
      c.removeEventListener('contextmenu', this._onContextMenu);
      c.removeEventListener('webglcontextlost', this._onContextLost);
      c.removeEventListener('webglcontextrestored', this._onContextRestored);
    }

    if (typeof window !== 'undefined' && typeof window.removeEventListener === 'function' && this._onKeyDown) {
      window.removeEventListener('pointerup', this._onPointerUp);
      window.removeEventListener('pointercancel', this._onPointerCancel);
      window.removeEventListener('keydown', this._onKeyDown);
      window.removeEventListener('keyup', this._onKeyUp);
      window.removeEventListener('blur', this._onBlur);
      window.removeEventListener('resize', this._onResize);
    }
    if (typeof document !== 'undefined' && typeof document.removeEventListener === 'function' && this._onBlur) {
      document.removeEventListener('visibilitychange', this._onBlur);
    }
    if (this._resizeObserver) {
      this._resizeObserver.disconnect();
      this._resizeObserver = null;
    }

    const gl = this.gl;
    if (gl && !this._contextLost) {
      if (this._demoLayer) this._demoLayer.dispose();
      if (this._liveLayer) this._liveLayer.dispose();
      if (this._playbackLayer) this._playbackLayer.dispose();
      if (this._envLayer) this._envLayer.dispose();
      if (this._subjectParticles) this._subjectParticles.dispose();
      if (this._envParticles) this._envParticles.dispose();
      if (this._playbackParticles) this._playbackParticles.dispose();
      if (this._overlays) this._overlays.dispose();
      if (this._timeTrails) this._timeTrails.dispose();
      if (this._parallelPaths) this._parallelPaths.dispose();
      if (this._avatarRenderer) this._avatarRenderer.dispose();
      if (this._gapFill) this._gapFill.dispose();
      if (this._liveVolume) this._liveVolume.dispose();
      if (this._playbackVolume) this._playbackVolume.dispose();
      this.clearEchoes();
      this._destroyDemoGpu();
      this._destroyLiveGpu();
      this._destroyFbos();
      if (this._emptyVao) gl.deleteVertexArray(this._emptyVao);
      if (this._floorVao) gl.deleteVertexArray(this._floorVao);
      if (this._floorVbo) gl.deleteBuffer(this._floorVbo);
      if (this._basaltTex) gl.deleteTexture(this._basaltTex);
      if (this._rayEndVbo) gl.deleteBuffer(this._rayEndVbo);
      if (this._spriteVao) gl.deleteVertexArray(this._spriteVao);
      if (this._spriteVbo) gl.deleteBuffer(this._spriteVbo);
      for (const k of Object.keys(this._programs)) {
        const p = this._programs[k];
        if (p && p.prog) gl.deleteProgram(p.prog);
      }
      disposeCachedRendererPrograms(gl);
    } else if (gl) {
      if (this._avatarRenderer) this._avatarRenderer.dispose();
      if (this._gapFill) this._gapFill.dispose();
      if (this._liveVolume) this._liveVolume.dispose();
      if (this._playbackVolume) this._playbackVolume.dispose();
      disposeCachedRendererPrograms(gl);
    }

    this._demoLayer = null;
    this._liveLayer = null;
    this._playbackLayer = null;
    this._envLayer = null;
    this._subjectParticles = null;
    this._envParticles = null;
    this._playbackParticles = null;
    this._overlays = null;
    this._avatarRenderer = null;
    this._gapFill = null;
    this._liveVolume = null;
    this._playbackVolume = null;
    this._avatarData = null;
    this._avatarInfo = null;
    this._avatarPose = null;
    this._demoAvatarSkeletons = null;
    this._programs = {};
    this._liveSensors.clear();
    this._liveSorted = [];
    this._liveRigPoses.clear();
    this._playbackCalibs.clear();
    this._liveFusedSkel = null;
    this._liveRawSkels.clear();
    this._remoteXrTimes.clear();
    this._dataset = null;
    this.gl = null;
  }
}
