// Smooth damped Out-of-Body and Perspective Inversion controller for desktop
// orbit and WebXR views in the Crypt WebGL2 engine.
//
// Modes:
//   - 'free':         normal orbit / room-scale XR (worldScale = 1.0)
//   - 'third_person': follows subject head/torso from behind and above
//   - 'dollhouse':    shrinks the room to a tabletop miniature (default 0.25x)
//   - 'echo_eyes':    places the viewer at a recorded echo's head pose looking
//                     back at the live body
//
// Coordinate system: Y-up meters. `update()` never mutates caller inputs.

import {
  clamp,
  m4TransformPoint,
  v3IsFinite,
  v3Norm,
} from './math3d.js';

export const PERSPECTIVE_MODES = Object.freeze([
  'free',
  'third_person',
  'dollhouse',
  'echo_eyes',
]);

export const DEFAULT_DOLLHOUSE_SCALE = 0.25;
export const MIN_DOLLHOUSE_SCALE = 0.08;
export const MAX_DOLLHOUSE_SCALE = 0.6;

const VALID_MODES = new Set(PERSPECTIVE_MODES);
const DEFAULT_EYE = Object.freeze([2.8, 1.9, 3.6]);
const DEFAULT_TARGET = Object.freeze([0.0, 0.9, 0.0]);
const DEFAULT_FORWARD = Object.freeze([0.0, 0.0, 1.0]);
const HEAD_IDS = [0, 1, 2, 3, 4];
const TORSO_IDS = [5, 6, 11, 12];

/** Frame-rate independent exponential damping factor in `[0, 1]`. */
export function dampFactor(dtSec, rate) {
  if (!Number.isFinite(dtSec) || dtSec <= 0) return 0;
  if (!Number.isFinite(rate) || rate <= 0) return 0;
  return clamp(1.0 - Math.exp(-dtSec * rate), 0, 1);
}

function readVec3(v, fallback) {
  if (!v) return [fallback[0], fallback[1], fallback[2]];
  if (Array.isArray(v) || ArrayBuffer.isView(v)) {
    if (v.length >= 3 && Number.isFinite(v[0]) && Number.isFinite(v[1]) && Number.isFinite(v[2])) {
      return [v[0], v[1], v[2]];
    }
    return [fallback[0], fallback[1], fallback[2]];
  }
  if (Number.isFinite(v.x) && Number.isFinite(v.y) && Number.isFinite(v.z)) {
    return [v.x, v.y, v.z];
  }
  return [fallback[0], fallback[1], fallback[2]];
}

function readOptionalVec3(v) {
  if (!v) return null;
  if (Array.isArray(v) || ArrayBuffer.isView(v)) {
    if (v.length >= 3 && Number.isFinite(v[0]) && Number.isFinite(v[1]) && Number.isFinite(v[2])) {
      return [v[0], v[1], v[2]];
    }
    return null;
  }
  if (Number.isFinite(v.x) && Number.isFinite(v.y) && Number.isFinite(v.z)) {
    return [v.x, v.y, v.z];
  }
  return null;
}

function normalizeHorizontalDir(v, fallback) {
  if (!v) return [fallback[0], 0, fallback[2]];
  const len = Math.hypot(v[0], v[2]);
  if (!Number.isFinite(len) || len <= 1e-6) {
    return [fallback[0], 0, fallback[2]];
  }
  return [v[0] / len, 0, v[2] / len];
}

function readJoint3(joints, id, minConf = 0.25) {
  if (!joints || typeof joints !== 'object') return null;
  const j = joints[id] ?? joints[String(id)];
  if (!j || j.length < 3) return null;
  const x = j[0];
  const y = j[1];
  const z = j[2];
  const conf = j.length >= 4 && Number.isFinite(j[3]) ? j[3] : 1.0;
  if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z) || conf < minConf) {
    return null;
  }
  return [x, y, z];
}

/**
 * Pure helper to extract a normalized `{ head, torso, position, forward }` pose
 * from COCO-17 skeleton joints (optionally transformed by `captureMat`).
 */
export function extractPoseFromSkeleton(joints, captureMat = null) {
  if (!joints || typeof joints !== 'object') return null;

  const xform = (p) => (captureMat ? m4TransformPoint(captureMat, p) : p);

  let hx = 0;
  let hy = 0;
  let hz = 0;
  let hn = 0;
  for (let i = 0; i < HEAD_IDS.length; i++) {
    const p = readJoint3(joints, HEAD_IDS[i]);
    if (p) {
      const wp = xform(p);
      hx += wp[0];
      hy += wp[1];
      hz += wp[2];
      hn++;
    }
  }

  let tx = 0;
  let ty = 0;
  let tz = 0;
  let tn = 0;
  for (let i = 0; i < TORSO_IDS.length; i++) {
    const p = readJoint3(joints, TORSO_IDS[i]);
    if (p) {
      const wp = xform(p);
      tx += wp[0];
      ty += wp[1];
      tz += wp[2];
      tn++;
    }
  }

  if (hn === 0 && tn === 0) return null;

  const head = hn > 0 ? [hx / hn, hy / hn, hz / hn] : [tx / tn, ty / tn + 0.35, tz / tn];
  const torso = tn > 0 ? [tx / tn, ty / tn, tz / tn] : [head[0], Math.max(0.2, head[1] - 0.35), head[2]];

  let forward = [0, 0, 1];
  const noseRaw = readJoint3(joints, 0);
  const lEarRaw = readJoint3(joints, 3);
  const rEarRaw = readJoint3(joints, 4);
  if (noseRaw && lEarRaw && rEarRaw) {
    const nose = xform(noseRaw);
    const lEar = xform(lEarRaw);
    const rEar = xform(rEarRaw);
    const dx = nose[0] - (lEar[0] + rEar[0]) * 0.5;
    const dz = nose[2] - (lEar[2] + rEar[2]) * 0.5;
    if (Math.hypot(dx, dz) > 0.015) {
      forward = v3Norm([dx, 0, dz], [0, 0, 1]);
    }
  } else {
    const lShRaw = readJoint3(joints, 5);
    const rShRaw = readJoint3(joints, 6);
    if (lShRaw && rShRaw) {
      const lSh = xform(lShRaw);
      const rSh = xform(rShRaw);
      const bx = rSh[0] - lSh[0];
      const bz = rSh[2] - lSh[2];
      if (Math.hypot(bx, bz) > 0.02) {
        forward = v3Norm([bz, 0, -bx], [0, 0, 1]);
      }
    }
  }

  return {
    head,
    torso,
    position: [head[0], head[1], head[2]],
    forward,
  };
}

function parsePose(rawPose) {
  if (!rawPose) return null;
  if (Array.isArray(rawPose) || ArrayBuffer.isView(rawPose)) {
    const p = readOptionalVec3(rawPose);
    return p ? { head: p, torso: p, position: p, forward: null } : null;
  }
  if (typeof rawPose !== 'object') return null;

  const head = readOptionalVec3(rawPose.head);
  const torso = readOptionalVec3(rawPose.torso);
  const pos = readOptionalVec3(rawPose.position || rawPose.pos || rawPose.centroid);
  const fwd = readOptionalVec3(rawPose.forward || rawPose.dir);

  const primary = head || pos || torso;
  if (!primary) return null;

  return {
    head: head || [primary[0], primary[1], primary[2]],
    torso: torso || [primary[0], Math.max(0.25, primary[1] - 0.25), primary[2]],
    position: [primary[0], primary[1], primary[2]],
    forward: fwd,
  };
}

export class PerspectiveController {
  constructor(opts = {}) {
    this._mode = VALID_MODES.has(opts.mode) ? opts.mode : 'free';
    this._dollhouseScale = clamp(
      Number.isFinite(opts.dollhouseScale) ? opts.dollhouseScale : DEFAULT_DOLLHOUSE_SCALE,
      MIN_DOLLHOUSE_SCALE,
      MAX_DOLLHOUSE_SCALE,
    );
    this._thirdPersonDistance = clamp(
      Number.isFinite(opts.thirdPersonDistance) ? opts.thirdPersonDistance : 2.35,
      0.8,
      6.0,
    );
    this._thirdPersonHeight = clamp(
      Number.isFinite(opts.thirdPersonHeight) ? opts.thirdPersonHeight : 0.65,
      0.0,
      3.0,
    );
    this._dollhouseDistance = clamp(
      Number.isFinite(opts.dollhouseDistance) ? opts.dollhouseDistance : 1.45,
      0.5,
      5.0,
    );
    this._dollhouseElevation = clamp(
      Number.isFinite(opts.dollhouseElevation) ? opts.dollhouseElevation : 1.05,
      0.3,
      3.5,
    );
    this._dampRate = clamp(
      Number.isFinite(opts.dampRate) ? opts.dampRate : 7.5,
      0.5,
      40.0,
    );
    this._poseDampRate = clamp(
      Number.isFinite(opts.poseDampRate) ? opts.poseDampRate : 9.0,
      0.5,
      40.0,
    );
    this._transitionDurationSec = clamp(
      Number.isFinite(opts.transitionDurationSec) ? opts.transitionDurationSec : 0.55,
      0.05,
      4.0,
    );
    this._echoEyeForwardOffset = Number.isFinite(opts.echoEyeForwardOffset)
      ? opts.echoEyeForwardOffset
      : 0.08;

    this._echoId = null;
    this._initialized = false;
    this._transition = 1.0;

    // Pre-allocated internal state vectors (never exposed directly).
    this._curEye = [DEFAULT_EYE[0], DEFAULT_EYE[1], DEFAULT_EYE[2]];
    this._curTarget = [DEFAULT_TARGET[0], DEFAULT_TARGET[1], DEFAULT_TARGET[2]];
    this._curWorldScale = this._mode === 'dollhouse' ? this._dollhouseScale : 1.0;

    this._hasSubjectSmooth = false;
    this._smoothSubjectHead = [0, 1.5, 0];
    this._smoothSubjectTorso = [0, 1.15, 0];
    this._smoothSubjectFwd = [DEFAULT_FORWARD[0], DEFAULT_FORWARD[1], DEFAULT_FORWARD[2]];
    this._lastRawSubjectXZ = null;

    this._hasEchoSmooth = false;
    this._smoothEchoPos = [0, 1.5, 1.5];
    this._smoothEchoFwd = [0, 0, -1];
  }

  setMode(mode, opts = {}) {
    if (!VALID_MODES.has(mode)) return false;
    const prevMode = this._mode;
    this._mode = mode;

    if (opts && typeof opts === 'object') {
      if (Number.isFinite(opts.dollhouseScale)) {
        this.setDollhouseScale(opts.dollhouseScale);
      }
      if (Number.isFinite(opts.thirdPersonDistance)) {
        this._thirdPersonDistance = clamp(opts.thirdPersonDistance, 0.8, 6.0);
      }
      if (Number.isFinite(opts.thirdPersonHeight)) {
        this._thirdPersonHeight = clamp(opts.thirdPersonHeight, 0.0, 3.0);
      }
      if (opts.echoId !== undefined) {
        this._echoId = opts.echoId === null ? null : String(opts.echoId);
      }
    }

    if (opts && opts.instant) {
      this._transition = 1.0;
      this._initialized = false;
    } else if (prevMode !== mode) {
      this._transition = 0.0;
    }
    return true;
  }

  getMode() {
    return this._mode;
  }

  getEchoId() {
    return this._echoId;
  }

  setDollhouseScale(s) {
    if (Number.isFinite(s)) {
      this._dollhouseScale = clamp(s, MIN_DOLLHOUSE_SCALE, MAX_DOLLHOUSE_SCALE);
    }
    return this._dollhouseScale;
  }

  getDollhouseScale() {
    return this._dollhouseScale;
  }

  reset() {
    this._mode = 'free';
    this._dollhouseScale = DEFAULT_DOLLHOUSE_SCALE;
    this._echoId = null;
    this._initialized = false;
    this._transition = 1.0;
    this._curWorldScale = 1.0;
    this._hasSubjectSmooth = false;
    this._lastRawSubjectXZ = null;
    this._hasEchoSmooth = false;
  }

  _updateSmoothedPoses(dt, subjectPose, echoPose) {
    const poseAlpha = this._initialized ? dampFactor(dt, this._poseDampRate) : 1.0;

    const sp = parsePose(subjectPose);
    if (sp) {
      // Infer forward from subject movement if explicit forward is missing.
      let rawFwd = sp.forward ? normalizeHorizontalDir(sp.forward, this._smoothSubjectFwd) : null;
      if (!rawFwd && this._lastRawSubjectXZ) {
        const dx = sp.position[0] - this._lastRawSubjectXZ[0];
        const dz = sp.position[2] - this._lastRawSubjectXZ[1];
        const moveDist = Math.hypot(dx, dz);
        if (moveDist > 0.01 && moveDist < 1.5) {
          rawFwd = [dx / moveDist, 0, dz / moveDist];
        }
      }
      this._lastRawSubjectXZ = [sp.position[0], sp.position[2]];

      if (!this._hasSubjectSmooth) {
        this._smoothSubjectHead[0] = sp.head[0];
        this._smoothSubjectHead[1] = sp.head[1];
        this._smoothSubjectHead[2] = sp.head[2];
        this._smoothSubjectTorso[0] = sp.torso[0];
        this._smoothSubjectTorso[1] = sp.torso[1];
        this._smoothSubjectTorso[2] = sp.torso[2];
        if (rawFwd) {
          this._smoothSubjectFwd[0] = rawFwd[0];
          this._smoothSubjectFwd[1] = 0;
          this._smoothSubjectFwd[2] = rawFwd[2];
        }
        this._hasSubjectSmooth = true;
      } else {
        this._smoothSubjectHead[0] += (sp.head[0] - this._smoothSubjectHead[0]) * poseAlpha;
        this._smoothSubjectHead[1] += (sp.head[1] - this._smoothSubjectHead[1]) * poseAlpha;
        this._smoothSubjectHead[2] += (sp.head[2] - this._smoothSubjectHead[2]) * poseAlpha;
        this._smoothSubjectTorso[0] += (sp.torso[0] - this._smoothSubjectTorso[0]) * poseAlpha;
        this._smoothSubjectTorso[1] += (sp.torso[1] - this._smoothSubjectTorso[1]) * poseAlpha;
        this._smoothSubjectTorso[2] += (sp.torso[2] - this._smoothSubjectTorso[2]) * poseAlpha;
        if (rawFwd) {
          const blended = normalizeHorizontalDir(
            [
              this._smoothSubjectFwd[0] + (rawFwd[0] - this._smoothSubjectFwd[0]) * poseAlpha,
              0,
              this._smoothSubjectFwd[2] + (rawFwd[2] - this._smoothSubjectFwd[2]) * poseAlpha,
            ],
            this._smoothSubjectFwd,
          );
          this._smoothSubjectFwd[0] = blended[0];
          this._smoothSubjectFwd[1] = 0;
          this._smoothSubjectFwd[2] = blended[2];
        }
      }
    }

    const ep = parsePose(echoPose);
    if (ep) {
      const rawEchoFwd = ep.forward
        ? v3Norm(ep.forward, this._smoothEchoFwd)
        : null;
      if (!this._hasEchoSmooth) {
        this._smoothEchoPos[0] = ep.head[0];
        this._smoothEchoPos[1] = ep.head[1];
        this._smoothEchoPos[2] = ep.head[2];
        if (rawEchoFwd) {
          this._smoothEchoFwd[0] = rawEchoFwd[0];
          this._smoothEchoFwd[1] = rawEchoFwd[1];
          this._smoothEchoFwd[2] = rawEchoFwd[2];
        }
        this._hasEchoSmooth = true;
      } else {
        this._smoothEchoPos[0] += (ep.head[0] - this._smoothEchoPos[0]) * poseAlpha;
        this._smoothEchoPos[1] += (ep.head[1] - this._smoothEchoPos[1]) * poseAlpha;
        this._smoothEchoPos[2] += (ep.head[2] - this._smoothEchoPos[2]) * poseAlpha;
        if (rawEchoFwd) {
          const nf = v3Norm(
            [
              this._smoothEchoFwd[0] + (rawEchoFwd[0] - this._smoothEchoFwd[0]) * poseAlpha,
              this._smoothEchoFwd[1] + (rawEchoFwd[1] - this._smoothEchoFwd[1]) * poseAlpha,
              this._smoothEchoFwd[2] + (rawEchoFwd[2] - this._smoothEchoFwd[2]) * poseAlpha,
            ],
            this._smoothEchoFwd,
          );
          this._smoothEchoFwd[0] = nf[0];
          this._smoothEchoFwd[1] = nf[1];
          this._smoothEchoFwd[2] = nf[2];
        }
      }
    }
  }

  /**
   * Step the perspective controller by `dtSec` seconds.
   * Returns `{ eye, target, worldScale, active, transition }` without mutating
   * any caller-provided inputs.
   */
  update(dtSec, { subjectPose = null, echoPose = null, baseCamera = null } = {}) {
    const dt = Number.isFinite(dtSec) && dtSec > 0 ? Math.min(dtSec, 0.25) : 0;

    const baseEye = readVec3(baseCamera && baseCamera.eye, DEFAULT_EYE);
    const baseTarget = readVec3(baseCamera && baseCamera.target, DEFAULT_TARGET);

    this._updateSmoothedPoses(dt, subjectPose, echoPose);

    let desiredEye;
    let desiredTarget;
    let desiredScale = 1.0;

    if (this._mode === 'free') {
      desiredEye = baseEye;
      desiredTarget = baseTarget;
      desiredScale = 1.0;
    } else if (this._mode === 'third_person') {
      const sh = this._hasSubjectSmooth ? this._smoothSubjectHead : [0, 1.45, 0];
      const st = this._hasSubjectSmooth ? this._smoothSubjectTorso : [0, 1.10, 0];
      const fwd = this._smoothSubjectFwd;

      desiredTarget = [
        sh[0] * 0.65 + st[0] * 0.35,
        sh[1] * 0.65 + st[1] * 0.35,
        sh[2] * 0.65 + st[2] * 0.35,
      ];
      desiredEye = [
        desiredTarget[0] - fwd[0] * this._thirdPersonDistance,
        Math.max(0.35, desiredTarget[1] + this._thirdPersonHeight),
        desiredTarget[2] - fwd[2] * this._thirdPersonDistance,
      ];
      desiredScale = 1.0;
    } else if (this._mode === 'dollhouse') {
      const scale = this._dollhouseScale;
      desiredScale = scale;
      // Tabletop miniature centered in front of the viewer, preserving base orbit azimuth.
      const center = this._hasSubjectSmooth
        ? [this._smoothSubjectTorso[0] * scale, 0.22 * scale / DEFAULT_DOLLHOUSE_SCALE, this._smoothSubjectTorso[2] * scale]
        : [0, 0.22, 0];

      const horiz = normalizeHorizontalDir(
        [baseEye[0] - baseTarget[0], 0, baseEye[2] - baseTarget[2]],
        [0, 0, 1],
      );
      desiredTarget = [center[0], clamp(center[1], 0.08, 0.6), center[2]];
      desiredEye = [
        desiredTarget[0] + horiz[0] * this._dollhouseDistance,
        desiredTarget[1] + this._dollhouseElevation,
        desiredTarget[2] + horiz[2] * this._dollhouseDistance,
      ];
    } else {
      // 'echo_eyes': view from the recorded echo's head looking back at the live body.
      const liveFocus = this._hasSubjectSmooth
        ? [
            this._smoothSubjectHead[0] * 0.7 + this._smoothSubjectTorso[0] * 0.3,
            this._smoothSubjectHead[1] * 0.7 + this._smoothSubjectTorso[1] * 0.3,
            this._smoothSubjectHead[2] * 0.7 + this._smoothSubjectTorso[2] * 0.3,
          ]
        : [baseTarget[0], baseTarget[1], baseTarget[2]];

      if (this._hasEchoSmooth) {
        const ep = this._smoothEchoPos;
        const dx = liveFocus[0] - ep[0];
        const dy = liveFocus[1] - ep[1];
        const dz = liveFocus[2] - ep[2];
        const dist = Math.hypot(dx, dy, dz);

        const lookDir = dist > 0.15
          ? [dx / dist, dy / dist, dz / dist]
          : v3Norm(this._smoothEchoFwd, [0, 0, -1]);

        desiredEye = [
          ep[0] + lookDir[0] * this._echoEyeForwardOffset,
          Math.max(0.25, ep[1] + lookDir[1] * this._echoEyeForwardOffset),
          ep[2] + lookDir[2] * this._echoEyeForwardOffset,
        ];
        desiredTarget = dist > 0.15
          ? liveFocus
          : [
              desiredEye[0] + lookDir[0] * 2.0,
              desiredEye[1] + lookDir[1] * 2.0,
              desiredEye[2] + lookDir[2] * 2.0,
            ];
      } else {
        // Fallback when no echo pose exists yet: look back at live body from in front of it.
        const fwd = this._smoothSubjectFwd;
        desiredTarget = liveFocus;
        desiredEye = [
          liveFocus[0] + fwd[0] * 2.1,
          Math.max(0.35, liveFocus[1] + 0.08),
          liveFocus[2] + fwd[2] * 2.1,
        ];
      }
      desiredScale = 1.0;
    }

    if (this._transition < 1.0 && dt > 0) {
      this._transition = clamp(this._transition + dt / this._transitionDurationSec, 0, 1);
    }

    if (!this._initialized || (this._mode === 'free' && this._transition >= 1.0)) {
      this._curEye[0] = desiredEye[0];
      this._curEye[1] = desiredEye[1];
      this._curEye[2] = desiredEye[2];
      this._curTarget[0] = desiredTarget[0];
      this._curTarget[1] = desiredTarget[1];
      this._curTarget[2] = desiredTarget[2];
      this._curWorldScale = desiredScale;
      this._initialized = true;
    } else if (dt > 0) {
      const alpha = dampFactor(dt, this._dampRate);
      this._curEye[0] += (desiredEye[0] - this._curEye[0]) * alpha;
      this._curEye[1] += (desiredEye[1] - this._curEye[1]) * alpha;
      this._curEye[2] += (desiredEye[2] - this._curEye[2]) * alpha;
      this._curTarget[0] += (desiredTarget[0] - this._curTarget[0]) * alpha;
      this._curTarget[1] += (desiredTarget[1] - this._curTarget[1]) * alpha;
      this._curTarget[2] += (desiredTarget[2] - this._curTarget[2]) * alpha;
      this._curWorldScale += (desiredScale - this._curWorldScale) * alpha;
    }

    // Defensive finite guard.
    if (!v3IsFinite(this._curEye)) {
      this._curEye[0] = DEFAULT_EYE[0];
      this._curEye[1] = DEFAULT_EYE[1];
      this._curEye[2] = DEFAULT_EYE[2];
    }
    if (!v3IsFinite(this._curTarget)) {
      this._curTarget[0] = DEFAULT_TARGET[0];
      this._curTarget[1] = DEFAULT_TARGET[1];
      this._curTarget[2] = DEFAULT_TARGET[2];
    }
    if (!Number.isFinite(this._curWorldScale) || this._curWorldScale <= 0) {
      this._curWorldScale = 1.0;
    }

    const active = this._mode !== 'free' || this._transition < 1.0;

    return {
      eye: [this._curEye[0], this._curEye[1], this._curEye[2]],
      target: [this._curTarget[0], this._curTarget[1], this._curTarget[2]],
      worldScale: this._curWorldScale,
      active,
      transition: this._transition,
    };
  }
}
