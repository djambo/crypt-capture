// Hands-free guided 3DGS avatar capture controller & A-pose matcher.
// Pure ES module (no DOM or WebGL dependencies) so it can be unit-tested in Node.
//
// Designed for real-world noisy/flickering multi-camera COCO skeletons:
//   - Smooths hip position before checking stillness (immune to 1-2 cm 30fps jitter)
//   - Caches recent wrists/joints for 500ms so single-frame confidence dips never reset
//   - Uses leaky progress integration with 450ms grace instead of hard-resetting to 0

import { clamp } from './math3d.js';

export const DEFAULT_MIN_CONF = 0.18;
export const DEFAULT_MAX_CENTER_DIST_M = 0.65;
export const DEFAULT_MIN_WRIST_LATERAL_M = 0.20;
export const DEFAULT_MAX_STILL_SPEED_MPS = 0.55;
export const DEFAULT_HOLD_TO_ARM_MS = 1000;
export const DEFAULT_HOLD_RECORD_MS = 2000;
export const DEFAULT_TURN_TIMEOUT_MS = 14000;
const JOINT_HOLD_TTL_MS = 500;
const MATCH_GRACE_MS = 450;

// Canonical relaxed A-pose joint coordinates in world Y-up metres (facing +Z, soles at y = 0).
const CANONICAL_APOSE = Object.freeze({
  0: [0.0, 1.63, 0.06],      // nose
  5: [0.19, 1.42, 0.0],      // left shoulder (+X when facing +Z)
  6: [-0.19, 1.42, 0.0],     // right shoulder
  7: [0.38, 1.22, 0.0],      // left elbow
  8: [-0.38, 1.22, 0.0],     // right elbow
  9: [0.54, 1.00, 0.02],     // left wrist
  10: [-0.54, 1.00, 0.02],   // right wrist
  11: [0.11, 0.94, 0.0],     // left hip
  12: [-0.11, 0.94, 0.0],    // right hip
  13: [0.13, 0.50, 0.0],     // left knee
  14: [-0.13, 0.50, 0.0],    // right knee
  15: [0.15, 0.06, 0.0],     // left ankle
  16: [-0.15, 0.06, 0.0],    // right ankle
});

/**
 * Build a Map<jointId, {x, y, z}> for the 3D ghost A-pose skeleton rotated around +Y
 * by `yawRad` (0 = facing +Z) and scaled vertically/uniformly by `scale`.
 */
export function buildTargetAPoseJoints(yawRad = 0, scale = 1.0) {
  const s = clamp(Number.isFinite(scale) ? scale : 1.0, 0.72, 1.28);
  const y = Number.isFinite(yawRad) ? yawRad : 0;
  const c = Math.cos(y);
  const sn = Math.sin(y);
  const out = new Map();
  for (const [k, p] of Object.entries(CANONICAL_APOSE)) {
    const x0 = p[0] * s;
    const y0 = p[1] * s;
    const z0 = p[2] * s;
    out.set(Number(k), {
      x: c * x0 + sn * z0,
      y: y0,
      z: -sn * x0 + c * z0,
    });
  }
  return out;
}

function readJoint(joints, jid, minConf) {
  if (!joints || typeof joints !== 'object') return null;
  const raw = joints[jid] ?? joints[String(jid)];
  if (!raw || raw.length < 3) return null;
  const x = Number(raw[0]);
  const y = Number(raw[1]);
  const z = Number(raw[2]);
  const conf = raw.length >= 4 ? Number(raw[3]) : 1.0;
  if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) return null;
  if (Number.isFinite(conf) && conf < minConf) return null;
  return [x, y, z, Number.isFinite(conf) ? conf : 1.0];
}

function wrapAngleDelta(a, b) {
  let d = a - b;
  while (d > Math.PI) d -= 2 * Math.PI;
  while (d < -Math.PI) d += 2 * Math.PI;
  return d;
}

/**
 * Evaluate whether a live fused COCO skeleton (7-joint minimal or 17-joint full)
 * matches an upright, centered, open A-pose.
 */
export function evaluateAPose(joints, opts = {}) {
  const minConf = opts.minConf ?? DEFAULT_MIN_CONF;
  const maxCenterDist = opts.maxCenterDist ?? DEFAULT_MAX_CENTER_DIST_M;
  const minWristLat = opts.minWristLateral ?? DEFAULT_MIN_WRIST_LATERAL_M;

  const ls = readJoint(joints, 5, minConf);
  const rs = readJoint(joints, 6, minConf);
  const lw = readJoint(joints, 9, minConf);
  const rw = readJoint(joints, 10, minConf);
  const lh = readJoint(joints, 11, minConf);
  const rh = readJoint(joints, 12, minConf);

  if (!ls || !rs || !lh || !rh) {
    return {
      ok: false,
      hasJoints: false,
      centered: false,
      upright: false,
      armsOpen: false,
      hipCenter: null,
      yaw: null,
      scale: 1.0,
      hint: 'Step into the center ring so cameras can see your body.',
    };
  }

  const hipX = 0.5 * (lh[0] + rh[0]);
  const hipY = 0.5 * (lh[1] + rh[1]);
  const hipZ = 0.5 * (lh[2] + rh[2]);
  const shX = 0.5 * (ls[0] + rs[0]);
  const shY = 0.5 * (ls[1] + rs[1]);
  const shZ = 0.5 * (ls[2] + rs[2]);

  // Torso forward direction from (L_shoulder - R_shoulder) x +Y = (-dz, 0, dx).
  const sdx = ls[0] - rs[0];
  const sdz = ls[2] - rs[2];
  const sLen = Math.hypot(sdx, sdz);
  const yaw = sLen > 0.08 ? Math.atan2(-sdz, sdx) : null;
  const scale = clamp(shY / 1.42, 0.72, 1.28);

  const centerDist = Math.hypot(hipX, hipZ);
  const centered = centerDist <= maxCenterDist;

  const torsoDy = shY - hipY;
  const torsoLat = Math.hypot(shX - hipX, shZ - hipZ);
  const upright = torsoDy >= 0.24 && torsoLat <= torsoDy * 0.55;

  let armsOpen = false;
  if (lw && rw) {
    const lLat = Math.hypot(lw[0] - shX, lw[2] - shZ);
    const rLat = Math.hypot(rw[0] - shX, rw[2] - shZ);
    const lBand = lw[1] >= hipY - 0.25 && lw[1] <= shY + 0.25;
    const rBand = rw[1] >= hipY - 0.25 && rw[1] <= shY + 0.25;
    const wristSpan = Math.hypot(lw[0] - rw[0], lw[2] - rw[2]);
    armsOpen = lLat >= minWristLat && rLat >= minWristLat && lBand && rBand && wristSpan >= 0.42;
  }

  let hint = '';
  if (!centered) {
    hint = 'Step into the center floor ring.';
  } else if (!upright) {
    hint = 'Stand upright inside the ring.';
  } else if (!lw || !rw || !armsOpen) {
    hint = 'Open your arms out into a relaxed A-pose.';
  } else {
    hint = 'A-pose matched — hold still...';
  }

  return {
    ok: centered && upright && armsOpen,
    hasJoints: true,
    centered,
    upright,
    armsOpen,
    hipCenter: [hipX, hipY, hipZ],
    yaw,
    scale,
    hint,
  };
}

/**
 * Hands-free guided avatar capture state machine.
 *
 * Stages:
 *   idle -> aligning -> recording_hold -> recording_turn -> stopping -> fitting -> idle
 */
export class AvatarCaptureGuide {
  constructor(opts = {}) {
    this._holdToArmMs = opts.holdToArmMs ?? DEFAULT_HOLD_TO_ARM_MS;
    this._holdRecordMs = opts.holdRecordMs ?? DEFAULT_HOLD_RECORD_MS;
    this._turnTimeoutMs = opts.turnTimeoutMs ?? DEFAULT_TURN_TIMEOUT_MS;
    this._maxStillSpeed = opts.maxStillSpeed ?? DEFAULT_MAX_STILL_SPEED_MPS;
    this._onStartRecord = typeof opts.onStartRecord === 'function' ? opts.onStartRecord : null;
    this._onStopRecord = typeof opts.onStopRecord === 'function' ? opts.onStopRecord : null;
    this._onStateChange = typeof opts.onStateChange === 'function' ? opts.onStateChange : null;

    this.stage = 'idle';
    this.sensorCount = 3;
    this.targetSweepRad = Math.PI;
    this.displayYaw = 0;
    this.scale = 1.0;
    this.progress = 0;
    this.matched = false;
    this.hint = '';
    this.takeName = '';

    this._jointCache = new Map();     // jid -> { pt, t }
    this._hipHistory = [];            // [{ t, x, z }] rolling 350ms window
    this._lastUpdateMs = 0;
    this._holdAccumMs = 0;
    this._lastOkMs = 0;
    this._recHoldStartMs = 0;
    this._turnStartMs = 0;
    this._lastYaw = null;
    this._cumYawRad = 0;
  }

  isActive() {
    return this.stage !== 'idle';
  }

  isWaitingForSavedTake() {
    return this.stage === 'stopping';
  }

  start({ sensorCount = 3, takeName = '' } = {}) {
    this.sensorCount = Math.max(1, Number(sensorCount) || 1);
    // With >=3 inward cameras (~120 deg apart), a stationary A-pose already
    // covers 360 deg with zero skeleton-yaw drift; fewer cameras sweep 360 deg.
    this.targetSweepRad = this.sensorCount >= 3 ? 0 : 2 * Math.PI;
    this.takeName = takeName || `avatar-guided-${new Date().toISOString().replace(/[:.]/g, '-').slice(11, 19)}`;
    this.stage = 'aligning';
    this.displayYaw = 0;
    this.scale = 1.0;
    this.progress = 0;
    this.matched = false;
    this.hint = 'Step into the center ring and hold an A-pose.';
    this._jointCache.clear();
    this._hipHistory = [];
    this._lastUpdateMs = 0;
    this._holdAccumMs = 0;
    this._lastOkMs = 0;
    this._recHoldStartMs = 0;
    this._turnStartMs = 0;
    this._lastYaw = null;
    this._cumYawRad = 0;
    this._emit();
  }

  cancel() {
    const wasRecording = this.stage === 'recording_hold' || this.stage === 'recording_turn';
    this.stage = 'idle';
    this.progress = 0;
    this.matched = false;
    this.hint = '';
    this._emit();
    if (wasRecording && this._onStopRecord) {
      this._onStopRecord({ cancelled: true });
    }
  }

  markFitting() {
    if (this.stage === 'idle') return;
    this.stage = 'fitting';
    this.progress = 1;
    this.hint = 'Capture complete! Fitting 3DGS avatar...';
    this._emit();
  }

  finish() {
    if (this.stage === 'idle') return;
    this.stage = 'idle';
    this.progress = 0;
    this.matched = false;
    this.hint = '';
    this._emit();
  }

  _mergeJointCache(joints, nowMs) {
    const merged = {};
    if (joints && typeof joints === 'object') {
      for (const [k, raw] of Object.entries(joints)) {
        const jid = Number(k);
        if (!Number.isFinite(jid)) continue;
        const pt = readJoint(joints, jid, DEFAULT_MIN_CONF);
        if (pt) {
          this._jointCache.set(jid, { pt, t: nowMs });
        }
      }
    }
    for (const [jid, entry] of this._jointCache) {
      if (nowMs - entry.t <= JOINT_HOLD_TTL_MS) {
        merged[String(jid)] = entry.pt;
      } else {
        this._jointCache.delete(jid);
      }
    }
    return merged;
  }

  _updateHipSpeed(hipCenter, nowMs) {
    if (!hipCenter) return 0;
    this._hipHistory.push({ t: nowMs, x: hipCenter[0], z: hipCenter[2] });
    // Keep a 350ms rolling window so 30fps 1-2cm MoveNet jitter averages out.
    while (this._hipHistory.length > 2 && nowMs - this._hipHistory[0].t > 350) {
      this._hipHistory.shift();
    }
    const oldest = this._hipHistory[0];
    const dt = (nowMs - oldest.t) / 1000;
    if (dt < 0.15) return 0; // wait until we have a real baseline
    const dist = Math.hypot(hipCenter[0] - oldest.x, hipCenter[2] - oldest.z);
    return dist / dt;
  }

  /** Feed a live fused skeleton update (world space, metres). */
  update(joints, nowMs) {
    if (this.stage === 'idle' || this.stage === 'stopping' || this.stage === 'fitting') {
      return;
    }
    const dtMs = this._lastUpdateMs > 0 ? clamp(nowMs - this._lastUpdateMs, 0, 250) : 0;
    this._lastUpdateMs = nowMs;

    const merged = this._mergeJointCache(joints, nowMs);
    const ev = evaluateAPose(merged);
    if (ev.hasJoints) {
      this.scale = this.scale * 0.85 + ev.scale * 0.15;
    }

    const speed = this._updateHipSpeed(ev.hipCenter, nowMs);

    if (this.stage === 'aligning') {
      if (ev.yaw !== null && ev.centered) {
        const d = wrapAngleDelta(ev.yaw, this.displayYaw);
        this.displayYaw += d * 0.20;
      }
      const still = speed <= this._maxStillSpeed;
      if (ev.ok && still) {
        this.matched = true;
        this._lastOkMs = nowMs;
        this._holdAccumMs += dtMs;
        this.progress = clamp(this._holdAccumMs / this._holdToArmMs, 0, 1);
        const leftS = Math.max(0, (this._holdToArmMs - this._holdAccumMs) / 1000);
        this.hint = `A-pose locked — holding (${leftS.toFixed(1)}s)...`;
        if (this._holdAccumMs >= this._holdToArmMs) {
          this.stage = 'recording_hold';
          this._recHoldStartMs = nowMs;
          this._lastYaw = ev.yaw !== null ? ev.yaw : this.displayYaw;
          this._cumYawRad = 0;
          this.progress = 0;
          this.hint = 'Recording A-pose — stay still...';
          this._emit();
          if (this._onStartRecord) this._onStartRecord(this.takeName);
          return;
        }
      } else if (this._holdAccumMs > 0 && nowMs - this._lastOkMs <= MATCH_GRACE_MS) {
        // Brief flicker/jitter grace window: pause progress without resetting!
        this.matched = true;
        this.progress = clamp(this._holdAccumMs / this._holdToArmMs, 0, 1);
      } else {
        // Decay smoothly instead of jarring instant zeroing.
        this.matched = false;
        this._holdAccumMs = Math.max(0, this._holdAccumMs - dtMs * 1.5);
        this.progress = clamp(this._holdAccumMs / this._holdToArmMs, 0, 1);
        this.hint = ev.ok && !still ? 'Hold still in A-pose...' : ev.hint;
      }
      this._emit();
      return;
    }

    if (this.stage === 'recording_hold') {
      this.matched = ev.ok;
      const elapsed = nowMs - this._recHoldStartMs;
      this.progress = clamp(elapsed / this._holdRecordMs, 0, 1);
      if (ev.yaw !== null) this._lastYaw = ev.yaw;
      this.hint = ev.ok
        ? 'Recording A-pose — stay completely still...'
        : 'Keep arms open in A-pose!';
      if (elapsed >= this._holdRecordMs) {
        if (this.targetSweepRad <= 0) {
          this.stage = 'stopping';
          this.progress = 1;
          this.hint = 'Capture complete! Saving take...';
          this._emit();
          if (this._onStopRecord) this._onStopRecord({ cancelled: false });
          return;
        }
        this.stage = 'recording_turn';
        this._turnStartMs = nowMs;
        this._cumYawRad = 0;
        this.progress = 0;
        const deg = Math.round((this.targetSweepRad * 180) / Math.PI);
        this.hint = `Slowly turn ${deg}\u00b0 in place while holding A-pose...`;
      }
      this._emit();
      return;
    }

    if (this.stage === 'recording_turn') {
      this.matched = ev.ok;
      if (ev.yaw !== null) {
        if (this._lastYaw !== null) {
          const step = wrapAngleDelta(ev.yaw, this._lastYaw);
          if (Math.abs(step) < 0.85) {
            this._cumYawRad += step;
          }
        }
        this._lastYaw = ev.yaw;
        this.displayYaw = ev.yaw;
      }
      const swept = Math.abs(this._cumYawRad);
      const frac = clamp(swept / this.targetSweepRad, 0, 1);
      const turnElapsed = nowMs - this._turnStartMs;
      this.progress = frac;
      const degDone = Math.round((swept * 180) / Math.PI);
      const degGoal = Math.round((this.targetSweepRad * 180) / Math.PI);
      this.hint = ev.ok
        ? `Slowly turn in place (${degDone}\u00b0 / ${degGoal}\u00b0)...`
        : `Keep arms open in A-pose (${degDone}\u00b0 / ${degGoal}\u00b0)...`;

      if (frac >= 1.0 || turnElapsed >= this._turnTimeoutMs) {
        this.stage = 'stopping';
        this.progress = 1;
        this.hint = 'Capture complete! Saving take...';
        this._emit();
        if (this._onStopRecord) this._onStopRecord({ cancelled: false });
        return;
      }
      this._emit();
    }
  }

  /** Visual state consumed by `Overlays.setAvatarGuide(...)`. */
  getOverlayState() {
    if (this.stage === 'idle' || this.stage === 'stopping' || this.stage === 'fitting') {
      return null;
    }
    return {
      active: true,
      stage: this.stage,
      yaw: this.displayYaw,
      scale: this.scale,
      progress: this.progress,
      matched: this.matched,
      recording: this.stage === 'recording_hold' || this.stage === 'recording_turn',
    };
  }

  _emit() {
    if (this._onStateChange) {
      this._onStateChange({
        stage: this.stage,
        progress: this.progress,
        matched: this.matched,
        hint: this.hint,
        overlay: this.getOverlayState(),
      });
    }
  }
}
