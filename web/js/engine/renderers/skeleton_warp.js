// Skeleton-driven 10-bone kinematic warp field for Stage 3 Fusion4D dynamic
// volumetric TSDF + canonical 4D color/geometry memory.
// Transforms live fused COCO-17 skeletons into world-space bone capsules and
// computes column-major rigid bone skinning matrices:
//   - fwdMats:      T_live * inv(T_canon)  (canonical atlas -> live world)
//   - invMats:      T_canon * inv(T_live)  (live world -> canonical atlas)
//   - stepBackMats: T_prev * inv(T_live)   (live frame t -> live frame t-1)
// Zero external dependencies and zero protocol/ imports.

import {
  BONE_HEAD,
  BONE_L_FOREARM,
  BONE_L_SHIN,
  BONE_L_THIGH,
  BONE_L_UPPER_ARM,
  BONE_R_FOREARM,
  BONE_R_SHIN,
  BONE_R_THIGH,
  BONE_R_UPPER_ARM,
  BONE_TORSO,
  DEFAULT_REST_JOINTS,
  NUM_BONES,
  buildBoneFrames,
  createPoseSmoother,
  hasTorsoAnchor,
  normalizeJoints,
} from '../avatar_rig.js';

export const WARP_NUM_BONES = NUM_BONES; // 10

// Anatomical capsule influence radii (metres) per bone for smooth non-pinching
// distance-weighted skinning in GLSL.
export const BONE_CAPSULE_RADII = Object.freeze([
  0.20, // 0: torso
  0.15, // 1: head
  0.10, // 2: l_upper_arm
  0.09, // 3: l_forearm
  0.10, // 4: r_upper_arm
  0.09, // 5: r_forearm
  0.13, // 6: l_thigh
  0.11, // 7: l_shin
  0.13, // 8: r_thigh
  0.11, // 9: r_shin
]);

// Centered upright canonical 4D volume bounding box (metres):
// +X = subject's anatomical left, +Y = up (feet ~ 0), +Z = facing forward.
export const CANON_BOX_MIN = Object.freeze([-0.92, -0.04, -0.52]);
export const CANON_BOX_MAX = Object.freeze([0.92, 1.96, 0.52]);

const MAX_STEP_JUMP_M = 0.40;
const IDENTITY_MAT4 = new Float32Array([
  1, 0, 0, 0,
  0, 1, 0, 0,
  0, 0, 1, 0,
  0, 0, 0, 1,
]);

function transformJointsToWorld(joints, captureMat) {
  const jmap = normalizeJoints(joints, 0.05);
  if (jmap.size === 0) return null;
  const out = {};
  const m = captureMat;
  const useM = Boolean(m && m.length >= 16);
  for (const [jid, entry] of jmap.entries()) {
    const x = entry.pos[0];
    const y = entry.pos[1];
    const z = entry.pos[2];
    if (useM) {
      const wx = m[0] * x + m[4] * y + m[8] * z + m[12];
      const wy = m[1] * x + m[5] * y + m[9] * z + m[13];
      const wz = m[2] * x + m[6] * y + m[10] * z + m[14];
      out[String(jid)] = [wx, wy, wz, entry.conf];
    } else {
      out[String(jid)] = [x, y, z, entry.conf];
    }
  }
  return out;
}

// Compute column-major rigid bone transform M = T_dst * inv(T_src)
// where each bone has row-major 3x3 orthonormal R and 3D origin o.
export function writeRigidBoneDelta(dstBone, srcBone, outMats, boneIdx) {
  const o = boneIdx * 16;
  if (!dstBone || !srcBone || !dstBone.R || !srcBone.R) {
    outMats.set(IDENTITY_MAT4, o);
    return;
  }
  const Rd = dstBone.R;
  const Rs = srcBone.R;
  const od = dstBone.origin;
  const os = srcBone.origin;

  // R_m = Rd * Rs^T (row-major)
  const r00 = Rd[0] * Rs[0] + Rd[1] * Rs[1] + Rd[2] * Rs[2];
  const r01 = Rd[0] * Rs[3] + Rd[1] * Rs[4] + Rd[2] * Rs[5];
  const r02 = Rd[0] * Rs[6] + Rd[1] * Rs[7] + Rd[2] * Rs[8];
  const r10 = Rd[3] * Rs[0] + Rd[4] * Rs[1] + Rd[5] * Rs[2];
  const r11 = Rd[3] * Rs[3] + Rd[4] * Rs[4] + Rd[5] * Rs[5];
  const r12 = Rd[3] * Rs[6] + Rd[4] * Rs[7] + Rd[5] * Rs[8];
  const r20 = Rd[6] * Rs[0] + Rd[7] * Rs[1] + Rd[8] * Rs[2];
  const r21 = Rd[6] * Rs[3] + Rd[7] * Rs[4] + Rd[8] * Rs[5];
  const r22 = Rd[6] * Rs[6] + Rd[7] * Rs[7] + Rd[8] * Rs[8];

  const tx = od[0] - (r00 * os[0] + r01 * os[1] + r02 * os[2]);
  const ty = od[1] - (r10 * os[0] + r11 * os[1] + r12 * os[2]);
  const tz = od[2] - (r20 * os[0] + r21 * os[1] + r22 * os[2]);

  // Write column-major mat4 for WebGL2 uniformMatrix4fv(..., false, ...)
  outMats[o + 0] = r00; outMats[o + 4] = r01; outMats[o + 8] = r02; outMats[o + 12] = tx;
  outMats[o + 1] = r10; outMats[o + 5] = r11; outMats[o + 9] = r12; outMats[o + 13] = ty;
  outMats[o + 2] = r20; outMats[o + 6] = r21; outMats[o + 10] = r22; outMats[o + 14] = tz;
  outMats[o + 3] = 0;   outMats[o + 7] = 0;   outMats[o + 11] = 0;   outMats[o + 15] = 1;
}

function packBoneCapsules(bones, outA, outB) {
  for (let i = 0; i < WARP_NUM_BONES; i++) {
    const b = bones && bones[i];
    const o = i * 4;
    if (b && b.origin && b.end) {
      outA[o + 0] = b.origin[0];
      outA[o + 1] = b.origin[1];
      outA[o + 2] = b.origin[2];
      outA[o + 3] = BONE_CAPSULE_RADII[i] || 0.12;
      outB[o + 0] = b.end[0];
      outB[o + 1] = b.end[1];
      outB[o + 2] = b.end[2];
      outB[o + 3] = 1.0;
    } else {
      outA[o + 0] = 0; outA[o + 1] = 0; outA[o + 2] = 0; outA[o + 3] = 0.12;
      outB[o + 0] = 0; outB[o + 1] = 0; outB[o + 2] = 0; outB[o + 3] = 0.0;
    }
  }
}

function boneLen(bone, fallback) {
  if (!bone || !bone.origin || !bone.end) return fallback;
  const dx = bone.end[0] - bone.origin[0];
  const dy = bone.end[1] - bone.origin[1];
  const dz = bone.end[2] - bone.origin[2];
  const l = Math.hypot(dx, dy, dz);
  return (Number.isFinite(l) && l > 0.05 && l < 0.85) ? l : fallback;
}

/**
 * Build a centered upright canonical A-pose matching the live subject's actual
 * measured segment proportions so canonical-to-live skinning has near-zero bone
 * stretching and fits cleanly inside CANON_BOX_MIN..CANON_BOX_MAX.
 */
export function buildMatchedCanonicalBones(firstLiveBones) {
  const defBones = buildBoneFrames(DEFAULT_REST_JOINTS, null);
  if (!firstLiveBones || firstLiveBones.length < WARP_NUM_BONES) {
    return defBones;
  }

  const defTorso = boneLen(defBones[BONE_TORSO], 0.48);
  const liveTorso = boneLen(firstLiveBones[BONE_TORSO], defTorso);
  const scale = Math.max(0.72, Math.min(1.28, liveTorso / Math.max(defTorso, 0.1)));

  const scaledJoints = {};
  for (const [k, v] of Object.entries(DEFAULT_REST_JOINTS)) {
    scaledJoints[k] = [v[0] * scale, v[1] * scale, v[2] * scale, 1.0];
  }

  // Match measured shoulder half-width and arm/head reach where observed.
  const lSh = firstLiveBones[BONE_L_UPPER_ARM]?.origin;
  const rSh = firstLiveBones[BONE_R_UPPER_ARM]?.origin;
  if (lSh && rSh) {
    const shHalf = Math.max(0.12, Math.min(0.26, 0.5 * Math.hypot(lSh[0] - rSh[0], lSh[1] - rSh[1], lSh[2] - rSh[2])));
    const shY = scaledJoints['5'][1];
    const uArm = 0.5 * (boneLen(firstLiveBones[BONE_L_UPPER_ARM], 0.28 * scale) + boneLen(firstLiveBones[BONE_R_UPPER_ARM], 0.28 * scale));
    const fArm = 0.5 * (boneLen(firstLiveBones[BONE_L_FOREARM], 0.25 * scale) + boneLen(firstLiveBones[BONE_R_FOREARM], 0.25 * scale));
    // Gentle 35-deg A-pose arm abduction keeps armpits cleanly open in canonical space.
    const sinA = 0.60;
    const cosA = 0.80;
    scaledJoints['5'] = [shHalf, shY, 0, 1];
    scaledJoints['6'] = [-shHalf, shY, 0, 1];
    scaledJoints['7'] = [shHalf + uArm * sinA, shY - uArm * cosA, 0, 1];
    scaledJoints['8'] = [-(shHalf + uArm * sinA), shY - uArm * cosA, 0, 1];
    scaledJoints['9'] = [shHalf + (uArm + fArm) * sinA, shY - (uArm + fArm) * cosA, 0.02, 1];
    scaledJoints['10'] = [-(shHalf + (uArm + fArm) * sinA), shY - (uArm + fArm) * cosA, 0.02, 1];
  }

  const headL = boneLen(firstLiveBones[BONE_HEAD], 0.20 * scale);
  const shY = scaledJoints['5'][1];
  scaledJoints['0'] = [0, shY + headL, 0.06 * scale, 1];

  return buildBoneFrames(scaledJoints, null);
}

export class SkeletonWarpTracker {
  constructor() {
    this._smoother = createPoseSmoother({
      enabled: true,
      minCutoffHz: 4.5,
      beta: 24.0,
      dCutoffHz: 2.0,
      snapDistM: 0.30,
    });
    this._canonBones = null;
    this._prevBones = null;
    this._currBones = null;
    this._cleanJoints = new Map();
    this._pendingSpike = new Map();
    this._velAnchorBones = null;
    this._velAnchorMs = 0;
    this._anchorSpeedMps = 0.0;
    this._lastUpdateMs = 0;

    this.canonBoneA = new Float32Array(WARP_NUM_BONES * 4);
    this.canonBoneB = new Float32Array(WARP_NUM_BONES * 4);
    this.liveBoneA = new Float32Array(WARP_NUM_BONES * 4);
    this.liveBoneB = new Float32Array(WARP_NUM_BONES * 4);
    this.fwdMats = new Float32Array(WARP_NUM_BONES * 16);
    this.invMats = new Float32Array(WARP_NUM_BONES * 16);
    this.stepBackMats = new Float32Array(WARP_NUM_BONES * 16);
    this.canonBoxMin = new Float32Array(CANON_BOX_MIN);
    this.canonBoxMax = new Float32Array(CANON_BOX_MAX);

    this.hasCanon = false;
    this.hasLivePose = false;
    this.hasStepWarp = false;
    this.poseJump = false;
    this.maxSpeedMps = 0.0;
    this.resetIdentities();
  }

  resetIdentities() {
    for (let i = 0; i < WARP_NUM_BONES; i++) {
      this.fwdMats.set(IDENTITY_MAT4, i * 16);
      this.invMats.set(IDENTITY_MAT4, i * 16);
      this.stepBackMats.set(IDENTITY_MAT4, i * 16);
    }
  }

  clear() {
    this._smoother.reset();
    this._canonBones = null;
    this._prevBones = null;
    this._currBones = null;
    this._cleanJoints.clear();
    this._pendingSpike.clear();
    this._velAnchorBones = null;
    this._velAnchorMs = 0;
    this._anchorSpeedMps = 0.0;
    this._lastUpdateMs = 0;
    this.hasCanon = false;
    this.hasLivePose = false;
    this.hasStepWarp = false;
    this.poseJump = false;
    this.maxSpeedMps = 0.0;
    this.canonBoneA.fill(0);
    this.canonBoneB.fill(0);
    this.liveBoneA.fill(0);
    this.liveBoneB.fill(0);
    this.resetIdentities();
  }

  /**
   * Update live 10-bone warp matrices from the current fused COCO-17 joints.
   * Safe to call every frame; returns `true` when valid live pose warp is active.
   */
  update(rawJoints, captureMat = null, nowMsVal = Date.now()) {
    this.poseJump = false;
    if (!rawJoints || !hasTorsoAnchor(rawJoints, 0.05)) {
      this.hasLivePose = false;
      this.hasStepWarp = false;
      return false;
    }

    const worldJoints = transformJointsToWorld(rawJoints, captureMat);
    if (!worldJoints || !hasTorsoAnchor(worldJoints, 0.05)) {
      this.hasLivePose = false;
      this.hasStepWarp = false;
      return false;
    }

    const dtSec = this._lastUpdateMs > 0 ? Math.max(0.004, (nowMsVal - this._lastUpdateMs) * 0.001) : 0;
    this._lastUpdateMs = nowMsVal;

    // 2-frame single-joint outlier spike rejection BEFORE One-Euro smoothing:
    // rejects isolated 30-95 cm single-frame camera-handoff joint teleports
    // without delaying genuine whole-body turns, playback seeks, or loop jumps.
    const despikedJoints = {};
    if (dtSec > 0 && dtSec <= 0.18 && this._cleanJoints.size > 0) {
      const spikeThresh = 0.22 + dtSec * 2.4;
      let jumpCount = 0;
      let torsoJumpCount = 0;
      const entries = Object.entries(worldJoints);
      for (let i = 0; i < entries.length; i++) {
        const [k, val] = entries[i];
        const prev = this._cleanJoints.get(k);
        if (!prev) continue;
        const d = Math.hypot(val[0] - prev[0], val[1] - prev[1], val[2] - prev[2]);
        if (d > spikeThresh) {
          jumpCount++;
          if (k === '5' || k === '6' || k === '11' || k === '12') torsoJumpCount++;
        }
      }
      const coherentWholeBodyJump = jumpCount >= 3 || torsoJumpCount >= 2;
      for (let i = 0; i < entries.length; i++) {
        const [k, val] = entries[i];
        const prev = this._cleanJoints.get(k);
        if (!prev || coherentWholeBodyJump) {
          this._cleanJoints.set(k, val);
          this._pendingSpike.delete(k);
          despikedJoints[k] = val;
          continue;
        }
        const d = Math.hypot(val[0] - prev[0], val[1] - prev[1], val[2] - prev[2]);
        if (d <= spikeThresh) {
          this._cleanJoints.set(k, val);
          this._pendingSpike.delete(k);
          despikedJoints[k] = val;
        } else {
          const pend = this._pendingSpike.get(k);
          if (pend && Math.hypot(val[0] - pend[0], val[1] - pend[1], val[2] - pend[2]) <= 0.24) {
            // Confirmed across 2 consecutive frames: genuine fast movement.
            this._cleanJoints.set(k, val);
            this._pendingSpike.delete(k);
            despikedJoints[k] = val;
          } else {
            // Hold previous clean joint for 1 frame until confirmed.
            this._pendingSpike.set(k, val);
            despikedJoints[k] = prev;
          }
        }
      }
    } else {
      this._cleanJoints.clear();
      this._pendingSpike.clear();
      for (const [k, val] of Object.entries(worldJoints)) {
        this._cleanJoints.set(k, val);
        despikedJoints[k] = val;
      }
    }

    const smoothJoints = this._smoother.update(despikedJoints, dtSec);

    if (!this._canonBones) {
      const seedLive = buildBoneFrames(smoothJoints, null);
      this._canonBones = buildMatchedCanonicalBones(seedLive);
      packBoneCapsules(this._canonBones, this.canonBoneA, this.canonBoneB);
      this.hasCanon = true;
    }

    const liveBones = buildBoneFrames(smoothJoints, this._canonBones);
    if (!liveBones || liveBones.length < WARP_NUM_BONES) {
      this.hasLivePose = false;
      this.hasStepWarp = false;
      return false;
    }

    let stepOk = false;
    let peakSpeed = 0.0;
    const secondHighestDisp = (bonesA, bonesB) => {
      let top1 = 0.0;
      let top2 = 0.0;
      for (let i = 0; i < WARP_NUM_BONES; i++) {
        const pb = bonesA[i];
        const cb = bonesB[i];
        if (!pb || !cb || !pb.origin || !cb.origin) continue;
        let d = Math.hypot(
          cb.origin[0] - pb.origin[0],
          cb.origin[1] - pb.origin[1],
          cb.origin[2] - pb.origin[2],
        );
        if (pb.end && cb.end) {
          const dEnd = Math.hypot(
            cb.end[0] - pb.end[0],
            cb.end[1] - pb.end[1],
            cb.end[2] - pb.end[2],
          );
          if (dEnd > d) d = dEnd;
        }
        if (d > top1) { top2 = top1; top1 = d; }
        else if (d > top2) { top2 = d; }
      }
      return top2;
    };

    if (this._currBones) {
      const oPrev = this._currBones[BONE_TORSO].origin;
      const oCurr = liveBones[BONE_TORSO].origin;
      const dist = Math.hypot(oCurr[0] - oPrev[0], oCurr[1] - oPrev[1], oCurr[2] - oPrev[2]);
      if (dist <= MAX_STEP_JUMP_M) {
        this._prevBones = this._currBones;
        stepOk = true;
        if (dtSec > 0 && dtSec <= 0.35) {
          const d2 = secondHighestDisp(this._currBones, liveBones);
          const safeDt = Math.max(dtSec, 0.033);
          peakSpeed = Math.min(6.0, d2 / safeDt);
        }
      } else {
        this.poseJump = true;
        this._prevBones = null;
        this._velAnchorBones = null;
        this._anchorSpeedMps = 0.0;
        peakSpeed = 2.0;
      }
    }
    if (!this._velAnchorBones) {
      this._velAnchorBones = liveBones;
      this._velAnchorMs = nowMsVal;
      this._anchorSpeedMps = 0.0;
    } else {
      const anchorDt = (nowMsVal - this._velAnchorMs) * 0.001;
      if (anchorDt >= 0.095) {
        if (anchorDt <= 0.60) {
          const dAnchor = secondHighestDisp(this._velAnchorBones, liveBones);
          this._anchorSpeedMps = Math.min(6.0, dAnchor / anchorDt);
        } else {
          this._anchorSpeedMps = 0.0;
        }
        this._velAnchorBones = liveBones;
        this._velAnchorMs = nowMsVal;
      }
    }
    this.maxSpeedMps = Math.max(peakSpeed, this._anchorSpeedMps);
    this._currBones = liveBones;

    packBoneCapsules(liveBones, this.liveBoneA, this.liveBoneB);
    for (let i = 0; i < WARP_NUM_BONES; i++) {
      writeRigidBoneDelta(liveBones[i], this._canonBones[i], this.fwdMats, i);
      writeRigidBoneDelta(this._canonBones[i], liveBones[i], this.invMats, i);
      if (stepOk && this._prevBones) {
        writeRigidBoneDelta(this._prevBones[i], liveBones[i], this.stepBackMats, i);
      } else {
        this.stepBackMats.set(IDENTITY_MAT4, i * 16);
      }
    }

    this.hasLivePose = true;
    this.hasStepWarp = stepOk;
    return true;
  }
}
