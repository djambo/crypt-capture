// Static frozen environment plate layer (points / per-sensor mesh).
// Stores each sensor's snapshot in p_cap alongside its immutable rigAtCapture,
// and re-registers drift-free via M_now * M_cap^-1 * P_cap when rig poses change.
// Reuses PointCloudRenderer and MeshCloudRenderer (and their shared per-gl shaders).

import {
  m4FromRtRowMajor,
  m4Identity,
  m4InvertRigid,
  m4Mul,
} from './math3d.js';
import { getSensorStyle } from './palette.js';
import {
  DEFAULT_RENDER_OPTIONS,
  IDENTITY_M4,
  cloneRigidPose,
  computeSensorTransforms,
  sameRigidPose,
  unprojectFrameToCap,
} from './renderers/frame_geom.js';
import {
  POINT_PASS_CORE,
  POINT_PASS_HALO,
  POINT_PASS_PARTICLES,
  PointCloudRenderer,
  drawPointPass,
} from './renderers/points.js';
import {
  MESH_PASS_OPAQUE,
  MeshCloudRenderer,
  drawMeshPass,
} from './renderers/mesh.js';

/** Compute rigid delta transform `M_now * M_cap^-1` (null pose = identity). */
export function computeRigDeltaMatrix(rigAtCapture, rigNow) {
  const mCap = (rigAtCapture && rigAtCapture.R)
    ? m4FromRtRowMajor(rigAtCapture.R, rigAtCapture.t || [0, 0, 0])
    : m4Identity();
  const mNow = (rigNow && rigNow.R)
    ? m4FromRtRowMajor(rigNow.R, rigNow.t || [0, 0, 0])
    : m4Identity();
  return m4Mul(mNow, m4InvertRigid(mCap));
}

/**
 * Pure re-registration: transform `count` p_cap points from `rigAtCapture` to `rigNow`
 * via `P_now = M_now * M_cap^-1 * P_cap`. Always returns a Float32Array of length `count * 3`.
 */
export function reregisterPoints(positions, count, rigAtCapture, rigNow, out = null) {
  const n = Math.max(0, count | 0);
  const floats = n * 3;
  const dst = (out && out.length >= floats) ? out : new Float32Array(floats);
  if (n === 0 || !positions) return dst.subarray(0, 0);

  if (sameRigidPose(rigAtCapture || null, rigNow || null)) {
    if (dst !== positions) dst.set(positions.subarray(0, floats));
    return dst.subarray(0, floats);
  }

  const m = computeRigDeltaMatrix(rigAtCapture, rigNow);
  const m0 = m[0], m1 = m[1], m2 = m[2];
  const m4 = m[4], m5 = m[5], m6 = m[6];
  const m8 = m[8], m9 = m[9], m10 = m[10];
  const m12 = m[12], m13 = m[13], m14 = m[14];

  for (let i = 0; i < n; i++) {
    const i3 = i * 3;
    const x = positions[i3];
    const y = positions[i3 + 1];
    const z = positions[i3 + 2];
    dst[i3] = m0 * x + m4 * y + m8 * z + m12;
    dst[i3 + 1] = m1 * x + m5 * y + m9 * z + m13;
    dst[i3 + 2] = m2 * x + m6 * y + m10 * z + m14;
  }
  return dst.subarray(0, floats);
}

function lookupRig(rigBySensor, sensorId) {
  if (!rigBySensor) return null;
  if (rigBySensor instanceof Map) {
    if (rigBySensor.has(sensorId)) return rigBySensor.get(sensorId) || null;
    const k = String(sensorId);
    return rigBySensor.has(k) ? (rigBySensor.get(k) || null) : null;
  }
  if (Object.prototype.hasOwnProperty.call(rigBySensor, sensorId)) {
    return rigBySensor[sensorId] || null;
  }
  const k = String(sensorId);
  if (Object.prototype.hasOwnProperty.call(rigBySensor, k)) {
    return rigBySensor[k] || null;
  }
  return null;
}

export class EnvironmentLayer {
  constructor(gl) {
    this.gl = gl;
    this._snapshots = [];
    this._meshMaxEdge = 0.08;
    this._meshSmoothing = 1;
    this._hasContent = false;
    this._hasMesh = false;
    this._pointCount = 0;
    this._merged = { positions: new Float32Array(0), rgb: null, count: 0 };
    this._seq = 0;
    this._disposed = false;
  }

  /**
   * Freeze per-sensor snapshots. Each entry: `{ sensorId, frame, calib, rigAtCapture }`.
   */
  setSnapshots(entries, { meshMaxEdge = 0.08, meshSmoothing = 1 } = {}) {
    if (this._disposed) return;
    this.clear();
    if (!Array.isArray(entries) || entries.length === 0) return;

    this._meshMaxEdge = meshMaxEdge > 0 ? meshMaxEdge : 0.08;
    this._meshSmoothing = meshSmoothing >= 0 ? meshSmoothing : 1;

    for (let i = 0; i < entries.length; i++) {
      const e = entries[i];
      if (!e || !e.frame || !(e.frame.count > 0)) continue;
      const sensorId = e.sensorId ?? e.frame.sensorId ?? i;
      const calib = e.calib || null;
      const rigCap = cloneRigidPose(
        e.rigAtCapture !== undefined ? e.rigAtCapture : (calib ? calib.rig || null : null)
      );

      const up = unprojectFrameToCap(e.frame, calib, {
        skipFlying: true,
        noiseScale: 0,
        includeGrid: true,
        copy: true,
        rigOverride: e.frame.kind === 'depth' ? rigCap : undefined,
      });
      if (up.count <= 0) continue;

      const snap = {
        sensorId,
        slotIndex: this._snapshots.length,
        style: getSensorStyle(sensorId),
        count: up.count,
        basePositions: up.positions,
        curPositions: up.positions.slice(),
        rgb: up.rgb,
        grid: up.grid,
        rigAtCapture: rigCap,
        rigNow: cloneRigidPose(rigCap),
        points: new PointCloudRenderer(this.gl),
        mesh: null,
        triCount: 0,
      };
      this._uploadSnapshot(snap);
      this._snapshots.push(snap);
    }

    this._rebuildMerged();
  }

  _uploadSnapshot(snap) {
    const key = ++this._seq;
    const synthFrame = {
      kind: 'xyz',
      magic: 'CPV1',
      sensorId: snap.sensorId,
      frameId: key,
      count: snap.count,
      positions: snap.curPositions,
      rgb: snap.rgb,
      gravity: null,
      grid: snap.grid,
      uv: null,
      texture: null,
      isDemo: false,
      frameKey: key,
    };
    snap.points.uploadFrame(synthFrame, key);
    if (snap.grid && snap.grid.width >= 2 && snap.grid.height >= 2) {
      if (!snap.mesh) snap.mesh = new MeshCloudRenderer(this.gl, { enableFusion: false });
      snap.triCount = snap.mesh.uploadFrame(synthFrame, null, {
        maxEdge: this._meshMaxEdge,
        smoothing: this._meshSmoothing,
        needBorder: false,
        allowTexture: false,
        syncKey: key,
        frameToken: key,
      });
    } else {
      snap.triCount = 0;
    }
  }

  _rebuildMerged() {
    let total = 0;
    let anyRgb = false;
    let anyMesh = false;
    for (let i = 0; i < this._snapshots.length; i++) {
      const s = this._snapshots[i];
      total += s.count;
      if (s.rgb) anyRgb = true;
      if (s.triCount > 0) anyMesh = true;
    }
    this._pointCount = total;
    this._hasContent = total > 0;
    this._hasMesh = anyMesh;

    if (total === 0) {
      this._merged = { positions: new Float32Array(0), rgb: null, count: 0 };
      return;
    }

    const positions = new Float32Array(total * 3);
    const rgb = anyRgb ? new Uint8Array(total * 3) : null;
    let off = 0;
    for (let i = 0; i < this._snapshots.length; i++) {
      const s = this._snapshots[i];
      const floats = s.count * 3;
      positions.set(s.curPositions.subarray(0, floats), off);
      if (rgb) {
        if (s.rgb) rgb.set(s.rgb.subarray(0, floats), off);
        else rgb.fill(255, off, off + floats);
      }
      off += floats;
    }
    this._merged = { positions, rgb, count: total };
  }

  /** Re-register every stored sensor snapshot via `M_now * M_cap^-1 * P_cap`. */
  updateRigPoses(rigBySensor) {
    if (this._disposed || this._snapshots.length === 0) return;
    let changed = false;
    for (let i = 0; i < this._snapshots.length; i++) {
      const s = this._snapshots[i];
      const nextRig = cloneRigidPose(lookupRig(rigBySensor, s.sensorId));
      if (sameRigidPose(s.rigNow, nextRig)) continue;
      s.rigNow = nextRig;
      reregisterPoints(s.basePositions, s.count, s.rigAtCapture, nextRig, s.curPositions);
      this._uploadSnapshot(s);
      changed = true;
    }
    if (changed) this._rebuildMerged();
  }

  clear() {
    for (let i = 0; i < this._snapshots.length; i++) {
      const s = this._snapshots[i];
      if (s.points) s.points.dispose();
      if (s.mesh) s.mesh.dispose();
    }
    this._snapshots = [];
    this._hasContent = false;
    this._hasMesh = false;
    this._pointCount = 0;
    this._merged = { positions: new Float32Array(0), rgb: null, count: 0 };
  }

  hasContent() {
    return this._hasContent;
  }

  hasMesh() {
    return this._hasMesh;
  }

  getPointCount() {
    return this._pointCount;
  }

  /** Return merged snapshot points in current `p_cap` space. */
  getPoints() {
    return this._merged;
  }

  _buildRenderOpts(opts) {
    return {
      ...DEFAULT_RENDER_OPTIONS,
      colorMode: opts.colorMode || 'rgb',
      pointSize: opts.pointSize ?? 1.0,
      cloudAsParticles: Boolean(opts.cloudAsParticles),
      shellSeparation: 0.0,
      beamIntensity: 0.0,
      assemble: 1.0,
      meshTextureEnabled: false,
      fusionEnabled: false,
      repellers: opts.repellers || [],
      repelRadius: opts.repelRadius ?? 0.18,
      repelStrength: opts.repelStrength ?? 0.0,
      depthMinM: opts.depthMinM ?? 0.8,
      depthMaxM: opts.depthMaxM ?? 3.5,
      worldMorph: opts.worldMorph || null,
    };
  }

  _collectItems(captureMat, useMesh) {
    const meshItems = [];
    const pointItems = [];
    for (let i = 0; i < this._snapshots.length; i++) {
      const s = this._snapshots[i];
      const calib = { rig: s.rigNow, extrinsic: null, depth: null, color: null };
      const transforms = computeSensorTransforms(calib, captureMat);
      if (useMesh && s.mesh && s.triCount > 0) {
        meshItems.push({
          renderer: s.mesh,
          sensorId: s.sensorId,
          slotIndex: s.slotIndex,
          calib,
          xyTex: null,
          transforms,
          style: s.style,
        });
      } else if (s.points && s.points.count > 0) {
        pointItems.push({
          renderer: s.points,
          sensorId: s.sensorId,
          slotIndex: s.slotIndex,
          calib,
          xyTex: null,
          transforms,
          style: s.style,
        });
      }
    }
    return { meshItems, pointItems };
  }

  renderOpaque(ctx, opts = {}) {
    if (this._disposed || !ctx || !this._hasContent || opts.visible === false) return;
    const useMesh = opts.renderMode === 'mesh' && this._hasMesh;
    const ro = this._buildRenderOpts(opts);
    const { meshItems, pointItems } = this._collectItems(ctx.captureMat || IDENTITY_M4, useMesh);
    if (meshItems.length > 0) {
      drawMeshPass(this.gl, meshItems, ctx, ro, MESH_PASS_OPAQUE, false);
    }
    if (pointItems.length > 0 && !ro.cloudAsParticles) {
      drawPointPass(this.gl, pointItems, ctx, ro, POINT_PASS_CORE, this._snapshots.length);
    }
  }

  renderTransparent(ctx, opts = {}) {
    if (this._disposed || !ctx || !this._hasContent || opts.visible === false) return;
    const useMesh = opts.renderMode === 'mesh' && this._hasMesh;
    const ro = this._buildRenderOpts(opts);
    const { pointItems } = this._collectItems(ctx.captureMat || IDENTITY_M4, useMesh);
    if (pointItems.length > 0) {
      const pass = ro.cloudAsParticles ? POINT_PASS_PARTICLES : POINT_PASS_HALO;
      drawPointPass(this.gl, pointItems, ctx, ro, pass, this._snapshots.length);
    }
  }

  dispose() {
    if (this._disposed) return;
    this.clear();
    this._disposed = true;
  }
}
