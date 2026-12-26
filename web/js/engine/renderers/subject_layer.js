// Unified, source-agnostic multi-sensor WebGL2 HDR SubjectLayer.
// Drives all 5 render modes (points, mesh + MeshFusion, splats, voxels, persist)
// over NormalizedFrame inputs (kind:'depth' CPV3/K4AS and kind:'xyz' CPV1/CPV2).
// Lazily allocates per-mode GPU buffers and shares compiled GLSL programs per gl context.

import { uploadXyTableTexture } from '../gl_utils.js';
import { composeGridToWorld, v3Norm } from '../math3d.js';
import { getSensorStyle } from '../palette.js';
import {
  DEFAULT_RENDER_OPTIONS,
  IDENTITY_M4,
  cloneRigidPose,
  computeGridToColor,
  computeSensorTransforms,
  disposeCachedRendererPrograms,
  getDepthClampMm,
  hasFrameGrid,
  nowMs,
  resolveSensorColorSrgbBytes,
  sameRigidPose,
  unprojectFrameToCap,
} from './frame_geom.js';
import {
  POINT_PASS_CORE,
  POINT_PASS_HALO,
  POINT_PASS_PARTICLES,
  POINT_PASS_REFLECTION,
  PointCloudRenderer,
  drawPointPass,
} from './points.js';
import {
  MESH_PASS_FUSION_BLEND,
  MESH_PASS_OPAQUE,
  MeshCloudRenderer,
  drawMeshPass,
} from './mesh.js';
import {
  SPLAT_PASS_BLEND,
  SPLAT_PASS_CORE,
  SplatCloudRenderer,
  drawSplatPass,
} from './splats.js';
import { VoxelRenderer, drawVoxelPass } from './voxels.js';
import { PersistCloudRenderer, drawPersistPass } from './persist.js';
import {
  DepthGpuState,
  drawGpuPointsPass,
  drawGpuMeshPass,
  drawGpuSplatsPass,
  scatterGpuDepthToParticleHome,
} from './depth_gpu.js';
import { OverlapColorCalibrator } from './color_harmonize.js';

export { DEFAULT_RENDER_OPTIONS, disposeCachedRendererPrograms };

const VALID_MODES = new Set(['points', 'mesh', 'splats', 'voxels', 'persist']);

const SRGB_TO_LIN_LUT = (() => {
  const lut = new Float32Array(256);
  for (let i = 0; i < 256; i++) {
    const c = i / 255;
    lut[i] = c <= 0.04045 ? (c / 12.92) : Math.pow((c + 0.055) / 1.055, 2.4);
  }
  return lut;
})();

const _rgbLumaScratch = new Float32Array(1024);
const _rgbRScratch = new Float32Array(1024);
const _rgbGScratch = new Float32Array(1024);
const _rgbBScratch = new Float32Array(1024);
let _bitmapLumaCanvas = null;
let _bitmapLumaCtx = null;

function estimateBitmapFgColorStats(bmp) {
  if (!bmp) return null;
  try {
    if (!_bitmapLumaCanvas) {
      if (typeof OffscreenCanvas === 'function') {
        _bitmapLumaCanvas = new OffscreenCanvas(32, 32);
      } else if (typeof document !== 'undefined' && typeof document.createElement === 'function') {
        _bitmapLumaCanvas = document.createElement('canvas');
        _bitmapLumaCanvas.width = 32;
        _bitmapLumaCanvas.height = 32;
      } else {
        return null;
      }
      _bitmapLumaCtx = _bitmapLumaCanvas.getContext('2d', { willReadFrequently: true });
    }
    if (!_bitmapLumaCtx) return null;
    _bitmapLumaCtx.clearRect(0, 0, 32, 32);
    _bitmapLumaCtx.drawImage(bmp, 0, 0, 32, 32);
    const data = _bitmapLumaCtx.getImageData(0, 0, 32, 32).data;
    // Detect CPV4 mean-gray masked background fill from the 4 corners so
    // background padding never biases foreground exposure/white-balance stats.
    const cIdx = [0, 31 * 4, 31 * 32 * 4, (32 * 32 - 1) * 4];
    let hasPadBg = false;
    let bgR = 0, bgG = 0, bgB = 0;
    for (let a = 0; a < 4 && !hasPadBg; a++) {
      const ia = cIdx[a];
      const ar = data[ia], ag = data[ia + 1], ab = data[ia + 2];
      let matches = 0;
      for (let b = 0; b < 4; b++) {
        const ib = cIdx[b];
        if (Math.abs(data[ib] - ar) + Math.abs(data[ib + 1] - ag) + Math.abs(data[ib + 2] - ab) <= 18) {
          matches++;
        }
      }
      if (matches >= 2) {
        hasPadBg = true;
        bgR = ar; bgG = ag; bgB = ab;
      }
    }
    let n = 0;
    for (let i = 0; i < data.length; i += 4) {
      const r = data[i];
      const g = data[i + 1];
      const b = data[i + 2];
      if (r <= 14 && g <= 14 && b <= 14) continue;
      if (hasPadBg && Math.abs(r - bgR) + Math.abs(g - bgG) + Math.abs(b - bgB) <= 24) continue;
      const lr = SRGB_TO_LIN_LUT[r];
      const lg = SRGB_TO_LIN_LUT[g];
      const lb = SRGB_TO_LIN_LUT[b];
      const y = 0.2126 * lr + 0.7152 * lg + 0.0722 * lb;
      if (y > 0.004 && y < 0.92) {
        _rgbLumaScratch[n] = y;
        _rgbRScratch[n] = lr;
        _rgbGScratch[n] = lg;
        _rgbBScratch[n] = lb;
        n++;
      }
    }
    if (n < 20) return null;
    const idx = Math.min(n - 1, Math.floor(n * 0.75));
    const ys = _rgbLumaScratch.subarray(0, n); ys.sort();
    const rs = _rgbRScratch.subarray(0, n); rs.sort();
    const gs = _rgbGScratch.subarray(0, n); gs.sort();
    const bs = _rgbBScratch.subarray(0, n); bs.sort();
    return { luma: ys[idx], rgb: [rs[idx], gs[idx], bs[idx]] };
  } catch {
    return null;
  }
}

function estimateSparseRgbColorStats(rgb) {
  if (!rgb || rgb.length < 60) return null;
  const count = Math.floor(rgb.length / 3);
  const step = Math.max(1, Math.floor(count / 512));
  let n = 0;
  for (let i = 0; i < count && n < 512; i += step) {
    const i3 = i * 3;
    const r = rgb[i3];
    const g = rgb[i3 + 1];
    const b = rgb[i3 + 2];
    if (r <= 14 && g <= 14 && b <= 14) continue;
    const lr = SRGB_TO_LIN_LUT[r];
    const lg = SRGB_TO_LIN_LUT[g];
    const lb = SRGB_TO_LIN_LUT[b];
    const y = 0.2126 * lr + 0.7152 * lg + 0.0722 * lb;
    if (y > 0.004 && y < 0.92) {
      _rgbLumaScratch[n] = y;
      _rgbRScratch[n] = lr;
      _rgbGScratch[n] = lg;
      _rgbBScratch[n] = lb;
      n++;
    }
  }
  if (n < 20) return null;
  const idx = Math.min(n - 1, Math.floor(n * 0.75));
  const ys = _rgbLumaScratch.subarray(0, n); ys.sort();
  const rs = _rgbRScratch.subarray(0, n); rs.sort();
  const gs = _rgbGScratch.subarray(0, n); gs.sort();
  const bs = _rgbBScratch.subarray(0, n); bs.sort();
  return { luma: ys[idx], rgb: [rs[idx], gs[idx], bs[idx]] };
}

let _sparseColorCanvas = null;
let _sparseColorCtx = null;

function readColorBitmapPixels(bmp) {
  if (!bmp) return null;
  const bw = bmp.width | 0;
  const bh = bmp.height | 0;
  if (bw <= 0 || bh <= 0) return null;
  try {
    if (!_sparseColorCanvas) {
      if (typeof OffscreenCanvas === 'function') {
        _sparseColorCanvas = new OffscreenCanvas(bw, bh);
      } else if (typeof document !== 'undefined' && typeof document.createElement === 'function') {
        _sparseColorCanvas = document.createElement('canvas');
      } else {
        return null;
      }
      _sparseColorCtx = _sparseColorCanvas.getContext('2d', { willReadFrequently: true });
    }
    if (!_sparseColorCtx) return null;
    if (_sparseColorCanvas.width !== bw || _sparseColorCanvas.height !== bh) {
      _sparseColorCanvas.width = bw;
      _sparseColorCanvas.height = bh;
    }
    _sparseColorCtx.drawImage(bmp, 0, 0, bw, bh);
    return { data: _sparseColorCtx.getImageData(0, 0, bw, bh).data, bw, bh };
  } catch {
    return null;
  }
}

function closeFrameColorBitmap(frame) {
  if (frame && frame.colorBitmap) {
    if (typeof frame.colorBitmap.close === 'function') {
      try { frame.colorBitmap.close(); } catch { /* ignore */ }
    }
    frame.colorBitmap = null;
  }
}

/** Lazily extract sparse (u,v,indices,depthMm[,rgb]) ONLY for CPU-only modes (voxels/persist) on CPV4. */
function ensureDepthGridSparseLocal(frame, { filterFlying = false } = {}) {
  if (!frame || !frame.depthGrid || (frame.u && frame.v && frame.depthMm)) return frame;
  const grid = frame.depthGrid;
  const gw = frame.gridW | 0;
  const gh = frame.gridH | 0;
  const total = gw * gh;
  const doFlyFilter = Boolean(filterFlying && total > 256 && gw >= 8 && gh >= 8);
  const keepMask = doFlyFilter ? new Uint8Array(total) : null;
  let valid = 0;
  if (doFlyFilter) {
    const jumpMm = 75;
    for (let y = 0; y < gh; y++) {
      const row = y * gw;
      for (let x = 0; x < gw; x++) {
        const idx = row + x;
        const d = grid[idx];
        if (d === 0) continue;
        let nb = 0;
        if (x > 0 && grid[idx - 1] !== 0 && Math.abs(grid[idx - 1] - d) <= jumpMm) nb++;
        if (x + 1 < gw && grid[idx + 1] !== 0 && Math.abs(grid[idx + 1] - d) <= jumpMm) nb++;
        if (y > 0 && grid[idx - gw] !== 0 && Math.abs(grid[idx - gw] - d) <= jumpMm) nb++;
        if (y + 1 < gh && grid[idx + gw] !== 0 && Math.abs(grid[idx + gw] - d) <= jumpMm) nb++;
        if (nb >= 2) {
          keepMask[idx] = 1;
          valid++;
        }
      }
    }
  } else {
    for (let i = 0; i < total; i++) {
      if (grid[i] !== 0) valid++;
    }
  }
  const u = new Uint16Array(valid);
  const v = new Uint16Array(valid);
  const indices = new Uint32Array(valid);
  const depthMm = new Uint16Array(valid);
  const bmpPx = (!frame.rgb && frame.colorBitmap && frame.colorCrop)
    ? readColorBitmapPixels(frame.colorBitmap)
    : null;
  const rgb = bmpPx ? new Uint8Array(valid * 3) : null;
  const cx0 = bmpPx ? (frame.colorCrop[0] | 0) : 0;
  const cy0 = bmpPx ? (frame.colorCrop[1] | 0) : 0;
  const cbw = bmpPx ? Math.max(1, frame.colorCrop[2] | 0) : 1;
  const cbh = bmpPx ? Math.max(1, frame.colorCrop[3] | 0) : 1;
  const sx = bmpPx ? bmpPx.bw / cbw : 1;
  const sy = bmpPx ? bmpPx.bh / cbh : 1;
  let k = 0;
  for (let y = 0; y < gh; y++) {
    const row = y * gw;
    for (let x = 0; x < gw; x++) {
      const idx = row + x;
      const d = grid[idx];
      if (d !== 0 && (!keepMask || keepMask[idx] === 1)) {
        u[k] = x;
        v[k] = y;
        indices[k] = idx;
        depthMm[k] = d;
        if (rgb) {
          let bx = Math.floor((x - cx0) * sx);
          let by = Math.floor((y - cy0) * sy);
          if (bx < 0) bx = 0; else if (bx >= bmpPx.bw) bx = bmpPx.bw - 1;
          if (by < 0) by = 0; else if (by >= bmpPx.bh) by = bmpPx.bh - 1;
          const s4 = (by * bmpPx.bw + bx) * 4;
          const k3 = k * 3;
          if (frame.colorIrGray) {
            const g = bmpPx.data[s4];
            rgb[k3] = g; rgb[k3 + 1] = g; rgb[k3 + 2] = g;
          } else {
            rgb[k3] = bmpPx.data[s4];
            rgb[k3 + 1] = bmpPx.data[s4 + 1];
            rgb[k3 + 2] = bmpPx.data[s4 + 2];
          }
        }
        k++;
      }
    }
  }
  frame.u = u;
  frame.v = v;
  frame.indices = indices;
  frame.depthMm = depthMm;
  if (rgb) frame.rgb = rgb;
  frame.count = valid;
  return frame;
}

function isReadyFrame(rec) {
  if (!rec || !rec.frame) return false;
  if (rec.frame.kind === 'depth') {
    return Boolean(rec.calib && rec.xyTex && rec.xyTex.tex);
  }
  return rec.frame.kind === 'xyz';
}

export class SubjectLayer {
  constructor(gl, { id = 'subject', enableFusion = true, enableBeams = false } = {}) {
    this.gl = gl;
    this.id = id;
    this.enableFusion = Boolean(enableFusion);
    this.enableBeams = Boolean(enableBeams);

    this._sensors = new Map();
    this._sortedIds = [];
    this._idsDirty = false;
    this._mergedVoxels = null;
    this._mergedVoxelKey = null;
    this._lastCaptureMat = IDENTITY_M4;
    this._lastMode = 'points';
    this._lastTexAllowed = true;
    this._activeMode = 'points';
    this._fallbackReason = null;
    this._decodeJpeg = null;
    this._dirtyVersion = 0;
    this._cachedPrep = null;
    this._cachedPrepSig = '';
    this._cachedPrepCap = new Float32Array(16);
    this._colorCalib = new OverlapColorCalibrator();
    this._disposed = false;
  }

  setJpegDecoder(fn) {
    this._decodeJpeg = typeof fn === 'function' ? fn : null;
    for (const rec of this._sensors.values()) {
      if (rec.mesh) rec.mesh.setJpegDecoder(this._decodeJpeg);
    }
  }

  _invalidatePrepCache() {
    this._dirtyVersion++;
    this._cachedPrep = null;
    this._cachedPrepSig = '';
  }

  _buildPrepSignature(o) {
    const reqMode = VALID_MODES.has(o.renderMode) ? o.renderMode : 'points';
    const allowTex = o.meshTextureEnabled !== false && !o.irMode ? 1 : 0;
    const skipFly = o.flyingPixels === false ? 1 : 0;
    const ns = o.noiseScale ?? 1.0;
    const liveGap = o.liveGapFill ? (o.liveHoleFillRadius ?? 5) : -1;
    const expMatch = o.liveExposureMatch !== false ? 1 : 0;
    const liveKey = `${liveGap}|${expMatch}`;
    if (reqMode === 'mesh') {
      return `${this._dirtyVersion}|mesh|${allowTex}|${skipFly}|${ns}|${o.meshMaxEdge ?? 0.08}|${o.meshSmoothing ?? 1}|${o.fusionEnabled ? 1 : 0}|${liveKey}`;
    }
    if (reqMode === 'splats') {
      return `${this._dirtyVersion}|splats|${allowTex}|${skipFly}|${ns}|${o.splatMaxEdge ?? 0.08}|${liveKey}`;
    }
    if (reqMode === 'voxels') {
      return `${this._dirtyVersion}|voxels|${allowTex}|${skipFly}|${ns}|${o.voxelSize ?? 0.012}|${o.unprojection === 'pinhole' ? 1 : 0}|${o.shellSeparation ?? 0.0}`;
    }
    if (reqMode === 'persist') {
      return `${this._dirtyVersion}|persist|${allowTex}|${skipFly}|${ns}|${o.unprojection === 'pinhole' ? 1 : 0}|${o.persistFade ?? 2.5}`;
    }
    return `${this._dirtyVersion}|points|${allowTex}|${liveKey}`;
  }

  _sameCapMat(cap) {
    const c = this._cachedPrepCap;
    for (let i = 0; i < 16; i++) {
      if (c[i] !== cap[i]) return false;
    }
    return true;
  }

  _getPrepared(opts, captureMat) {
    const o = opts || DEFAULT_RENDER_OPTIONS;
    const cap = captureMat || IDENTITY_M4;
    const sig = this._buildPrepSignature(o);
    if (this._cachedPrep && this._cachedPrepSig === sig && this._sameCapMat(cap)) {
      return this._cachedPrep;
    }
    const prep = this._preparePass(o, cap);
    this._cachedPrep = prep;
    this._cachedPrepSig = sig;
    this._cachedPrepCap.set(cap);
    return prep;
  }

  _getOrCreate(sensorId) {
    let rec = this._sensors.get(sensorId);
    if (!rec) {
      const slotIndex = this._sensors.size;
      rec = {
        sensorId,
        slotIndex,
        visible: true,
        style: getSensorStyle(sensorId),
        styleVersion: 0,
        calib: null,
        calibVersion: 0,
        rigVersion: 0,
        g2c: null,
        xyTex: null,
        xyKey: null,
        xyTableRef: null,
        ownsXyTex: false,
        frame: null,
        frameSeq: 0,
        fgLuma: 0,
        fgRgb: null,
        awaitingCalib: false,
        points: null,
        mesh: null,
        splats: null,
        voxels: null,
        persist: null,
        depthGpu: null,
        unprojScratch: {},
      };
      this._sensors.set(sensorId, rec);
      this._idsDirty = true;
    }
    return rec;
  }

  _getSortedRecords() {
    if (this._idsDirty) {
      this._sortedIds = Array.from(this._sensors.keys()).sort((a, b) => Number(a) - Number(b));
      this._idsDirty = false;
    }
    const out = [];
    for (let i = 0; i < this._sortedIds.length; i++) {
      const rec = this._sensors.get(this._sortedIds[i]);
      if (rec) out.push(rec);
    }
    return out;
  }

  _releaseOwnedXyTex(rec) {
    if (rec.ownsXyTex && rec.xyTex && rec.xyTex.tex) {
      this.gl.deleteTexture(rec.xyTex.tex);
    }
    rec.xyTex = null;
    rec.xyKey = null;
    rec.xyTableRef = null;
    rec.ownsXyTex = false;
  }

  _disposeSensor(rec) {
    this._releaseOwnedXyTex(rec);
    if (rec.points) { rec.points.dispose(); rec.points = null; }
    if (rec.mesh) { rec.mesh.dispose(); rec.mesh = null; }
    if (rec.splats) { rec.splats.dispose(); rec.splats = null; }
    if (rec.voxels) { rec.voxels.dispose(); rec.voxels = null; }
    if (rec.persist) { rec.persist.dispose(); rec.persist = null; }
    if (rec.depthGpu) { rec.depthGpu.dispose(); rec.depthGpu = null; }
    closeFrameColorBitmap(rec.frame);
    rec.unprojScratch = null;
    rec.frame = null;
  }

  setSensorCalib(sensorId, calib, xyTexInfo = null) {
    if (this._disposed) return;
    const rec = this._getOrCreate(sensorId);
    const prevCalib = rec.calib;
    const prevRig = prevCalib ? prevCalib.rig || null : null;
    const prevExt = prevCalib ? prevCalib.extrinsic || null : null;
    const prevKey = prevCalib ? prevCalib.key || null : null;

    if (!calib) {
      rec.calib = null;
      rec.g2c = null;
      this._releaseOwnedXyTex(rec);
      rec.calibVersion++;
      if (prevRig) rec.rigVersion++;
      if (rec.frame && rec.frame.kind === 'depth') rec.awaitingCalib = true;
      this._invalidatePrepCache();
      return;
    }

    const nextRig = calib.rig !== undefined ? (calib.rig || null) : prevRig;
    const nextExt = calib.extrinsic || null;
    rec.calib = calib.rig === nextRig ? calib : { ...calib, rig: nextRig };
    rec.g2c = computeGridToColor(rec.calib);

    let xyChanged = false;
    if (xyTexInfo && xyTexInfo.tex) {
      if (rec.ownsXyTex && rec.xyTex && rec.xyTex.tex !== xyTexInfo.tex) {
        this.gl.deleteTexture(rec.xyTex.tex);
      }
      if (!rec.xyTex || rec.xyTex.tex !== xyTexInfo.tex ||
          rec.xyTex.width !== xyTexInfo.width || rec.xyTex.height !== xyTexInfo.height) {
        xyChanged = true;
      }
      rec.xyTex = xyTexInfo;
      rec.xyKey = calib.key || null;
      rec.xyTableRef = calib.xyTable || null;
      rec.ownsXyTex = false;
    } else if (calib.xyTable && calib.xyTable.xy && calib.xyTable.width > 0 && calib.xyTable.height > 0) {
      const key = calib.key || null;
      const sameKey = key !== null && rec.xyKey === key &&
        rec.xyTex && rec.xyTex.width === calib.xyTable.width && rec.xyTex.height === calib.xyTable.height;
      const sameRef = key === null && rec.xyTableRef === calib.xyTable && Boolean(rec.xyTex);
      if (!sameKey && !sameRef) {
        rec.xyTex = uploadXyTableTexture(
          this.gl,
          calib.xyTable,
          rec.ownsXyTex ? rec.xyTex : null
        );
        rec.xyKey = key;
        rec.xyTableRef = calib.xyTable;
        rec.ownsXyTex = true;
        xyChanged = true;
      }
    }

    if (!sameRigidPose(prevRig, nextRig)) rec.rigVersion++;
    if (xyChanged || prevKey !== (calib.key || null) || !sameRigidPose(prevExt, nextExt)) {
      rec.calibVersion++;
    }

    // Promote any stashed depth frame now that calibration + xyTable are ready.
    if (rec.awaitingCalib && isReadyFrame(rec)) {
      rec.awaitingCalib = false;
      rec.frameSeq++;
    }
    this._invalidatePrepCache();
  }

  setSensorRig(sensorId, rig) {
    if (this._disposed) return;
    const rec = this._getOrCreate(sensorId);
    const nextRig = cloneRigidPose(rig);
    const prevRig = rec.calib ? rec.calib.rig || null : null;
    if (sameRigidPose(prevRig, nextRig)) return;
    if (rec.calib) {
      rec.calib = { ...rec.calib, rig: nextRig };
    } else {
      rec.calib = {
        sensorId,
        key: '',
        depth: null,
        extrinsic: null,
        rig: nextRig,
        color: null,
      };
    }
    rec.rigVersion++;
    this._invalidatePrepCache();
  }

  setSensorVisible(sensorId, visible) {
    if (this._disposed) return;
    const rec = this._getOrCreate(sensorId);
    const next = Boolean(visible);
    if (rec.visible !== next) {
      rec.visible = next;
      this._invalidatePrepCache();
    }
  }

  setSensorStyle(sensorId, style, slotIndex = undefined) {
    if (this._disposed) return;
    const rec = this._getOrCreate(sensorId);
    if (slotIndex !== undefined && slotIndex !== null && Number.isFinite(slotIndex)) {
      rec.slotIndex = slotIndex;
    }
    rec.style = style || getSensorStyle(rec.slotIndex);
    rec.styleVersion++;
    this._invalidatePrepCache();
  }

  setFrame(sensorId, frame, calib = null) {
    if (this._disposed) return;
    const rec = this._getOrCreate(sensorId);
    if (calib) {
      this.setSensorCalib(sensorId, calib);
    }

    if (!frame) {
      closeFrameColorBitmap(rec.frame);
      rec.frame = null;
      rec.awaitingCalib = false;
      rec.frameSeq++;
      if (rec.points) rec.points.clear();
      if (rec.mesh) rec.mesh.clear();
      if (rec.splats) rec.splats.clear();
      if (rec.voxels) rec.voxels.clear();
      if (rec.persist) rec.persist.clear();
      this._invalidatePrepCache();
      return;
    }

    const prev = rec.frame;
    const sameKey = prev &&
      frame.frameKey !== undefined && frame.frameKey !== null &&
      prev.frameKey === frame.frameKey &&
      prev.kind === frame.kind &&
      prev.count === frame.count &&
      !rec.awaitingCalib &&
      !(frame !== prev && frame.texture && !prev.texture);
    if (sameKey) return;

    if (prev && prev !== frame) {
      closeFrameColorBitmap(prev);
    }
    rec.frame = frame;
    rec.awaitingCalib = frame.kind === 'depth' && !(rec.calib && rec.xyTex && rec.xyTex.tex);
    rec.frameSeq++;
    if (!frame.colorIrGray) {
      let measured = (Number.isFinite(frame.fgLuma) && frame.fgLuma > 0.004) ? frame.fgLuma : 0;
      let measuredRgb = (Array.isArray(frame.fgRgb) && frame.fgRgb.length === 3) ? frame.fgRgb : null;
      if (measured <= 0 && (rec.fgLuma <= 0 || (rec.frameSeq % 8) === 0)) {
        const stats = frame.colorBitmap
          ? estimateBitmapFgColorStats(frame.colorBitmap)
          : (frame.rgb ? estimateSparseRgbColorStats(frame.rgb) : null);
        if (stats && stats.luma > 0.004) {
          measured = stats.luma;
          measuredRgb = stats.rgb;
        }
      }
      if (measured > 0.004) {
        rec.fgLuma = rec.fgLuma > 0 ? (rec.fgLuma * 0.88 + measured * 0.12) : measured;
      }
      if (measuredRgb && measuredRgb[0] > 0.002 && measuredRgb[1] > 0.002 && measuredRgb[2] > 0.002) {
        if (!rec.fgRgb) {
          rec.fgRgb = [measuredRgb[0], measuredRgb[1], measuredRgb[2]];
        } else {
          rec.fgRgb[0] = rec.fgRgb[0] * 0.88 + measuredRgb[0] * 0.12;
          rec.fgRgb[1] = rec.fgRgb[1] * 0.88 + measuredRgb[1] * 0.12;
          rec.fgRgb[2] = rec.fgRgb[2] * 0.88 + measuredRgb[2] * 0.12;
        }
      }
    }
    this._invalidatePrepCache();

    if (!(frame.count > 0)) {
      if (rec.points) rec.points.clear();
      if (rec.mesh) {
        rec.mesh.count = 0;
        rec.mesh.indexCount = 0;
        rec.mesh.triCount = 0;
        rec.mesh._syncKey = null;
      }
      if (rec.splats) rec.splats.clear();
      if (rec.voxels) rec.voxels.clear();
      if (rec.persist) rec.persist.clearHome();
      if (rec.depthGpu) rec.depthGpu.clear();
      return;
    }
  }

  removeSensor(sensorId) {
    const rec = this._sensors.get(sensorId);
    if (!rec) return;
    this._disposeSensor(rec);
    this._sensors.delete(sensorId);
    this._idsDirty = true;
    this._mergedVoxelKey = null;
    this._invalidatePrepCache();
  }

  /** Clear all frames and GPU buffers while keeping sensor calibrations, styles, and visibility. */
  clearFrames() {
    for (const rec of this._sensors.values()) {
      closeFrameColorBitmap(rec.frame);
      rec.frame = null;
      rec.awaitingCalib = false;
      rec.frameSeq++;
      if (rec.points) rec.points.clear();
      if (rec.mesh) rec.mesh.clear();
      if (rec.splats) rec.splats.clear();
      if (rec.voxels) rec.voxels.clear();
      if (rec.persist) rec.persist.clear();
      if (rec.depthGpu) rec.depthGpu.clear();
    }
    if (this._mergedVoxels) this._mergedVoxels.clear();
    if (this._colorCalib) this._colorCalib.clear();
    this._mergedVoxelKey = null;
    this._fallbackReason = null;
    this._invalidatePrepCache();
  }

  /** Remove all sensors and dispose their per-sensor GPU buffers and owned xy_table textures. */
  clear() {
    for (const rec of this._sensors.values()) {
      this._disposeSensor(rec);
    }
    this._sensors.clear();
    this._sortedIds = [];
    this._idsDirty = false;
    if (this._mergedVoxels) this._mergedVoxels.clear();
    if (this._colorCalib) this._colorCalib.clear();
    this._mergedVoxelKey = null;
    this._fallbackReason = null;
    this._invalidatePrepCache();
  }

  clearTextures() {
    for (const rec of this._sensors.values()) {
      if (rec.mesh) rec.mesh.clearTexture();
    }
  }

  _syncTexturePolicy(opts) {
    const allowTex = opts.meshTextureEnabled !== false && !opts.irMode;
    if (this._lastTexAllowed && !allowTex) {
      this.clearTextures();
    } else if (!this._lastTexAllowed && allowTex) {
      // Re-submit current frame's JPEG if textures were just re-enabled while paused.
      for (const rec of this._sensors.values()) {
        if (rec.mesh && rec.frame && rec.frame.texture && rec.frame.texture.data?.length) {
          rec.mesh.applyTexture(rec.frame.texture);
        }
      }
    }
    this._lastTexAllowed = allowTex;
    return allowTex;
  }

  _computeColorGains(recs, enabled) {
    const scalar = new Map();
    const rgb = new Map();
    if (!enabled) return { scalar, rgb };
    const valid = [];
    for (let i = 0; i < recs.length; i++) {
      const rec = recs[i];
      if (!rec.visible || !isReadyFrame(rec) || !(rec.frame.count > 0)) continue;
      if (rec.frame.colorIrGray) continue;
      if (rec.fgLuma > 0.005) valid.push(rec);
    }
    if (valid.length < 2) return { scalar, rgb };
    const lumas = valid.map((r) => r.fgLuma).sort((a, b) => a - b);
    const n = lumas.length;
    const med = (n & 1) ? lumas[n >> 1] : 0.5 * (lumas[(n >> 1) - 1] + lumas[n >> 1]);
    const p75 = lumas[Math.min(n - 1, Math.floor(n * 0.75))];
    // Median-anchored target keeps well-exposed cameras near 1.0 while taming a
    // single blown-out outlier camera instead of dragging the whole rig too bright.
    const target = Math.max(med * 1.06, Math.min(p75 * 0.98, med * 1.38));

    // Per-channel chromaticity white-balance harmonization across sensors.
    const chromaValid = valid.filter((r) => r.fgRgb && r.fgRgb.length === 3);
    let targetChroma = null;
    if (chromaValid.length >= 2) {
      const medCh = (c) => {
        const arr = chromaValid.map((r) => r.fgRgb[c] / Math.max(r.fgLuma, 0.005)).sort((a, b) => a - b);
        const m = arr.length;
        return (m & 1) ? arr[m >> 1] : 0.5 * (arr[(m >> 1) - 1] + arr[m >> 1]);
      };
      targetChroma = [medCh(0), medCh(1), medCh(2)];
    }

    for (let i = 0; i < valid.length; i++) {
      const rec = valid[i];
      const raw = target / Math.max(rec.fgLuma, 0.005);
      const sGain = Math.max(0.62, Math.min(1.35, raw));
      const vGain = Math.max(0.56, Math.min(1.65, raw));
      scalar.set(rec.sensorId, sGain);
      if (targetChroma && rec.fgRgb) {
        const gRgb = [vGain, vGain, vGain];
        for (let c = 0; c < 3; c++) {
          const ch = rec.fgRgb[c] / Math.max(rec.fgLuma, 0.005);
          const wb = Math.max(0.82, Math.min(1.22, targetChroma[c] / Math.max(ch, 0.05)));
          gRgb[c] = Math.max(0.52, Math.min(1.85, vGain * wb));
        }
        rgb.set(rec.sensorId, gRgb);
      } else {
        rgb.set(rec.sensorId, [vGain, vGain, vGain]);
      }
    }
    return { scalar, rgb };
  }

  _ensureDepthGpu(rec, opts) {
    if (!rec.depthGpu) rec.depthGpu = new DepthGpuState(this.gl);
    if (!rec.depthGpu.isSupported()) return null;
    const holeFillRadius = opts.holeFillRadius !== undefined
      ? Math.max(0, Math.min(6, opts.holeFillRadius))
      : (opts.liveGapFill ? Math.max(0, Math.min(6, opts.liveHoleFillRadius ?? 5)) : 0);
    const bilateralStrength = opts.bilateralStrength !== undefined
      ? opts.bilateralStrength
      : (opts.liveGapFill ? 0.55 : 0.0);
    const normalSmooth = opts.normalSmooth !== undefined
      ? opts.normalSmooth
      : (opts.liveGapFill ? 0.55 : 0.0);
    const liveGapKey = opts.liveGapFill ? (opts.liveHoleFillRadius ?? 5) : -1;
    const syncKey = `${rec.frameSeq}|${rec.calibVersion}|${opts.meshMaxEdge ?? 0.08}|${opts.meshSmoothing ?? 1}|${opts.unprojection || 'brown-conrady'}|lg${liveGapKey}`;
    const ok = rec.depthGpu.uploadFrame(rec.frame, rec.calib, rec.xyTex, {
      ...opts,
      holeFillRadius,
      bilateralStrength,
      normalSmooth,
      syncKey,
      keepColorBitmap: true,
    });
    return ok ? rec.depthGpu : null;
  }

  _ensurePoints(rec) {
    if (rec.frame && rec.frame.depthGrid && !rec.frame.u) {
      ensureDepthGridSparseLocal(rec.frame);
    }
    if (!rec.points) rec.points = new PointCloudRenderer(this.gl);
    rec.points.uploadFrame(rec.frame, rec.frameSeq);
    return rec.points;
  }

  _preparePass(opts, captureMat, { stepPersistDt = null } = {}) {
    const o = opts || DEFAULT_RENDER_OPTIONS;
    const reqMode = VALID_MODES.has(o.renderMode) ? o.renderMode : 'points';
    this._lastMode = reqMode;
    const allowTex = this._syncTexturePolicy(o);
    const cap = captureMat || IDENTITY_M4;
    this._lastCaptureMat = cap;

    const recs = this._getSortedRecords();
    const primaryItems = [];
    const gpuItems = [];
    const fallbackPointItems = [];
    let fallbackReason = null;
    let nonEmptyVisible = 0;

    const skipFlying = o.flyingPixels === false;
    const noiseScale = o.noiseScale ?? 1.0;
    const colorGains = this._computeColorGains(recs, o.liveExposureMatch !== false && !o.irMode);

    if (reqMode === 'points') {
      for (let i = 0; i < recs.length; i++) {
        const rec = recs[i];
        if (!rec.visible || !isReadyFrame(rec) || !(rec.frame.count > 0)) continue;
        nonEmptyVisible++;
        const transforms = computeSensorTransforms(rec.calib, cap);
        if (rec.frame.depthGrid) {
          const gpu = this._ensureDepthGpu(rec, o);
          if (gpu) {
            gpuItems.push({
              depthGpu: gpu,
              frame: rec.frame,
              frameSeq: rec.frameSeq,
              calibVersion: rec.calibVersion,
              rigVersion: rec.rigVersion,
              sensorId: rec.sensorId,
              slotIndex: rec.slotIndex,
              calib: rec.calib,
              xyTex: rec.xyTex,
              transforms,
              style: rec.style,
              g2c: rec.g2c,
              colorGain: colorGains.scalar.get(rec.sensorId) ?? 1.0,
              colorGainRgb: colorGains.rgb.get(rec.sensorId) || [1, 1, 1],
            });
            continue;
          }
        }
        const r = this._ensurePoints(rec);
        primaryItems.push({
          renderer: r,
          sensorId: rec.sensorId,
          slotIndex: rec.slotIndex,
          calib: rec.calib,
          xyTex: rec.xyTex,
          transforms,
          style: rec.style,
        });
      }
      this._activeMode = 'points';
      this._fallbackReason = null;
      return { mode: 'points', primaryItems, gpuItems, fallbackPointItems, fusionActive: false, sensorCount: recs.length };
    }

    if (reqMode === 'mesh') {
      const maxEdge = o.meshMaxEdge ?? 0.08;
      const smoothing = o.meshSmoothing ?? 1;
      let gridCandidates = 0;
      for (let i = 0; i < recs.length; i++) {
        const rec = recs[i];
        if (rec.visible && isReadyFrame(rec) && rec.frame.count > 0 && (rec.frame.depthGrid || hasFrameGrid(rec.frame))) {
          gridCandidates++;
        }
      }
      const wantFusion = this.enableFusion && Boolean(o.fusionEnabled) && gridCandidates >= 2;

      for (let i = 0; i < recs.length; i++) {
        const rec = recs[i];
        if (!rec.visible || !isReadyFrame(rec) || !(rec.frame.count > 0)) continue;
        nonEmptyVisible++;
        const transforms = computeSensorTransforms(rec.calib, cap);
        if (rec.frame.depthGrid) {
          const gpu = this._ensureDepthGpu(rec, o);
          if (gpu) {
            gpuItems.push({
              depthGpu: gpu,
              frame: rec.frame,
              frameSeq: rec.frameSeq,
              calibVersion: rec.calibVersion,
              rigVersion: rec.rigVersion,
              sensorId: rec.sensorId,
              slotIndex: rec.slotIndex,
              calib: rec.calib,
              xyTex: rec.xyTex,
              transforms,
              style: rec.style,
              g2c: rec.g2c,
              colorGain: colorGains.scalar.get(rec.sensorId) ?? 1.0,
              colorGainRgb: colorGains.rgb.get(rec.sensorId) || [1, 1, 1],
            });
            continue;
          }
          ensureDepthGridSparseLocal(rec.frame);
        }
        if (!hasFrameGrid(rec.frame)) {
          fallbackReason = fallbackReason || 'Mesh mode requires a depth grid; showing points.';
          fallbackPointItems.push({
            renderer: this._ensurePoints(rec),
            sensorId: rec.sensorId,
            slotIndex: rec.slotIndex,
            calib: rec.calib,
            xyTex: rec.xyTex,
            transforms,
            style: rec.style,
          });
          continue;
        }
        if (!rec.mesh) {
          rec.mesh = new MeshCloudRenderer(this.gl, {
            enableFusion: this.enableFusion,
            decodeJpeg: this._decodeJpeg,
          });
        }
        const nsKey = rec.frame.noiseDeltaMm ? noiseScale : 0;
        const syncKey = `${rec.frameSeq}|${rec.calibVersion}|${maxEdge}|${smoothing}|${skipFlying ? 1 : 0}|${nsKey}|${wantFusion ? 1 : 0}`;
        const tris = rec.mesh.uploadFrame(rec.frame, rec.calib, {
          maxEdge,
          smoothing,
          skipFlying,
          noiseScale,
          needBorder: wantFusion,
          allowTexture: allowTex,
          syncKey,
          frameToken: rec.frameSeq,
        });
        if (tris <= 0 && rec.frame.count >= 3) {
          fallbackReason = fallbackReason || 'Mesh grid has no connectable faces; showing points.';
          fallbackPointItems.push({
            renderer: this._ensurePoints(rec),
            sensorId: rec.sensorId,
            slotIndex: rec.slotIndex,
            calib: rec.calib,
            xyTex: rec.xyTex,
            transforms,
            style: rec.style,
          });
        } else if (tris > 0) {
          primaryItems.push({
            renderer: rec.mesh,
            sensorId: rec.sensorId,
            slotIndex: rec.slotIndex,
            calib: rec.calib,
            xyTex: rec.xyTex,
            transforms,
            style: rec.style,
            g2c: rec.g2c,
          });
        }
      }
      const totalMeshItems = primaryItems.length + gpuItems.length;
      const fusionActive = this.enableFusion && Boolean(o.fusionEnabled) && totalMeshItems >= 2;
      this._activeMode = (totalMeshItems === 0 && nonEmptyVisible > 0) ? 'points' : 'mesh';
      this._fallbackReason = fallbackReason;
      return { mode: 'mesh', primaryItems, gpuItems, fallbackPointItems, fusionActive, sensorCount: recs.length };
    }

    if (reqMode === 'splats') {
      const maxEdge = o.splatMaxEdge ?? 0.08;
      for (let i = 0; i < recs.length; i++) {
        const rec = recs[i];
        if (!rec.visible || !isReadyFrame(rec) || !(rec.frame.count > 0)) continue;
        nonEmptyVisible++;
        const transforms = computeSensorTransforms(rec.calib, cap);
        if (rec.frame.depthGrid) {
          const gpu = this._ensureDepthGpu(rec, o);
          if (gpu) {
            gpuItems.push({
              depthGpu: gpu,
              frame: rec.frame,
              frameSeq: rec.frameSeq,
              calibVersion: rec.calibVersion,
              rigVersion: rec.rigVersion,
              sensorId: rec.sensorId,
              slotIndex: rec.slotIndex,
              calib: rec.calib,
              xyTex: rec.xyTex,
              transforms,
              style: rec.style,
              g2c: rec.g2c,
              colorGain: colorGains.scalar.get(rec.sensorId) ?? 1.0,
              colorGainRgb: colorGains.rgb.get(rec.sensorId) || [1, 1, 1],
            });
            continue;
          }
          ensureDepthGridSparseLocal(rec.frame);
        }
        if (!hasFrameGrid(rec.frame)) {
          fallbackReason = fallbackReason || 'Splat mode requires a depth grid; showing points.';
          fallbackPointItems.push({
            renderer: this._ensurePoints(rec),
            sensorId: rec.sensorId,
            slotIndex: rec.slotIndex,
            calib: rec.calib,
            xyTex: rec.xyTex,
            transforms,
            style: rec.style,
          });
          continue;
        }
        if (!rec.splats) rec.splats = new SplatCloudRenderer(this.gl);
        const nsKey = rec.frame.noiseDeltaMm ? noiseScale : 0;
        const syncKey = `${rec.frameSeq}|${rec.calibVersion}|${maxEdge}|${skipFlying ? 1 : 0}|${nsKey}`;
        rec.splats.uploadFrame(rec.frame, rec.calib, {
          maxEdge,
          skipFlying,
          noiseScale,
          syncKey,
        });
        if (rec.splats.count > 0) {
          primaryItems.push({
            renderer: rec.splats,
            sensorId: rec.sensorId,
            slotIndex: rec.slotIndex,
            calib: rec.calib,
            xyTex: rec.xyTex,
            transforms,
            style: rec.style,
          });
        }
      }
      const totalSplatItems = primaryItems.length + gpuItems.length;
      this._activeMode = (totalSplatItems === 0 && nonEmptyVisible > 0) ? 'points' : 'splats';
      this._fallbackReason = fallbackReason;
      return { mode: 'splats', primaryItems, gpuItems, fallbackPointItems, fusionActive: false, sensorCount: recs.length };
    }

    if (reqMode === 'voxels') {
      const voxelSize = Math.max(0.001, o.voxelSize ?? 0.012);
      const pinhole = o.unprojection === 'pinhole';
      const shellSep = o.shellSeparation ?? 0.0;
      const separated = shellSep > 0.0001;
      const activeRecs = [];
      for (let i = 0; i < recs.length; i++) {
        const rec = recs[i];
        if (!rec.visible || !isReadyFrame(rec) || !(rec.frame.count > 0)) continue;
        activeRecs.push(rec);
      }

      if (activeRecs.length === 0) {
        if (this._mergedVoxels) this._mergedVoxels.clear();
        this._mergedVoxelKey = null;
      } else if (!separated) {
        // Merge all visible sensors into one shared p_cap lattice (no z-fighting, averaged overlap).
        let key = `${voxelSize}|${pinhole ? 1 : 0}|${skipFlying ? 1 : 0}|${noiseScale}`;
        let anyDemo = false;
        for (let i = 0; i < activeRecs.length; i++) {
          const rec = activeRecs[i];
          if (rec.frame.isDemo) anyDemo = true;
          key += `;${rec.sensorId}:${rec.frameSeq}:${rec.calibVersion}:${rec.rigVersion}:${rec.styleVersion}`;
        }
        if (!this._mergedVoxels) this._mergedVoxels = new VoxelRenderer(this.gl);
        if (this._mergedVoxelKey !== key) {
          const batches = [];
          for (let i = 0; i < activeRecs.length; i++) {
            const rec = activeRecs[i];
            if (rec.frame.depthGrid && !rec.frame.u) ensureDepthGridSparseLocal(rec.frame);
            const up = unprojectFrameToCap(rec.frame, rec.calib, {
              skipFlying,
              noiseScale: rec.frame.noiseDeltaMm ? noiseScale : 0,
              pinhole,
              includeDepthM: true,
              includeIr16: true,
              scratch: rec.unprojScratch,
            });
            if (up.count > 0) {
              batches.push({
                positions: up.positions,
                rgb: up.rgb,
                count: up.count,
                sensorSrgb: resolveSensorColorSrgbBytes(rec.style, rec.sensorId, rec.slotIndex),
                depthM: up.depthM,
                ir16: up.ir16,
              });
            }
          }
          this._mergedVoxels.uploadBatches(batches, voxelSize, {
            syncKey: key,
            isDemo: anyDemo,
            useInstSensorColor: true,
          });
          this._mergedVoxelKey = key;
        }
        if (this._mergedVoxels.voxelCount > 0) {
          primaryItems.push({
            renderer: this._mergedVoxels,
            worldOffset: [0, 0, 0],
            sensorOrigin: [0, 0, 0],
            style: activeRecs[0].style,
            sensorId: activeRecs[0].sensorId,
            slotIndex: activeRecs[0].slotIndex,
          });
        }
      } else {
        // Separated shells: render each sensor's voxel lattice shifted in world space.
        for (let i = 0; i < activeRecs.length; i++) {
          const rec = activeRecs[i];
          if (!rec.voxels) rec.voxels = new VoxelRenderer(this.gl);
          const nsKey = rec.frame.noiseDeltaMm ? noiseScale : 0;
          const key = `${rec.frameSeq}|${rec.calibVersion}|${rec.rigVersion}|${voxelSize}|${pinhole ? 1 : 0}|${skipFlying ? 1 : 0}|${nsKey}`;
          if (rec.voxels._syncKey !== key) {
            if (rec.frame.depthGrid && !rec.frame.u) ensureDepthGridSparseLocal(rec.frame);
            const up = unprojectFrameToCap(rec.frame, rec.calib, {
              skipFlying,
              noiseScale: nsKey,
              pinhole,
              includeDepthM: true,
              includeIr16: true,
              scratch: rec.unprojScratch,
            });
            rec.voxels.uploadBatches(
              up.count > 0 ? [{
                positions: up.positions,
                rgb: up.rgb,
                count: up.count,
                depthM: up.depthM,
                ir16: up.ir16,
              }] : [],
              voxelSize,
              { syncKey: key, isDemo: Boolean(rec.frame.isDemo), useInstSensorColor: false }
            );
          }
          if (rec.voxels.voxelCount > 0) {
            const tf = computeSensorTransforms(rec.calib, cap);
            const pd = v3Norm([tf.sensorOrigin[0], 0, tf.sensorOrigin[2]], [0, 0, 1]);
            primaryItems.push({
              renderer: rec.voxels,
              worldOffset: [pd[0] * shellSep, 0, pd[2] * shellSep],
              sensorOrigin: tf.sensorOrigin,
              style: rec.style,
              sensorId: rec.sensorId,
              slotIndex: rec.slotIndex,
            });
          }
        }
      }
      this._activeMode = 'voxels';
      this._fallbackReason = null;
      return { mode: 'voxels', primaryItems, fallbackPointItems, fusionActive: false, sensorCount: recs.length };
    }

    // reqMode === 'persist'
    const pinhole = o.unprojection === 'pinhole';
    for (let i = 0; i < recs.length; i++) {
      const rec = recs[i];
      if (!rec.visible || !isReadyFrame(rec)) continue;
      const hasPts = rec.frame.count > 0;
      if (hasPts) nonEmptyVisible++;
      if (hasPts && rec.frame.depthGrid && !rec.frame.u) {
        ensureDepthGridSparseLocal(rec.frame, { filterFlying: true });
      }
      const transforms = computeSensorTransforms(rec.calib, cap);

      if (hasPts && !hasFrameGrid(rec.frame)) {
        fallbackReason = fallbackReason || 'Persistent mode requires a depth grid; showing points.';
        fallbackPointItems.push({
          renderer: this._ensurePoints(rec),
          sensorId: rec.sensorId,
          slotIndex: rec.slotIndex,
          calib: rec.calib,
          xyTex: rec.xyTex,
          transforms,
          style: rec.style,
        });
        continue;
      }

      if (!hasPts && !rec.persist) continue;
      if (!rec.persist) rec.persist = new PersistCloudRenderer(this.gl);
      const nsKey = rec.frame.noiseDeltaMm ? noiseScale : 0;
      const syncKey = `${rec.frameSeq}|${rec.calibVersion}|${rec.rigVersion}|${pinhole ? 1 : 0}|${skipFlying ? 1 : 0}|${nsKey}`;
      const ok = rec.persist.uploadFrame(rec.frame, rec.calib, rec.xyTex, o, syncKey);
      if (!ok) {
        if (hasPts) {
          fallbackReason = fallbackReason || rec.persist.fallbackReason || 'Persistent mode unavailable; showing points.';
          fallbackPointItems.push({
            renderer: this._ensurePoints(rec),
            sensorId: rec.sensorId,
            slotIndex: rec.slotIndex,
            calib: rec.calib,
            xyTex: rec.xyTex,
            transforms,
            style: rec.style,
          });
        }
        continue;
      }
      if (stepPersistDt !== null) {
        rec.persist.tick(stepPersistDt, o);
      } else if (rec.persist.needsFirstStep()) {
        // Safety seed if caller rendered without calling tick() first.
        rec.persist.tick(0, o);
      }
      primaryItems.push({
        renderer: rec.persist,
        sensorId: rec.sensorId,
        slotIndex: rec.slotIndex,
        transforms,
        style: rec.style,
      });
    }
    this._activeMode = (primaryItems.length === 0 && nonEmptyVisible > 0) ? 'points' : 'persist';
    this._fallbackReason = fallbackReason;
    return { mode: 'persist', primaryItems, fallbackPointItems, fusionActive: false, sensorCount: recs.length };
  }

  /**
   * Step temporal accumulation, commit ready atomic mesh textures, expire stale
   * JPEGs, and prepare the render pass ONCE per frame (before any stereo eye loop).
   */
  tick(dt, opts = DEFAULT_RENDER_OPTIONS, captureMat = null) {
    if (this._disposed) return;
    const o = opts || DEFAULT_RENDER_OPTIONS;
    const cap = captureMat || this._lastCaptureMat || IDENTITY_M4;
    this._lastCaptureMat = cap;
    this._syncTexturePolicy(o);

    const now = nowMs();
    let anyAtomicCommitted = false;
    for (const rec of this._sensors.values()) {
      if (rec.mesh) {
        if (rec.mesh.commitReadyAtomic()) anyAtomicCommitted = true;
        rec.mesh.checkTextureStale(now);
      }
    }
    if (anyAtomicCommitted) {
      this._invalidatePrepCache();
    }

    const prep = this._preparePass(o, cap, {
      stepPersistDt: o.renderMode === 'persist' ? dt : null,
    });
    this._cachedPrep = prep;
    this._cachedPrepSig = this._buildPrepSignature(o);
    this._cachedPrepCap.set(cap);
  }

  /**
   * Return active CPV4 GPU sensor items and a change-detection signature for
   * real-time multi-camera 3D Volumetric Visual-Hull + TSDF stitching.
   */
  getGpuVolumeData(opts = DEFAULT_RENDER_OPTIONS, captureMat = IDENTITY_M4) {
    if (this._disposed) return null;
    const o = opts || DEFAULT_RENDER_OPTIONS;
    const cap = captureMat || IDENTITY_M4;
    const prep = this._getPrepared(o, cap);
    if (!prep || !prep.gpuItems || prep.gpuItems.length < 2) return null;
    const expOn = o.liveExposureMatch !== false && !o.irMode;
    const mats = this._colorCalib ? this._colorCalib.update(prep.gpuItems, expOn, nowMs()) : null;
    const hf = o.liveGapFill ? (o.liveHoleFillRadius ?? 5) : 0;
    let sig = `${this._dirtyVersion}|hf${hf}|c${cap[12].toFixed(3)},${cap[13].toFixed(3)},${cap[14].toFixed(3)},${cap[0].toFixed(3)},${cap[5].toFixed(3)}`;
    for (let i = 0; i < prep.gpuItems.length; i++) {
      const it = prep.gpuItems[i];
      if (mats) it.colorMat = mats.get(it.sensorId) || null;
      sig += `|${it.sensorId}:${it.frameSeq}:${it.calibVersion}:${it.rigVersion}`;
    }
    return { items: prep.gpuItems, buildSig: sig };
  }

  renderOpaque(ctx, opts = DEFAULT_RENDER_OPTIONS) {
    if (this._disposed || !ctx) return;
    const o = opts || DEFAULT_RENDER_OPTIONS;
    const gl = this.gl;
    const prep = this._getPrepared(o, ctx.captureMat || IDENTITY_M4);

    if (prep.mode === 'points') {
      if (!o.cloudAsParticles) {
        if (prep.primaryItems.length > 0) {
          drawPointPass(gl, prep.primaryItems, ctx, o, POINT_PASS_CORE, prep.sensorCount);
        }
        if (prep.gpuItems && prep.gpuItems.length > 0) {
          drawGpuPointsPass(gl, prep.gpuItems, ctx, o, POINT_PASS_CORE, prep.sensorCount);
        }
      }
    } else if (prep.mode === 'mesh') {
      if (prep.primaryItems.length > 0) {
        drawMeshPass(gl, prep.primaryItems, ctx, o, MESH_PASS_OPAQUE, prep.fusionActive);
      }
      if (prep.gpuItems && prep.gpuItems.length > 0) {
        drawGpuMeshPass(gl, prep.gpuItems, ctx, o, MESH_PASS_OPAQUE, prep.fusionActive);
      }
    } else if (prep.mode === 'splats') {
      if (prep.primaryItems.length > 0) {
        drawSplatPass(gl, prep.primaryItems, ctx, o, SPLAT_PASS_CORE);
      }
      if (prep.gpuItems && prep.gpuItems.length > 0) {
        drawGpuSplatsPass(gl, prep.gpuItems, ctx, o, SPLAT_PASS_CORE);
      }
    } else if (prep.mode === 'voxels') {
      drawVoxelPass(gl, prep.primaryItems, ctx, o);
    } else if (prep.mode === 'persist') {
      if ((o.persistBlend || 'normal') === 'normal') {
        drawPersistPass(gl, prep.primaryItems, ctx, o);
      }
    }

    if (prep.fallbackPointItems.length > 0 && !o.cloudAsParticles) {
      drawPointPass(gl, prep.fallbackPointItems, ctx, o, POINT_PASS_CORE, prep.sensorCount);
    }
  }

  renderTransparent(ctx, opts = DEFAULT_RENDER_OPTIONS) {
    if (this._disposed || !ctx) return;
    const o = opts || DEFAULT_RENDER_OPTIONS;
    const gl = this.gl;
    const prep = this._getPrepared(o, ctx.captureMat || IDENTITY_M4);

    if (prep.mode === 'points') {
      const pass = o.cloudAsParticles ? POINT_PASS_PARTICLES : POINT_PASS_HALO;
      if (prep.primaryItems.length > 0) {
        drawPointPass(gl, prep.primaryItems, ctx, o, pass, prep.sensorCount);
      }
      if (prep.gpuItems && prep.gpuItems.length > 0) {
        drawGpuPointsPass(gl, prep.gpuItems, ctx, o, pass, prep.sensorCount);
      }
    } else if (prep.mode === 'mesh') {
      if (prep.fusionActive) {
        if (prep.primaryItems.length > 0) {
          drawMeshPass(gl, prep.primaryItems, ctx, o, MESH_PASS_FUSION_BLEND, true);
        }
        if (prep.gpuItems && prep.gpuItems.length > 0) {
          drawGpuMeshPass(gl, prep.gpuItems, ctx, o, MESH_PASS_FUSION_BLEND, true);
        }
      }
    } else if (prep.mode === 'splats') {
      if (o.splatBlend !== false) {
        if (prep.primaryItems.length > 0) {
          drawSplatPass(gl, prep.primaryItems, ctx, o, SPLAT_PASS_BLEND);
        }
        if (prep.gpuItems && prep.gpuItems.length > 0) {
          drawGpuSplatsPass(gl, prep.gpuItems, ctx, o, SPLAT_PASS_BLEND);
        }
      }
    } else if (prep.mode === 'persist') {
      const blend = o.persistBlend || 'normal';
      if (blend === 'additive' || blend === 'multiply') {
        drawPersistPass(gl, prep.primaryItems, ctx, o);
      }
    }

    if (prep.fallbackPointItems.length > 0) {
      const pass = o.cloudAsParticles ? POINT_PASS_PARTICLES : POINT_PASS_HALO;
      drawPointPass(gl, prep.fallbackPointItems, ctx, o, pass, prep.sensorCount);
    }
  }

  renderReflection(ctx, opts = DEFAULT_RENDER_OPTIONS) {
    if (this._disposed || !ctx || ctx.isXr) return;
    if (!ctx.camPos || ctx.camPos[1] <= 0.02) return;
    const o = opts || DEFAULT_RENDER_OPTIONS;
    if ((o.renderMode || 'points') !== 'points') return;
    const prep = this._getPrepared(o, ctx.captureMat || IDENTITY_M4);
    if (prep.primaryItems.length > 0) {
      drawPointPass(this.gl, prep.primaryItems, ctx, o, POINT_PASS_REFLECTION, prep.sensorCount);
    }
    if (prep.gpuItems && prep.gpuItems.length > 0) {
      drawGpuPointsPass(this.gl, prep.gpuItems, ctx, o, POINT_PASS_REFLECTION, prep.sensorCount);
    }
  }

  /**
   * Scatter active GPU depth-texture sensors directly into `particleField`'s
   * MRT home textures (zero CPU `sampleWorldPoints` allocation). Returns `true`
   * if handled on GPU, or `false` to fall back to CPU `sampleWorldPoints`.
   */
  scatterParticlesHome(particleField, captureMat = IDENTITY_M4, { reset = false, opts = DEFAULT_RENDER_OPTIONS } = {}) {
    if (this._disposed || !particleField) return false;
    const recs = this._getSortedRecords();
    const gpuItems = [];
    for (let i = 0; i < recs.length; i++) {
      const rec = recs[i];
      if (!rec.visible || !isReadyFrame(rec) || !(rec.frame.count > 0)) continue;
      if (!rec.frame.depthGrid) return false;
      const gpu = this._ensureDepthGpu(rec, opts || DEFAULT_RENDER_OPTIONS);
      if (!gpu) return false;
      gpuItems.push({
        depthGpu: gpu,
        sensorId: rec.sensorId,
        slotIndex: rec.slotIndex,
        calib: rec.calib,
        xyTex: rec.xyTex,
        transforms: computeSensorTransforms(rec.calib, captureMat),
        style: rec.style,
      });
    }
    if (gpuItems.length === 0) return false;
    return scatterGpuDepthToParticleHome(this.gl, gpuItems, particleField, captureMat, { reset, opts });
  }

  getStatus() {
    const perSensorPoints = new Map();
    let totalPoints = 0;
    let hasAnyTexture = false;
    const recs = this._getSortedRecords();
    for (let i = 0; i < recs.length; i++) {
      const rec = recs[i];
      const c = (isReadyFrame(rec) && rec.frame.count > 0) ? (rec.frame.count | 0) : 0;
      perSensorPoints.set(rec.sensorId, c);
      if (rec.visible) {
        totalPoints += c;
        if (this._lastTexAllowed && (
          (rec.mesh && rec.mesh.hasFreshTexture()) ||
          (rec.depthGpu && rec.depthGpu._ctex && rec.depthGpu._ctex.hasColor)
        )) {
          hasAnyTexture = true;
        }
      }
    }
    return {
      activeMode: this._activeMode,
      fallbackReason: this._fallbackReason,
      totalPoints,
      perSensorPoints,
      hasAnyTexture,
    };
  }

  getLatestFrame(sensorId) {
    const rec = this._sensors.get(sensorId);
    return rec ? rec.frame : null;
  }

  getSensorIds() {
    if (this._idsDirty) {
      this._sortedIds = Array.from(this._sensors.keys()).sort((a, b) => Number(a) - Number(b));
      this._idsDirty = false;
    }
    return this._sortedIds.slice();
  }

  /**
   * Deterministically sample up to `maxPoints` across all visible ready sensors.
   * Returns `p_world` when `captureMat` is supplied, or `p_cap` when null/omitted.
   * Unprojects only the sampled indices for `kind:'depth'` frames.
   */
  sampleWorldPoints(maxPoints = Infinity, captureMat = null) {
    if (maxPoints !== null && maxPoints !== undefined && !(maxPoints > 0)) {
      return { positions: new Float32Array(0), rgb: null, count: 0 };
    }
    const recs = this._getSortedRecords();
    const active = [];
    let total = 0;
    let anyRgb = false;
    for (let i = 0; i < recs.length; i++) {
      const rec = recs[i];
      if (!rec.visible || !isReadyFrame(rec) || !(rec.frame.count > 0)) continue;
      if (rec.frame.kind === 'depth' && (!rec.calib || !rec.calib.xyTable)) continue;
      active.push(rec);
      total += rec.frame.count | 0;
      if ((rec.frame.rgb && rec.frame.rgb.length >= rec.frame.count * 3) || rec.frame.colorBitmap) {
        anyRgb = true;
      }
    }
    if (total <= 0) {
      return { positions: new Float32Array(0), rgb: null, count: 0 };
    }

    const budget = (maxPoints === null || maxPoints === undefined || !Number.isFinite(maxPoints))
      ? total
      : Math.min(total, Math.floor(maxPoints));
    const posOut = new Float32Array(budget * 3);
    const rgbOut = anyRgb ? new Uint8Array(budget * 3) : null;
    let out = 0;
    let remainingBudget = budget;
    let remainingTotal = total;

    for (let s = 0; s < active.length && remainingBudget > 0; s++) {
      const rec = active[s];
      const f = rec.frame;
      const n = f.count | 0;
      const quota = (s === active.length - 1)
        ? Math.min(n, remainingBudget)
        : Math.min(n, Math.max(0, Math.round((budget * n) / total)), remainingBudget);
      remainingTotal -= n;
      if (quota <= 0) continue;

      const takeAll = quota >= n;

      if (f.kind === 'xyz') {
        const srcRgb = (f.rgb && f.rgb.length >= n * 3) ? f.rgb : null;
        const sp = f.positions;
        const m = captureMat;
        for (let k = 0; k < quota && out < budget; k++) {
          const idx = takeAll ? k : Math.min(n - 1, Math.floor(((k + 0.5) * n) / quota));
          const i3 = idx * 3;
          const x = sp[i3], y = sp[i3 + 1], z = sp[i3 + 2];
          if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
          const o3 = out * 3;
          if (m) {
            posOut[o3] = m[0] * x + m[4] * y + m[8] * z + m[12];
            posOut[o3 + 1] = m[1] * x + m[5] * y + m[9] * z + m[13];
            posOut[o3 + 2] = m[2] * x + m[6] * y + m[10] * z + m[14];
          } else {
            posOut[o3] = x; posOut[o3 + 1] = y; posOut[o3 + 2] = z;
          }
          if (rgbOut) {
            if (srcRgb) {
              rgbOut[o3] = srcRgb[i3]; rgbOut[o3 + 1] = srcRgb[i3 + 1]; rgbOut[o3 + 2] = srcRgb[i3 + 2];
            } else {
              rgbOut[o3] = 255; rgbOut[o3 + 1] = 255; rgbOut[o3 + 2] = 255;
            }
          }
          out++;
          remainingBudget--;
        }
      } else {
        if (f.depthGrid && !f.u) ensureDepthGridSparseLocal(f);
        const srcRgb = (f.rgb && f.rgb.length >= n * 3) ? f.rgb : null;
        const xyT = rec.calib.xyTable;
        const xy = xyT.xy;
        const xyW = xyT.width;
        const xyH = xyT.height;
        const su = Math.max(1, f.stepU || 1);
        const sv = Math.max(1, f.stepV || 1);
        const g2w = composeGridToWorld(rec.calib.extrinsic || null, rec.calib.rig || null, captureMat || null);
        const [minMm, maxMm] = getDepthClampMm(Boolean(f.isDemo));
        const flags = f.flags;
        for (let k = 0; k < quota && out < budget; k++) {
          const idx = takeAll ? k : Math.min(n - 1, Math.floor(((k + 0.5) * n) / quota));
          if (flags && (flags[idx] & 1)) continue;
          let zMm = f.depthMm[idx];
          if (!(zMm > 0.5)) continue;
          let ix = (f.u[idx] * su + 0.5) | 0;
          let iy = (f.v[idx] * sv + 0.5) | 0;
          if (ix < 0) ix = 0; else if (ix >= xyW) ix = xyW - 1;
          if (iy < 0) iy = 0; else if (iy >= xyH) iy = xyH - 1;
          const o4 = (iy * xyW + ix) * 4;
          if (xy[o4 + 2] < 0.5) continue;
          if (zMm < minMm) zMm = minMm;
          else if (zMm > maxMm) zMm = maxMm;
          const z = zMm * 0.001;
          const px = xy[o4] * z;
          const py = xy[o4 + 1] * z;
          const o3 = out * 3;
          posOut[o3] = g2w[0] * px + g2w[4] * py + g2w[8] * z + g2w[12];
          posOut[o3 + 1] = g2w[1] * px + g2w[5] * py + g2w[9] * z + g2w[13];
          posOut[o3 + 2] = g2w[2] * px + g2w[6] * py + g2w[10] * z + g2w[14];
          if (rgbOut) {
            if (srcRgb) {
              const i3 = idx * 3;
              rgbOut[o3] = srcRgb[i3]; rgbOut[o3 + 1] = srcRgb[i3 + 1]; rgbOut[o3 + 2] = srcRgb[i3 + 2];
            } else {
              rgbOut[o3] = 255; rgbOut[o3 + 1] = 255; rgbOut[o3 + 2] = 255;
            }
          }
          out++;
          remainingBudget--;
        }
      }
      if (remainingTotal <= 0) break;
    }

    return {
      positions: out === budget ? posOut : posOut.subarray(0, out * 3),
      rgb: rgbOut ? (out === budget ? rgbOut : rgbOut.subarray(0, out * 3)) : null,
      count: out,
    };
  }

  /** Return active depth-frame sources for the engine's 4-layer optical beaming. */
  getBeamSources(captureMat = this._lastCaptureMat) {
    if (!this.enableBeams || this._disposed) return [];
    const cap = captureMat || IDENTITY_M4;
    const recs = this._getSortedRecords();
    const out = [];
    for (let i = 0; i < recs.length; i++) {
      const rec = recs[i];
      if (!rec.frame || rec.frame.kind !== 'depth' || !isReadyFrame(rec)) continue;
      const tf = computeSensorTransforms(rec.calib, cap);
      out.push({
        sensorId: rec.sensorId,
        slotIndex: rec.slotIndex,
        frame: rec.frame,
        calib: rec.calib,
        xyTex: rec.xyTex,
        visible: rec.visible,
        style: rec.style,
        d2w: tf.d2w,
        g2w: tf.g2w,
      });
    }
    return out;
  }

  dispose() {
    if (this._disposed) return;
    this.clear();
    if (this._mergedVoxels) {
      this._mergedVoxels.dispose();
      this._mergedVoxels = null;
    }
    this._disposed = true;
  }
}
