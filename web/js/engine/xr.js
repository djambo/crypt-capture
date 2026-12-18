// Pure WebGL2 WebXR controller (zero Three.js): session lifecycle, Tier X0 floor
// handshake, Tier X1 stop-and-go alignment, Tier X1.5 two-hand grab-refine with
// glitch guards, right-controller B-button flashlight, controller repellers, and
// throttled `xr_pose` broadcast.

import {
  m4FromQuatTranslation,
  m4FromYawXZ,
  m4InvertRigid,
  m4Mul,
  m4TransformDir,
  m4TransformPoint,
  quatFromM4,
  v3IsFinite,
  v3Norm,
} from './math3d.js';
import {
  XRAlignSession,
  clearXrOffset,
  computeSkeletonHeadWorldXZ,
  loadXrOffset,
  normalizeXrOffset,
  saveXrOffset,
  solveYawXZ,
  validateXrOffset,
  wrapAngleRad,
} from './xr_align.js';

export const XR_GRAB_MIN_SPREAD_M = 0.12;
export const XR_GRAB_MAX_STEP_M = 0.3;
export const XR_GRAB_SMOOTH = 0.5;
export const XR_DEFAULT_POSE_INTERVAL_MS = 40; // ~25 Hz
export const XR_ASSUMED_EYE_HEIGHT_M = 1.6;

const DEFAULT_BOUNDS = [
  { x: -1, z: -1 },
  { x: 1, z: -1 },
  { x: 1, z: 1 },
  { x: -1, z: 1 },
];
const KEY_USE_SKELETON = 'crypt_xr_skeleton';
const KEY_DESKTOP_MIRROR = 'crypt_xr_spectator';
const FLOOR_GIZMO_Y = 0.004;

function defaultNowMs() {
  return typeof performance !== 'undefined' && typeof performance.now === 'function'
    ? performance.now()
    : Date.now();
}

function getDefaultStorage() {
  try {
    return typeof globalThis !== 'undefined' ? globalThis.localStorage || null : null;
  } catch {
    return null;
  }
}

function r3(v) {
  return Math.round(v * 1000) / 1000;
}

function matrixFromRigidTransform(transform) {
  if (!transform) return null;
  const m = transform.matrix;
  if (m && m.length === 16) {
    for (let i = 0; i < 16; i++) {
      if (!Number.isFinite(m[i])) return null;
    }
    return m;
  }
  const p = transform.position;
  const o = transform.orientation;
  if (p && Number.isFinite(p.x) && Number.isFinite(p.y) && Number.isFinite(p.z)) {
    const q = o && Number.isFinite(o.x) && Number.isFinite(o.y) && Number.isFinite(o.z) && Number.isFinite(o.w)
      ? [o.x, o.y, o.z, o.w]
      : [0, 0, 0, 1];
    return m4FromQuatTranslation(q, [p.x, p.y, p.z]);
  }
  return null;
}

function extractBounds(boundsGeometry) {
  if (!boundsGeometry || boundsGeometry.length < 3) return null;
  const pts = [];
  for (let i = 0; i < boundsGeometry.length; i++) {
    const pt = boundsGeometry[i];
    if (!pt || !Number.isFinite(pt.x) || !Number.isFinite(pt.z)) return null;
    pts.push({ x: pt.x, z: pt.z });
  }
  return pts.length >= 3 ? pts : null;
}

export class XRController {
  /**
   * @param {WebGL2RenderingContext | null} gl
   * @param {object} [opts]
   */
  constructor(gl, opts = {}) {
    this.gl = gl;
    this._onSessionChange = opts.onSessionChange || null;
    this._onStatus = opts.onStatus || null;
    this._onOffsetChange = opts.onOffsetChange || null;
    this._onPoseBroadcast = opts.onPoseBroadcast || null;
    this._onFlashlightChange = opts.onFlashlightChange || null;
    this._getSubjectCentroidWorld = opts.getSubjectCentroidWorld || null;
    this._getRawSkeletons = opts.getRawSkeletons || null;
    this._getCaptureMat = opts.getCaptureMat || null;
    this._isBgSubtracted = opts.isBgSubtracted || null;

    this._navigator = opts.navigator !== undefined ? opts.navigator : globalThis.navigator;
    this._XRWebGLLayerCtor = opts.XRWebGLLayerCtor || null;
    this._storage = opts.storage !== undefined ? opts.storage : getDefaultStorage();
    this._now = typeof opts.now === 'function' ? opts.now : null;
    this._poseIntervalMs = Number.isFinite(opts.poseIntervalMs)
      ? Math.max(0, opts.poseIntervalMs)
      : XR_DEFAULT_POSE_INTERVAL_MS;
    this._floorY = Number.isFinite(opts.floorY) ? opts.floorY : 0;
    this._assumedEyeHeight = Number.isFinite(opts.assumedEyeHeight)
      ? opts.assumedEyeHeight
      : XR_ASSUMED_EYE_HEIGHT_M;
    this._antialias = opts.antialias !== undefined ? Boolean(opts.antialias) : true;
    this._fixedFoveation = Number.isFinite(opts.fixedFoveation)
      ? Math.max(0, Math.min(1, opts.fixedFoveation))
      : 0.75;

    this._hostKey = '';
    this._offset = loadXrOffset(this._hostKey, this._storage);

    // Skeleton head pairing defaults OFF (RGB pose degrades in low light).
    this._useSkeleton = this._readPref(KEY_USE_SKELETON) === '1';
    // Desktop third-person mirror/spectator pass defaults ON.
    this._desktopMirror = this._readPref(KEY_DESKTOP_MIRROR) !== '0';

    this._session = null;
    this._baseLayer = null;
    this._refSpace = null;
    this._refSpaceType = 'local-floor';
    this._boundedSpace = null;
    this._localFallback = false;
    this._bounds = null;
    this._entering = false;
    this._presenting = false;
    this._rafId = 0;
    this._renderFrameCb = null;
    this._lastFrameTimeMs = null;
    this._lastPoseSentMs = -Infinity;
    this._lastStatus = '';

    this._align = new XRAlignSession(opts.alignOptions || {});
    this._pressing = new Set();
    this._gripping = new Set();
    this._grabPending = false;
    this._grab = null;

    // Latest per-source tracked poses (keyed by XRInputSource).
    this._trackedBySource = new Map();
    this._controllersWorld = [];
    this._headWorld = null;

    // VR flashlight (right-controller B button, Oculus Touch / xr-standard buttons[5]).
    this._flashlightOn = false;
    this._flashTracked = false;
    this._flashBWasDown = false;
    this._flashPos = [0, 0, 0];
    this._flashDir = [0, 0, -1];

    this._boundOnFrame = (time, frame) => this._onXRFrame(time, frame);
    this._boundOnEnd = () => this._handleSessionEnd(this._session);
    this._boundOnSelectStart = (ev) => this._onSelectStart(ev);
    this._boundOnSelectEnd = (ev) => this._onSelectEnd(ev);
    this._boundOnSqueezeStart = (ev) => this._onSqueezeStart(ev);
    this._boundOnSqueezeEnd = (ev) => this._onSqueezeEnd(ev);
    this._boundOnInputSourcesChange = (ev) => this._onInputSourcesChange(ev);
    this._boundOnBoundsReset = () => {
      if (this._boundedSpace) {
        const b = extractBounds(this._boundedSpace.boundsGeometry);
        if (b) this._bounds = b;
      }
    };
  }

  static async isSupported(nav = globalThis.navigator) {
    if (!nav || !nav.xr || typeof nav.xr.isSessionSupported !== 'function') {
      return false;
    }
    try {
      return Boolean(await nav.xr.isSessionSupported('immersive-vr'));
    } catch {
      return false;
    }
  }

  _readPref(key) {
    if (!this._storage || typeof this._storage.getItem !== 'function') return null;
    try {
      return this._storage.getItem(key);
    } catch {
      return null;
    }
  }

  _writePref(key, value) {
    if (!this._storage || typeof this._storage.setItem !== 'function') return;
    try {
      this._storage.setItem(key, value);
    } catch {
      // Ignore storage errors in private/restricted contexts.
    }
  }

  _currentTimeMs(frameTime = null) {
    if (this._now) return this._now();
    if (Number.isFinite(frameTime)) return frameTime;
    if (this._lastFrameTimeMs !== null) return this._lastFrameTimeMs;
    return defaultNowMs();
  }

  _emitStatus(text, force = false) {
    if (!text) return text;
    if (!force && text === this._lastStatus) return text;
    this._lastStatus = text;
    if (this._onStatus) this._onStatus(text);
    return text;
  }

  _getRigMatrix() {
    const y = this._floorY + this._offset.y + (this._localFallback ? this._assumedEyeHeight : 0);
    return m4FromYawXZ(this._offset.yaw, this._offset.x, this._offset.z, y);
  }

  _getFloorRigMatrix() {
    return m4FromYawXZ(this._offset.yaw, this._offset.x, this._offset.z, this._floorY + this._offset.y);
  }

  setHostKey(key) {
    this._hostKey = typeof key === 'string' ? key.trim() : '';
    this._offset = loadXrOffset(this._hostKey, this._storage);
    if (this._onOffsetChange) this._onOffsetChange(this.getOffset());
    return this.getOffset();
  }

  setOffset(partial, persist = true) {
    if (!partial || typeof partial !== 'object' || Array.isArray(partial)) return false;
    const candidate = {
      x: partial.x !== undefined ? partial.x : this._offset.x,
      y: partial.y !== undefined ? partial.y : this._offset.y,
      z: partial.z !== undefined ? partial.z : this._offset.z,
      yaw: partial.yaw !== undefined ? partial.yaw : this._offset.yaw,
    };
    const norm = normalizeXrOffset(candidate);
    if (!norm) return false;
    this._offset = norm;
    if (persist) {
      saveXrOffset(this._hostKey, this._offset, this._storage);
    }
    if (this._onOffsetChange) this._onOffsetChange(this.getOffset());
    return true;
  }

  getOffset() {
    return { ...this._offset };
  }

  resetOffset(persist = true) {
    this._offset = { x: 0, y: 0, z: 0, yaw: 0 };
    this._align.clearBreadcrumbs();
    if (persist) {
      clearXrOffset(this._hostKey, this._storage);
    }
    if (this._onOffsetChange) this._onOffsetChange(this.getOffset());
    this._emitStatus('XR space offset reset.', true);
    return this.getOffset();
  }

  setUseSkeleton(enabled) {
    this._useSkeleton = Boolean(enabled);
    this._writePref(KEY_USE_SKELETON, this._useSkeleton ? '1' : '0');
  }

  getUseSkeleton() {
    return this._useSkeleton;
  }

  setDesktopMirror(enabled) {
    this._desktopMirror = Boolean(enabled);
    this._writePref(KEY_DESKTOP_MIRROR, this._desktopMirror ? '1' : '0');
  }

  getDesktopMirror() {
    return this._desktopMirror;
  }

  setFlashlightOn(enabled) {
    const next = Boolean(enabled);
    if (next === this._flashlightOn) return;
    this._flashlightOn = next;
    if (this._onFlashlightChange) this._onFlashlightChange(this.getFlashlightState());
  }

  getFlashlightState() {
    return {
      on: Boolean(this._presenting && this._flashlightOn && this._flashTracked),
      enabled: this._flashlightOn,
      pos: [this._flashPos[0], this._flashPos[1], this._flashPos[2]],
      dir: [this._flashDir[0], this._flashDir[1], this._flashDir[2]],
    };
  }

  isPresenting() {
    return this._presenting;
  }

  getReferenceSpaceType() {
    return this._refSpaceType;
  }

  setAntialias(enabled) {
    this._antialias = Boolean(enabled);
  }

  getAntialias() {
    return this._antialias;
  }

  setFixedFoveation(level) {
    if (!Number.isFinite(level)) return;
    this._fixedFoveation = Math.max(0, Math.min(1, level));
    if (this._baseLayer && ('fixedFoveation' in this._baseLayer || typeof this._baseLayer.fixedFoveation === 'number')) {
      try {
        this._baseLayer.fixedFoveation = this._fixedFoveation;
      } catch {
        // Ignore if runtime treats fixedFoveation as read-only.
      }
    }
  }

  getFixedFoveation() {
    return this._fixedFoveation;
  }

  async enter(renderFrameCb, enterOpts = {}) {
    if (this._session) return this._session;
    if (this._entering) return null;
    const nav = this._navigator;
    if (!nav || !nav.xr || typeof nav.xr.requestSession !== 'function') {
      throw new Error('WebXR is not available in this browser.');
    }

    this._entering = true;
    let session = null;
    try {
      if (this.gl && typeof this.gl.makeXRCompatible === 'function') {
        await this.gl.makeXRCompatible();
      }

      session = await nav.xr.requestSession('immersive-vr', {
        optionalFeatures: ['local-floor', 'bounded-floor'],
      });

      const LayerCtor = this._XRWebGLLayerCtor || globalThis.XRWebGLLayer;
      if (typeof LayerCtor !== 'function') {
        throw new Error('XRWebGLLayer is not available.');
      }
      const antialias = enterOpts && enterOpts.antialias !== undefined
        ? Boolean(enterOpts.antialias)
        : this._antialias;
      const baseLayer = new LayerCtor(session, this.gl, {
        antialias,
        alpha: false,
        depth: true,
      });
      if ('fixedFoveation' in baseLayer || typeof baseLayer.fixedFoveation === 'number') {
        try {
          baseLayer.fixedFoveation = this._fixedFoveation;
        } catch {
          // Ignore if runtime treats fixedFoveation as read-only.
        }
      }
      session.updateRenderState({ baseLayer });

      let refSpace = null;
      let refSpaceType = 'local-floor';
      let localFallback = false;
      try {
        refSpace = await session.requestReferenceSpace('local-floor');
      } catch {
        refSpace = await session.requestReferenceSpace('local');
        refSpaceType = 'local';
        localFallback = true;
      }

      this._session = session;
      this._baseLayer = baseLayer;
      this._refSpace = refSpace;
      this._refSpaceType = refSpaceType;
      this._localFallback = localFallback;
      this._bounds = null;
      this._boundedSpace = null;
      this._renderFrameCb = renderFrameCb || null;
      this._presenting = true;
      this._lastFrameTimeMs = null;
      this._lastPoseSentMs = -Infinity;
      this._pressing.clear();
      this._gripping.clear();
      this._grabPending = false;
      this._grab = null;
      this._trackedBySource.clear();
      this._controllersWorld = [];
      this._headWorld = null;
      this._flashTracked = false;
      this._flashBWasDown = false;

      session.addEventListener('end', this._boundOnEnd);
      session.addEventListener('selectstart', this._boundOnSelectStart);
      session.addEventListener('selectend', this._boundOnSelectEnd);
      session.addEventListener('squeezestart', this._boundOnSqueezeStart);
      session.addEventListener('squeezeend', this._boundOnSqueezeEnd);
      session.addEventListener('inputsourceschange', this._boundOnInputSourcesChange);

      // Query optional bounded-floor play-area polygon without blocking entry.
      try {
        const boundedPromise = session.requestReferenceSpace('bounded-floor');
        if (boundedPromise && typeof boundedPromise.then === 'function') {
          boundedPromise.then(
            (bs) => {
              if (this._session !== session || !bs) return;
              this._boundedSpace = bs;
              const b = extractBounds(bs.boundsGeometry);
              if (b) this._bounds = b;
              if (typeof bs.addEventListener === 'function') {
                bs.addEventListener('reset', this._boundOnBoundsReset);
              }
            },
            () => {
              // No boundary configured; keep default 2x2 m outline.
            },
          );
        }
      } catch {
        // Ignore synchronous rejection of optional bounded-floor.
      }

      if (localFallback) {
        this._emitStatus(
          'VR active (local fallback, estimated 1.6 m eye height). Set up a floor boundary for exact height.',
          true,
        );
      }
      if (this._onSessionChange) {
        this._onSessionChange(true, { refSpaceType, localFallback });
      }

      this._rafId = session.requestAnimationFrame(this._boundOnFrame);
      return session;
    } catch (err) {
      if (session && this._session !== session) {
        try {
          await session.end();
        } catch {
          // Session already closed.
        }
      }
      throw err;
    } finally {
      this._entering = false;
    }
  }

  async exit() {
    const session = this._session;
    if (!session) return;
    if (this._rafId && typeof session.cancelAnimationFrame === 'function') {
      try {
        session.cancelAnimationFrame(this._rafId);
      } catch {
        // Ignore if session already ended.
      }
      this._rafId = 0;
    }
    try {
      if (typeof session.end === 'function') {
        await session.end();
      }
    } finally {
      this._handleSessionEnd(session);
    }
  }

  _handleSessionEnd(session) {
    if (!session || this._session !== session) return;
    if (this._rafId && typeof session.cancelAnimationFrame === 'function') {
      try {
        session.cancelAnimationFrame(this._rafId);
      } catch {
        // Ignore.
      }
    }
    this._rafId = 0;

    if (typeof session.removeEventListener === 'function') {
      session.removeEventListener('end', this._boundOnEnd);
      session.removeEventListener('selectstart', this._boundOnSelectStart);
      session.removeEventListener('selectend', this._boundOnSelectEnd);
      session.removeEventListener('squeezestart', this._boundOnSqueezeStart);
      session.removeEventListener('squeezeend', this._boundOnSqueezeEnd);
      session.removeEventListener('inputsourceschange', this._boundOnInputSourcesChange);
    }
    if (this._boundedSpace && typeof this._boundedSpace.removeEventListener === 'function') {
      this._boundedSpace.removeEventListener('reset', this._boundOnBoundsReset);
    }

    const wasFlashActive = this._flashlightOn && this._flashTracked;
    if (this._grab) {
      this._endGrabRefine();
    }
    this._grabPending = false;
    this._pressing.clear();
    this._gripping.clear();

    this._session = null;
    this._baseLayer = null;
    this._refSpace = null;
    this._boundedSpace = null;
    this._localFallback = false;
    this._presenting = false;
    this._renderFrameCb = null;
    this._trackedBySource.clear();
    this._controllersWorld = [];
    this._headWorld = null;
    this._flashTracked = false;
    this._flashBWasDown = false;

    if (this._align.active) {
      this._align.cancel('VR session ended');
      this._emitStatus(this._align.status, true);
    }
    if (wasFlashActive && this._onFlashlightChange) {
      this._onFlashlightChange(this.getFlashlightState());
    }
    if (this._onSessionChange) {
      this._onSessionChange(false, { refSpaceType: this._refSpaceType, localFallback: false });
    }
  }

  // --- Controller event handlers (X1 triggers, X1.5 grips) ---

  _onSelectStart(ev) {
    const src = (ev && ev.inputSource) || '__default_select__';
    this._pressing.add(src);
    if (this._align.active) {
      this._commitAlignSpot();
    } else if (this._pressing.size >= 2 && this._presenting) {
      this.startOrFinishAlign();
    }
  }

  _onSelectEnd(ev) {
    const src = (ev && ev.inputSource) || '__default_select__';
    this._pressing.delete(src);
  }

  _onSqueezeStart(ev) {
    const src = (ev && ev.inputSource) || '__default_squeeze__';
    this._gripping.add(src);
    if (this._gripping.size >= 2 && !this._align.active && !this._grab && this._presenting) {
      if (ev && ev.frame && this._refSpace) {
        this._sampleControllers(ev.frame, this._getRigMatrix());
      }
      if (!this._beginGrabRefine()) {
        this._grabPending = true;
      }
    }
  }

  _onSqueezeEnd(ev) {
    const src = (ev && ev.inputSource) || '__default_squeeze__';
    this._gripping.delete(src);
    if (this._gripping.size < 2) {
      this._grabPending = false;
      this._endGrabRefine();
    }
  }

  _onInputSourcesChange(ev) {
    const removed = (ev && ev.removed) || [];
    for (const src of removed) {
      this._pressing.delete(src);
      this._gripping.delete(src);
      this._trackedBySource.delete(src);
    }
    if (this._gripping.size < 2) {
      this._grabPending = false;
      this._endGrabRefine();
    }
  }

  // --- Tier X1: stop-and-go XR alignment ---

  startOrFinishAlign() {
    if (this._align.active) {
      const r = this._align.finish();
      if (r.ok) {
        const applied = this.setOffset({ x: r.x, z: r.z, yaw: r.yaw }, true);
        if (applied) {
          this._pulse(0.85, 140);
        } else {
          this._align.status =
            'XR align unstable (implausible solve). Previous alignment kept.';
          this._pulse(0.25, 25);
        }
      } else {
        this._pulse(0.25, 25);
      }
      this._emitStatus(this._align.status, true);
      return r;
    }

    if (!this._presenting) {
      this._emitStatus('Enter VR first: the align pass needs the live headset pose.', true);
      return { ok: false, reason: 'not-presenting' };
    }
    if (this._isBgSubtracted && !this._isBgSubtracted()) {
      this._emitStatus(
        'Capture Background first: the body centroid must track you, not the static room.',
        true,
      );
      return { ok: false, reason: 'no-background' };
    }
    if (this._getSubjectCentroidWorld && !this._getSubjectCentroidWorld()) {
      this._emitStatus('No subject visible: stand in view of a camera, then start.', true);
      return { ok: false, reason: 'no-subject' };
    }

    this._grabPending = false;
    this._endGrabRefine();
    const st = this._align.start();
    this._pulse(0.45, 45);
    this._emitStatus(st.status, true);
    return st;
  }

  cancelAlign(reason = '') {
    this._grabPending = false;
    if (this._grab) {
      this._grab = null;
    }
    if (!this._align.active) return this._align.getState();
    const st = this._align.cancel(reason);
    if (reason) this._emitStatus(st.status, true);
    return st;
  }

  getAlignState() {
    return this._align.getState();
  }

  _commitAlignSpot() {
    const nowMs = this._currentTimeMs();
    const out = this._align.commit(nowMs);
    if (!out.accepted) {
      this._pulse(0.25, 25);
      this._emitStatus(out.status, true);
      return out;
    }
    if (out.done && out.result) {
      if (out.result.ok && this.setOffset({ x: out.result.x, z: out.result.z, yaw: out.result.yaw }, true)) {
        this._pulse(0.85, 140);
      } else {
        this._pulse(0.25, 25);
      }
    } else {
      this._pulse(0.7, 80);
    }
    this._emitStatus(this._align.status, true);
    return out;
  }

  // --- Tier X1.5: two-hand grip grab-refine ---

  _pickGrabPair() {
    const pair = [];
    for (const src of this._gripping) {
      const rec = this._trackedBySource.get(src);
      if (rec && v3IsFinite(rec.refPos) && v3IsFinite(rec.worldPos)) {
        pair.push(rec);
        if (pair.length === 2) return pair;
      }
    }
    return null;
  }

  _beginGrabRefine() {
    if (this._align.active || this._gripping.size < 2) return false;
    const pair = this._pickGrabPair();
    if (!pair) return false;
    const [r0, r1] = pair;
    const spread = Math.hypot(r1.refPos[0] - r0.refPos[0], r1.refPos[2] - r0.refPos[2]);
    if (spread < XR_GRAB_MIN_SPREAD_M) return false;

    this._grabPending = false;
    this._grab = {
      s0: r0.source,
      s1: r1.source,
      w0: [r0.worldPos[0], r0.worldPos[1], r0.worldPos[2]],
      w1: [r1.worldPos[0], r1.worldPos[1], r1.worldPos[2]],
      prev0: [r0.refPos[0], r0.refPos[1], r0.refPos[2]],
      prev1: [r1.refPos[0], r1.refPos[1], r1.refPos[2]],
      dirty: false,
    };
    this._emitStatus('Grab-refine: move or rotate your hands to nudge; release to keep.', true);
    return true;
  }

  _updateGrabRefine(xrRig) {
    const g = this._grab;
    if (!g || this._align.active) return false;
    const r0 = this._trackedBySource.get(g.s0);
    const r1 = this._trackedBySource.get(g.s1);
    if (!r0 || !r1) return false;

    const p0 = r0.refPos;
    const p1 = r1.refPos;
    // Guard 1: skip non-finite controller poses.
    if (!v3IsFinite(p0) || !v3IsFinite(p1)) return false;

    // Guard 3: reject >0.3 m per-frame teleport glitches and re-seed anchors
    // against the current rig so the next frame cannot fling the world either.
    const d0 = Math.hypot(p0[0] - g.prev0[0], p0[1] - g.prev0[1], p0[2] - g.prev0[2]);
    const d1 = Math.hypot(p1[0] - g.prev1[0], p1[1] - g.prev1[1], p1[2] - g.prev1[2]);
    if (d0 > XR_GRAB_MAX_STEP_M || d1 > XR_GRAB_MAX_STEP_M) {
      g.prev0 = [p0[0], p0[1], p0[2]];
      g.prev1 = [p1[0], p1[1], p1[2]];
      g.w0 = m4TransformPoint(xrRig, p0);
      g.w1 = m4TransformPoint(xrRig, p1);
      return false;
    }

    // Guard 2: skip when hands are closer than 0.12 m (yaw is ill-conditioned).
    const handSpread = Math.hypot(p1[0] - p0[0], p1[2] - p0[2]);
    if (handSpread < XR_GRAB_MIN_SPREAD_M) {
      g.prev0 = [p0[0], p0[1], p0[2]];
      g.prev1 = [p1[0], p1[1], p1[2]];
      return false;
    }

    g.prev0 = [p0[0], p0[1], p0[2]];
    g.prev1 = [p1[0], p1[1], p1[2]];

    const solved = solveYawXZ(
      [{ x: p0[0], z: p0[2] }, { x: p1[0], z: p1[2] }],
      [{ x: g.w0[0], z: g.w0[2] }, { x: g.w1[0], z: g.w1[2] }],
      { minPairs: 2, minSpread: XR_GRAB_MIN_SPREAD_M },
    );
    if (!solved.ok) return false;

    // Guard 5a: reject implausible raw solves before blending.
    const cur = this._offset;
    if (!validateXrOffset({ x: solved.x, y: cur.y, z: solved.z, yaw: solved.yaw })) {
      return false;
    }

    // Guard 4: exponential smoothing with wrap-aware yaw.
    const dyaw = wrapAngleRad(solved.yaw - cur.yaw);
    const blended = {
      x: cur.x + (solved.x - cur.x) * XR_GRAB_SMOOTH,
      y: cur.y,
      z: cur.z + (solved.z - cur.z) * XR_GRAB_SMOOTH,
      yaw: wrapAngleRad(cur.yaw + dyaw * XR_GRAB_SMOOTH),
    };

    // Guard 5b: validate blended offset, keep last good alignment on rejection.
    // Persist only on release to avoid thrashing localStorage at 90 Hz.
    if (!this.setOffset(blended, false)) return false;
    g.dirty = true;
    return true;
  }

  _endGrabRefine() {
    if (!this._grab) return;
    const dirty = this._grab.dirty;
    this._grab = null;
    if (dirty) {
      saveXrOffset(this._hostKey, this._offset, this._storage);
    }
    this._emitStatus('Grab-refine applied.', true);
  }

  // --- Haptics ---

  _pulse(intensity, ms) {
    const sources = this._session && this._session.inputSources;
    if (!sources) return;
    for (const src of sources) {
      const gp = src && src.gamepad;
      const act = gp && gp.hapticActuators && gp.hapticActuators[0];
      if (act && typeof act.pulse === 'function') {
        try {
          const res = act.pulse(intensity, ms);
          if (res && typeof res.catch === 'function') res.catch(() => {});
        } catch {
          // Runtime does not support haptics on this actuator.
        }
      }
    }
  }

  // --- Per-frame tracking, flashlight, broadcast, and stereo view synthesis ---

  _sampleControllers(frame, xrRig) {
    this._trackedBySource.clear();
    const sources = (this._session && this._session.inputSources) || [];
    for (const src of sources) {
      if (!src) continue;
      const space = src.targetRaySpace || src.gripSpace;
      if (!space || typeof frame.getPose !== 'function') continue;
      const pose = frame.getPose(space, this._refSpace);
      if (!pose || !pose.transform) continue;
      const refMat = matrixFromRigidTransform(pose.transform);
      if (!refMat) continue;
      const refPos = [refMat[12], refMat[13], refMat[14]];
      const worldMat = m4Mul(xrRig, refMat);
      const worldPos = [worldMat[12], worldMat[13], worldMat[14]];
      if (!v3IsFinite(refPos) || !v3IsFinite(worldPos)) continue;
      this._trackedBySource.set(src, {
        source: src,
        handedness: src.handedness || 'none',
        refMat,
        refPos,
        worldMat,
        worldPos,
        worldQuat: quatFromM4(worldMat),
        worldDir: v3Norm(m4TransformDir(worldMat, [0, 0, -1]), [0, 0, -1]),
      });
    }
    this._rebuildControllersWorld();
  }

  _retransformControllers(xrRig) {
    for (const rec of this._trackedBySource.values()) {
      const worldMat = m4Mul(xrRig, rec.refMat);
      rec.worldMat = worldMat;
      rec.worldPos = [worldMat[12], worldMat[13], worldMat[14]];
      rec.worldQuat = quatFromM4(worldMat);
      rec.worldDir = v3Norm(m4TransformDir(worldMat, [0, 0, -1]), [0, 0, -1]);
    }
    this._rebuildControllersWorld();
  }

  _rebuildControllersWorld() {
    const out = [];
    for (const rec of this._trackedBySource.values()) {
      if (out.length >= 2) break;
      out.push({
        p: [rec.worldPos[0], rec.worldPos[1], rec.worldPos[2]],
        q: [rec.worldQuat[0], rec.worldQuat[1], rec.worldQuat[2], rec.worldQuat[3]],
        handedness: rec.handedness,
      });
    }
    this._controllersWorld = out;
  }

  _updateFlashlight() {
    const sources = (this._session && this._session.inputSources) || [];
    let rightSrc = null;
    for (const src of sources) {
      if (src && src.handedness === 'right') {
        rightSrc = src;
        break;
      }
    }
    if (!rightSrc) {
      this._flashTracked = false;
      this._flashBWasDown = false;
      return;
    }

    const rec = this._trackedBySource.get(rightSrc);
    if (rec) {
      this._flashTracked = true;
      this._flashPos = [rec.worldPos[0], rec.worldPos[1], rec.worldPos[2]];
      this._flashDir = [rec.worldDir[0], rec.worldDir[1], rec.worldDir[2]];
    } else {
      this._flashTracked = false;
    }

    // Oculus Touch / xr-standard right-hand mapping: buttons[4] = A, buttons[5] = B.
    const gp = rightSrc.gamepad;
    const bDown = Boolean(gp && gp.buttons && gp.buttons[5] && gp.buttons[5].pressed);
    if (bDown && !this._flashBWasDown) {
      this._flashlightOn = !this._flashlightOn;
      this._pulse(0.4, 30);
      if (this._onFlashlightChange) {
        this._onFlashlightChange(this.getFlashlightState());
      }
    }
    this._flashBWasDown = bDown;
  }

  _getRectWorldCorners() {
    const floorRig = this._getFloorRigMatrix();
    const pts = this._bounds && this._bounds.length >= 3 ? this._bounds : DEFAULT_BOUNDS;
    return pts.map((pt) => {
      const wp = m4TransformPoint(floorRig, [pt.x, FLOOR_GIZMO_Y, pt.z]);
      return [r3(wp[0]), r3(wp[1]), r3(wp[2])];
    });
  }

  _maybeBroadcastPose(nowMs) {
    if (!this._onPoseBroadcast || !this._headWorld) return;
    if (nowMs - this._lastPoseSentMs < this._poseIntervalMs) return;
    this._lastPoseSentMs = nowMs;

    const hp = this._headWorld.p;
    const hq = this._headWorld.q;
    const ctl = [null, null];
    for (let i = 0; i < 2; i++) {
      const c = this._controllersWorld[i];
      if (c && c.p) {
        ctl[i] = {
          p: [r3(c.p[0]), r3(c.p[1]), r3(c.p[2])],
          q: c.q ? [r3(c.q[0]), r3(c.q[1]), r3(c.q[2]), r3(c.q[3])] : undefined,
        };
      }
    }
    this._onPoseBroadcast({
      cmd: 'xr_pose',
      head: {
        p: [r3(hp[0]), r3(hp[1]), r3(hp[2])],
        q: [r3(hq[0]), r3(hq[1]), r3(hq[2]), r3(hq[3])],
      },
      ctl,
      rect: this._getRectWorldCorners(),
    });
  }

  _onXRFrame(time, frame) {
    const session = this._session;
    if (!session || !this._presenting) return;
    if (frame && frame.session && frame.session !== session) return;

    this._rafId = session.requestAnimationFrame(this._boundOnFrame);

    const nowMs = this._currentTimeMs(time);
    this._lastFrameTimeMs = nowMs;

    if (!frame || !this._refSpace || !this._baseLayer) return;

    let xrRig = this._getRigMatrix();
    this._sampleControllers(frame, xrRig);

    // Tier X1.5 grab-refine (mutually exclusive with X1 align capture).
    if (!this._align.active) {
      if (this._grabPending && !this._grab) {
        this._beginGrabRefine();
      } else if (this._grab && this._updateGrabRefine(xrRig)) {
        xrRig = this._getRigMatrix();
        this._retransformControllers(xrRig);
      }
    }

    this._updateFlashlight();

    const viewerPose = frame.getViewerPose(this._refSpace);
    if (!viewerPose) return;

    const headRefMat = matrixFromRigidTransform(viewerPose.transform);
    if (headRefMat) {
      const headWorldMat = m4Mul(xrRig, headRefMat);
      const headRef = [headRefMat[12], headRefMat[13], headRefMat[14]];
      const headWorld = [headWorldMat[12], headWorldMat[13], headWorldMat[14]];
      this._headWorld = {
        p: headWorld,
        q: quatFromM4(headWorldMat),
      };

      if (this._align.active) {
        const centroid = this._getSubjectCentroidWorld ? this._getSubjectCentroidWorld() : null;
        const headSkel = this._useSkeleton
          ? computeSkeletonHeadWorldXZ(
              this._getRawSkeletons ? this._getRawSkeletons() : null,
              this._getCaptureMat ? this._getCaptureMat() : null,
              nowMs,
            )
          : null;
        const sample = centroid
          ? { xrRef: headRef, xrWorld: headWorld, bodyWorld: centroid, headWorld: headSkel }
          : null;
        const st = this._align.tick(sample, nowMs);
        this._emitStatus(st.status, false);
      }
    } else if (this._align.active) {
      const st = this._align.tick(null, nowMs);
      this._emitStatus(st.status, false);
    }

    this._maybeBroadcastPose(nowMs);

    const baseLayer = this._baseLayer;
    const views = [];
    const rawViews = viewerPose.views || [];
    for (let i = 0; i < rawViews.length; i++) {
      const view = rawViews[i];
      const eyeRefMat = matrixFromRigidTransform(view.transform);
      if (!eyeRefMat || !view.projectionMatrix) continue;
      const worldFromEye = m4Mul(xrRig, eyeRefMat);
      const viewMat = m4InvertRigid(worldFromEye);
      const projMat = view.projectionMatrix instanceof Float32Array
        ? view.projectionMatrix
        : new Float32Array(view.projectionMatrix);
      const viewProj = m4Mul(projMat, viewMat);
      const vp = baseLayer.getViewport(view);
      if (!vp) continue;
      views.push({
        viewMat,
        projMat,
        viewProj,
        camPos: [worldFromEye[12], worldFromEye[13], worldFromEye[14]],
        viewport: { x: vp.x, y: vp.y, width: vp.width, height: vp.height },
        eye: view.eye || 'none',
      });
    }

    if (this._renderFrameCb && views.length > 0) {
      this._renderFrameCb(time, frame, views, baseLayer);
    }
  }

  /** Up to 2 tracked controller positions in world space (for particle repellers). */
  getRepellersWorld() {
    if (!this._presenting) return [];
    return this._controllersWorld.slice(0, 2).map((c) => [c.p[0], c.p[1], c.p[2]]);
  }

  /** State snapshot matching `Overlays.setLocalXrGizmo(state)`. */
  getGizmoState() {
    return {
      visible: true,
      presenting: this._presenting,
      offset: {
        x: this._offset.x,
        y: this._floorY + this._offset.y,
        z: this._offset.z,
        yaw: this._offset.yaw,
      },
      bounds: this._bounds ? this._bounds.map((p) => ({ x: p.x, z: p.z })) : null,
      head: this._presenting && this._headWorld
        ? { p: this._headWorld.p.slice(), q: this._headWorld.q.slice() }
        : null,
      controllers: this._presenting
        ? this._controllersWorld.map((c) => ({
            p: c.p.slice(),
            q: c.q ? c.q.slice() : null,
            handedness: c.handedness,
          }))
        : [],
      highlight: this._grab ? 'grab' : (this._align.active ? this._align.highlight : 'idle'),
      breadcrumbs: this._align.breadcrumbs.slice(),
    };
  }

  dispose() {
    if (this._session) {
      this.exit().catch(() => {});
    }
    this._renderFrameCb = null;
  }
}
