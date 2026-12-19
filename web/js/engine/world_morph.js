// Progressive room-transformation controller (World Morph).
// Drives radial wave transitions in EnvironmentLayer shaders around the subject's
// feet so the surrounding room morphs while the live capture stays physically grounded.
// Zero per-frame allocations; zero external dependencies.

import { clamp } from './math3d.js';

export const WORLD_MORPH_PRESET_NAMES = Object.freeze([
  'real',
  'obsidian',
  'blueprint',
  'void',
  'mist',
]);

export const WORLD_MORPH_PRESET_IDS = Object.freeze({
  real: 0,
  obsidian: 1,
  blueprint: 2,
  void: 3,
  mist: 4,
});

export const WORLD_MORPH_PRESETS = Object.freeze({
  real: Object.freeze({
    id: 0,
    name: 'real',
    label: 'Real',
    description: 'Natural captured room',
    waveColor: Object.freeze([0.38, 0.84, 1.0]),
    roomDim: 1.0,
    floorGlow: 0.0,
  }),
  obsidian: Object.freeze({
    id: 1,
    name: 'obsidian',
    label: 'Obsidian',
    description: 'Dark specular basalt monolith',
    waveColor: Object.freeze([0.92, 0.64, 0.28]),
    roomDim: 0.42,
    floorGlow: 0.25,
  }),
  blueprint: Object.freeze({
    id: 2,
    name: 'blueprint',
    label: 'Blueprint',
    description: 'Architectural glowing wireframe contours',
    waveColor: Object.freeze([0.16, 0.78, 1.0]),
    roomDim: 0.72,
    floorGlow: 0.65,
  }),
  void: Object.freeze({
    id: 3,
    name: 'void',
    label: 'Void',
    description: 'Deep starfield void with floor contact glow',
    waveColor: Object.freeze([0.55, 0.45, 1.0]),
    roomDim: 0.14,
    floorGlow: 0.85,
  }),
  mist: Object.freeze({
    id: 4,
    name: 'mist',
    label: 'Mist',
    description: 'Ethereal translucent point mist',
    waveColor: Object.freeze([0.45, 0.96, 0.82]),
    roomDim: 0.62,
    floorGlow: 0.40,
  }),
});

/** Normalize a preset name to a valid World Morph preset, or null if invalid. */
export function normalizeWorldMorphPreset(name) {
  if (typeof name !== 'string') return null;
  const key = name.trim().toLowerCase();
  return Object.prototype.hasOwnProperty.call(WORLD_MORPH_PRESET_IDS, key) ? key : null;
}

function readOriginXZ(originXZ, fallbackX, fallbackZ) {
  if (!originXZ) return [fallbackX, fallbackZ];
  if (Array.isArray(originXZ) || ArrayBuffer.isView(originXZ)) {
    if (originXZ.length >= 2 && Number.isFinite(originXZ[0]) && Number.isFinite(originXZ[1])) {
      return [originXZ[0], originXZ[1]];
    }
    return [fallbackX, fallbackZ];
  }
  if (typeof originXZ === 'object') {
    const x = Number.isFinite(originXZ.x) ? originXZ.x : fallbackX;
    const z = Number.isFinite(originXZ.z) ? originXZ.z : fallbackZ;
    return [x, z];
  }
  return [fallbackX, fallbackZ];
}

// Smooth cubic ease-out: 0 at p=0, 1 at p=1, strictly monotonic.
function easeOutCubic(p) {
  const inv = 1.0 - clamp(p, 0.0, 1.0);
  return 1.0 - inv * inv * inv;
}

export class WorldMorphController {
  constructor(opts = {}) {
    const initName = normalizeWorldMorphPreset(opts.initialPreset) || 'real';
    const [ox, oz] = readOriginXZ(opts.originXZ, 0.0, 0.0);

    this._maxRadius = Number.isFinite(opts.maxRadius) && opts.maxRadius > 0.5 ? opts.maxRadius : 14.0;
    this._waveDurationSec = Number.isFinite(opts.waveDurationSec) && opts.waveDurationSec > 0.05
      ? opts.waveDurationSec
      : 1.65;
    this._waveWidth = Number.isFinite(opts.waveWidth) && opts.waveWidth > 0.05 ? opts.waveWidth : 0.85;

    this._preset = initName;
    this._prevPreset = initName;
    this._morphAmount = Number.isFinite(opts.morphAmount) ? clamp(opts.morphAmount, 0.0, 1.0) : 1.0;
    this._originX = ox;
    this._originZ = oz;
    this._waveProgress = 1.0;
    this._waveRadius = this._maxRadius;
    this._transitioning = false;

    // Pre-allocated flat GLSL uniform struct (reused every frame, zero allocations).
    this._uniforms = {
      presetId: WORLD_MORPH_PRESET_IDS[initName],
      prevPresetId: WORLD_MORPH_PRESET_IDS[initName],
      waveRadius: this._maxRadius,
      waveWidth: this._waveWidth,
      waveProgress: 1.0,
      morphAmount: this._morphAmount,
      originX: this._originX,
      originZ: this._originZ,
      transitioning: false,
    };
  }

  _syncUniforms() {
    const u = this._uniforms;
    u.presetId = WORLD_MORPH_PRESET_IDS[this._preset];
    u.prevPresetId = WORLD_MORPH_PRESET_IDS[this._prevPreset];
    u.waveRadius = this._waveRadius;
    u.waveWidth = this._waveWidth;
    u.waveProgress = this._waveProgress;
    u.morphAmount = this._morphAmount;
    u.originX = this._originX;
    u.originZ = this._originZ;
    u.transitioning = this._transitioning;
    return u;
  }

  /**
   * Switch room preset and launch a radial morph wave outward from originXZ.
   * Returns true if the preset name was valid.
   */
  setPreset(name, originXZ = null, opts = null) {
    const next = normalizeWorldMorphPreset(name);
    if (!next) return false;

    if (originXZ !== null && originXZ !== undefined) {
      const [ox, oz] = readOriginXZ(originXZ, this._originX, this._originZ);
      this._originX = ox;
      this._originZ = oz;
    }

    const instant = Boolean(opts && opts.instant);
    const force = Boolean(opts && opts.force);

    if (next === this._preset && !force) {
      if (instant) {
        this._prevPreset = next;
        this._waveProgress = 1.0;
        this._waveRadius = this._maxRadius;
        this._transitioning = false;
      }
      this._syncUniforms();
      return true;
    }

    if (instant) {
      this._prevPreset = next;
      this._preset = next;
      this._waveProgress = 1.0;
      this._waveRadius = this._maxRadius;
      this._transitioning = false;
      this._syncUniforms();
      return true;
    }

    // If interrupting an early wave (< 25%), keep the prior visual state to avoid flashing.
    if (!this._transitioning || this._waveProgress >= 0.25) {
      this._prevPreset = this._preset;
    }
    this._preset = next;
    this._waveProgress = 0.0;
    this._waveRadius = 0.0;
    this._transitioning = true;
    this._syncUniforms();
    return true;
  }

  getPreset() {
    return this._preset;
  }

  getPrevPreset() {
    return this._prevPreset;
  }

  getPresetConfig(name = this._preset) {
    const key = normalizeWorldMorphPreset(name) || this._preset;
    return WORLD_MORPH_PRESETS[key];
  }

  setMorphAmount(v) {
    if (!Number.isFinite(v)) return;
    this._morphAmount = clamp(v, 0.0, 1.0);
    this._uniforms.morphAmount = this._morphAmount;
  }

  getMorphAmount() {
    return this._morphAmount;
  }

  setOrigin(originXZ) {
    const [ox, oz] = readOriginXZ(originXZ, this._originX, this._originZ);
    this._originX = ox;
    this._originZ = oz;
    this._uniforms.originX = ox;
    this._uniforms.originZ = oz;
  }

  getWaveProgress() {
    return this._waveProgress;
  }

  isTransitioning() {
    return this._transitioning;
  }

  /** Return the current flat uniform struct without advancing time. */
  getUniforms() {
    return this._syncUniforms();
  }

  /** Advance the radial wave animation by dtSec and return the flat GLSL uniform struct. */
  update(dtSec) {
    const dt = Number.isFinite(dtSec) ? clamp(dtSec, 0.0, 0.25) : 0.0;
    if (this._transitioning && dt > 0.0) {
      this._waveProgress = clamp(this._waveProgress + dt / this._waveDurationSec, 0.0, 1.0);
      this._waveRadius = this._maxRadius * easeOutCubic(this._waveProgress);
      if (this._waveProgress >= 1.0) {
        this._waveProgress = 1.0;
        this._waveRadius = this._maxRadius;
        this._prevPreset = this._preset;
        this._transitioning = false;
      }
    }
    return this._syncUniforms();
  }

  /** Immediately snap back to the natural 'real' room preset. */
  reset() {
    this._preset = 'real';
    this._prevPreset = 'real';
    this._waveProgress = 1.0;
    this._waveRadius = this._maxRadius;
    this._transitioning = false;
    return this._syncUniforms();
  }
}
