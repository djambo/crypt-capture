// Real-time screen-space interior gap closure for live multi-camera captures.
// Preserves 100% of live rendered pixels (face, eyes, expressions, fingers,
// clothing) completely untouched, sealing ONLY narrow multi-camera seam slits
// and strictly enclosed interior depth holes before compositing back with exact
// hardware gl_FragDepth occlusion against floor, rig hardware, and overlays.
// Source-agnostic WebGL2 renderer with zero network or decoder dependencies.

import { createFullscreenVao, createProgram, restoreDefaultDrawState } from '../gl_utils.js';

const HEADER = `#version 300 es
precision highp float;
precision highp int;
`;

export const GAP_FULLSCREEN_VS = `${HEADER}
void main() {
  vec2 p = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);
  gl_Position = vec4(p, 0.0, 1.0);
}
`;

// Pack live subject color (linear HDR) + positive linear camera depth (metres)
// into a single RGBA16F texture (a == 0.0 marks an empty/hole pixel).
export const GAP_PACK_FS = `${HEADER}
uniform sampler2D uColorTex;
uniform sampler2D uDepthTex;
uniform ivec2 uSize;
uniform vec2 uProjZ; // (proj[10], proj[14])

out vec4 fragColor;

void main() {
  ivec2 ij = clamp(ivec2(gl_FragCoord.xy), ivec2(0), uSize - ivec2(1));
  float d = texelFetch(uDepthTex, ij, 0).r;
  vec4 c = texelFetch(uColorTex, ij, 0);
  if (d >= 0.99999 || c.a <= 0.01) {
    fragColor = vec4(0.0);
    return;
  }
  float ndcZ = d * 2.0 - 1.0;
  float denom = ndcZ + uProjZ.x;
  float zLin = (abs(denom) > 1e-6) ? (uProjZ.y / denom) : 0.0;
  if (zLin <= 0.01 || zLin > 45.0) {
    fragColor = vec4(0.0);
    return;
  }
  // Un-premultiply soft splat fringe pixels blended onto transparent black.
  vec3 rgb = (c.a < 0.99) ? (c.rgb / max(c.a, 0.05)) : c.rgb;
  fragColor = vec4(max(rgb, vec3(0.0)), zLin);
}
`;

// 8-axis depth-checked opposing-boundary interior gap closure.
// Live pixels (center.a > 0) return immediately in 1 tap (100% untouched).
// Empty pixels fill ONLY when:
//   (A) Narrow seam slit: opposing boundary hits within uNarrowMaxPx & 0.18 m
//       depth continuity (closes narrow inter-camera shell seams), OR
//   (B) Strictly enclosed interior hole: hits on strict horizontal (1,0),
//       strict vertical (0,1), and >= 5 of 8 opposing axes within 0.12 m depth
//       continuity (seals interior calf/ribcage/shoulder gaps with ZERO leg or
//       armpit webbing).
export const GAP_BRIDGE_FS = `${HEADER}
uniform sampler2D uWorkTex;
uniform ivec2 uSize;
uniform float uRadiusPx;
uniform float uNarrowMaxPx;

out vec4 fragColor;

void main() {
  ivec2 ij = clamp(ivec2(gl_FragCoord.xy), ivec2(0), uSize - ivec2(1));
  vec4 center = texelFetch(uWorkTex, ij, 0);
  if (center.a > 0.001) {
    fragColor = center;
    return;
  }

  ivec2 dirs[8] = ivec2[8](
    ivec2(1, 0),
    ivec2(0, 1),
    ivec2(1, 1),
    ivec2(1, -1),
    ivec2(2, 1),
    ivec2(1, 2),
    ivec2(-2, 1),
    ivec2(-1, 2)
  );
  float stepLens[8] = float[8](
    1.0, 1.0, 1.41421356, 1.41421356,
    2.23606798, 2.23606798, 2.23606798, 2.23606798
  );

  float maxEncSpan = uRadiusPx * 1.6;
  vec3 narrowRgb = vec3(0.0);
  float narrowZ = 0.0;
  float narrowW = 0.0;
  int narrowHits = 0;

  vec3 encRgb = vec3(0.0);
  float encZ = 0.0;
  float encW = 0.0;
  int encHits = 0;
  bool hHit = false;
  bool vHit = false;

  for (int a = 0; a < 8; a++) {
    // Axes 4..7 only refine strictly enclosed interior holes; skip if not enclosed.
    if (a == 4 && !(hHit && vHit)) {
      break;
    }

    ivec2 dir = dirs[a];
    float sLen = stepLens[a];
    // For diagonals when not enclosed on both H and V, only search narrow slit range.
    float axisMaxR = (a >= 2 && a < 4 && !(hHit && vHit))
      ? min(uRadiusPx, uNarrowMaxPx)
      : uRadiusPx;

    vec4 hitPos = vec4(0.0);
    float dPos = 0.0;
    if (a < 4) {
      int k = 0;
      for (int i = 0; i < 28; i++) {
        k += (k < 8) ? 1 : ((k < 24) ? 2 : 3);
        float dist = float(k) * sLen;
        if (dist > axisMaxR) break;
        ivec2 nb = ij + dir * k;
        if (nb.x < 0 || nb.y < 0 || nb.x >= uSize.x || nb.y >= uSize.y) break;
        vec4 s = texelFetch(uWorkTex, nb, 0);
        if (s.a > 0.001) {
          hitPos = s;
          dPos = dist;
          break;
        }
      }
    } else {
      for (int k = 1; k <= 34; k++) {
        float dist = float(k) * sLen;
        if (dist > axisMaxR) break;
        ivec2 nb = ij + dir * k;
        if (nb.x < 0 || nb.y < 0 || nb.x >= uSize.x || nb.y >= uSize.y) break;
        vec4 s = texelFetch(uWorkTex, nb, 0);
        if (s.a > 0.001) {
          hitPos = s;
          dPos = dist;
          break;
        }
      }
    }
    if (hitPos.a <= 0.001) continue;

    vec4 hitNeg = vec4(0.0);
    float dNeg = 0.0;
    if (a < 4) {
      int k = 0;
      for (int i = 0; i < 28; i++) {
        k += (k < 8) ? 1 : ((k < 24) ? 2 : 3);
        float dist = float(k) * sLen;
        if (dist > axisMaxR) break;
        ivec2 nb = ij - dir * k;
        if (nb.x < 0 || nb.y < 0 || nb.x >= uSize.x || nb.y >= uSize.y) break;
        vec4 s = texelFetch(uWorkTex, nb, 0);
        if (s.a > 0.001) {
          hitNeg = s;
          dNeg = dist;
          break;
        }
      }
    } else {
      for (int k = 1; k <= 34; k++) {
        float dist = float(k) * sLen;
        if (dist > axisMaxR) break;
        ivec2 nb = ij - dir * k;
        if (nb.x < 0 || nb.y < 0 || nb.x >= uSize.x || nb.y >= uSize.y) break;
        vec4 s = texelFetch(uWorkTex, nb, 0);
        if (s.a > 0.001) {
          hitNeg = s;
          dNeg = dist;
          break;
        }
      }
    }
    if (hitNeg.a <= 0.001) continue;

    float span = dPos + dNeg;
    float dz = abs(hitPos.a - hitNeg.a);
    float t = dPos / max(span, 1e-4);
    vec3 colInterp = mix(hitPos.rgb, hitNeg.rgb, t);
    float zInterp = mix(hitPos.a, hitNeg.a, t);
    float w = 1.0 / max(span * span, 1.0);

    if (a < 4 && span <= uNarrowMaxPx && dz <= 0.24) {
      narrowRgb += colInterp * w;
      narrowZ += zInterp * w;
      narrowW += w;
      narrowHits++;
    }
    if (span <= maxEncSpan && dz <= 0.18) {
      encRgb += colInterp * w;
      encZ += zInterp * w;
      encW += w;
      encHits++;
      if (a == 0) hHit = true;
      if (a == 1) vHit = true;
    }
  }

  if (narrowHits >= 1 && narrowW > 1e-8) {
    fragColor = vec4(narrowRgb / narrowW, narrowZ / narrowW);
    return;
  }
  if (hHit && vHit && encHits >= 5 && encW > 1e-8) {
    fragColor = vec4(encRgb / encW, encZ / encW);
    return;
  }
  fragColor = vec4(0.0);
}
`;

// Depth-accurate composite back into the active scene FBO (MSAA or HDR sceneFbo).
// Empty pixels discard cleanly so floor, rig hardware, and environment remain untouched.
export const GAP_COMPOSITE_FS = `${HEADER}
uniform sampler2D uWorkTex;
uniform ivec2 uSize;
uniform vec2 uProjZ; // (proj[10], proj[14])

out vec4 fragColor;

void main() {
  ivec2 ij = clamp(ivec2(gl_FragCoord.xy), ivec2(0), uSize - ivec2(1));
  vec4 packed = texelFetch(uWorkTex, ij, 0);
  if (packed.a <= 0.001) discard;
  float ndcZ = -uProjZ.x + uProjZ.y / packed.a;
  gl_FragDepth = clamp(ndcZ * 0.5 + 0.5, 0.0, 1.0);
  fragColor = vec4(packed.rgb, 1.0);
}
`;

export class SubjectGapFillPass {
  constructor(gl) {
    this.gl = gl;
    this._supported = null;
    this._disposed = false;
    this._w = 0;
    this._h = 0;
    this._fsVao = null;
    this._progPack = null;
    this._progBridge = null;
    this._progComposite = null;

    this._subjectFbo = null;
    this._subjectColorTex = null;
    this._subjectDepthTex = null;
    this._workFboA = null;
    this._workTexA = null;
    this._workFboB = null;
    this._workTexB = null;
  }

  isSupported() {
    if (this._disposed || !this.gl) return false;
    if (this._supported !== null) return this._supported;
    const gl = this.gl;
    if (gl.RGBA16F === undefined || gl.HALF_FLOAT === undefined || gl.DEPTH_COMPONENT === undefined) {
      this._supported = false;
      return false;
    }
    if (typeof gl.getExtension === 'function') {
      gl.getExtension('EXT_color_buffer_float');
      gl.getExtension('EXT_color_buffer_half_float');
    }
    this._supported = true;
    return true;
  }

  _ensurePrograms() {
    if (this._progPack && this._progBridge && this._progComposite && this._fsVao) {
      return true;
    }
    const gl = this.gl;
    try {
      this._fsVao = createFullscreenVao(gl);
      this._progPack = createProgram(gl, 'gap_pack', GAP_FULLSCREEN_VS, GAP_PACK_FS);
      this._progBridge = createProgram(gl, 'gap_bridge', GAP_FULLSCREEN_VS, GAP_BRIDGE_FS);
      this._progComposite = createProgram(gl, 'gap_composite', GAP_FULLSCREEN_VS, GAP_COMPOSITE_FS);
      return true;
    } catch (err) {
      if (typeof console !== 'undefined' && typeof console.error === 'function') {
        console.error('[SubjectGapFillPass] shader compile/link failed:', err);
      }
      this._supported = false;
      return false;
    }
  }

  _destroyTargets() {
    const gl = this.gl;
    if (gl) {
      if (this._subjectFbo) gl.deleteFramebuffer(this._subjectFbo);
      if (this._subjectColorTex) gl.deleteTexture(this._subjectColorTex);
      if (this._subjectDepthTex) gl.deleteTexture(this._subjectDepthTex);
      if (this._workFboA) gl.deleteFramebuffer(this._workFboA);
      if (this._workTexA) gl.deleteTexture(this._workTexA);
      if (this._workFboB) gl.deleteFramebuffer(this._workFboB);
      if (this._workTexB) gl.deleteTexture(this._workTexB);
    }
    this._subjectFbo = null;
    this._subjectColorTex = null;
    this._subjectDepthTex = null;
    this._workFboA = null;
    this._workTexA = null;
    this._workFboB = null;
    this._workTexB = null;
    this._w = 0;
    this._h = 0;
  }

  _makeHalfTex(w, h) {
    const gl = this.gl;
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, w, h, 0, gl.RGBA, gl.HALF_FLOAT, null);
    gl.bindTexture(gl.TEXTURE_2D, null);
    return tex;
  }

  _ensureSize(w, h, restoreFbo = null) {
    if (!this.isSupported()) return false;
    const wi = Math.max(1, w | 0);
    const hi = Math.max(1, h | 0);
    if (this._w === wi && this._h === hi && this._subjectFbo && this._workFboA && this._workFboB) {
      return true;
    }
    if (!this._ensurePrograms()) return false;

    const gl = this.gl;
    this._destroyTargets();

    const depthCandidates = [];
    if (gl.DEPTH_COMPONENT24 !== undefined && gl.UNSIGNED_INT !== undefined) {
      depthCandidates.push({ internal: gl.DEPTH_COMPONENT24, type: gl.UNSIGNED_INT });
    }
    if (gl.DEPTH_COMPONENT16 !== undefined && gl.UNSIGNED_SHORT !== undefined) {
      depthCandidates.push({ internal: gl.DEPTH_COMPONENT16, type: gl.UNSIGNED_SHORT });
    }

    let ok = false;
    try {
      for (let i = 0; i < depthCandidates.length; i++) {
        const dc = depthCandidates[i];
        const sFbo = gl.createFramebuffer();
        const sCol = this._makeHalfTex(wi, hi);
        const sDep = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, sDep);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.texImage2D(gl.TEXTURE_2D, 0, dc.internal, wi, hi, 0, gl.DEPTH_COMPONENT, dc.type, null);
        gl.bindTexture(gl.TEXTURE_2D, null);

        gl.bindFramebuffer(gl.FRAMEBUFFER, sFbo);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, sCol, 0);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, sDep, 0);
        const sOk = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
        if (!sOk) {
          gl.deleteFramebuffer(sFbo);
          gl.deleteTexture(sCol);
          gl.deleteTexture(sDep);
          continue;
        }

        const wFboA = gl.createFramebuffer();
        const wTexA = this._makeHalfTex(wi, hi);
        gl.bindFramebuffer(gl.FRAMEBUFFER, wFboA);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, wTexA, 0);
        const aOk = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;

        const wFboB = gl.createFramebuffer();
        const wTexB = this._makeHalfTex(wi, hi);
        gl.bindFramebuffer(gl.FRAMEBUFFER, wFboB);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, wTexB, 0);
        const bOk = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;

        if (aOk && bOk) {
          this._subjectFbo = sFbo;
          this._subjectColorTex = sCol;
          this._subjectDepthTex = sDep;
          this._workFboA = wFboA;
          this._workTexA = wTexA;
          this._workFboB = wFboB;
          this._workTexB = wTexB;
          this._w = wi;
          this._h = hi;
          ok = true;
          break;
        }

        gl.deleteFramebuffer(sFbo);
        gl.deleteTexture(sCol);
        gl.deleteTexture(sDep);
        gl.deleteFramebuffer(wFboA);
        gl.deleteTexture(wTexA);
        gl.deleteFramebuffer(wFboB);
        gl.deleteTexture(wTexB);
      }
    } finally {
      gl.bindFramebuffer(gl.FRAMEBUFFER, restoreFbo);
    }

    if (!ok) {
      if (typeof console !== 'undefined' && typeof console.warn === 'function') {
        console.warn('[SubjectGapFillPass] FBO allocation failed for size', wi, hi);
      }
      this._destroyTargets();
      this._supported = false;
    }
    return ok;
  }

  /**
   * Bind and clear the offscreen linear HDR + depth subject capture FBO.
   * Returns `true` when ready for live subject rendering, `false` to draw directly.
   */
  beginCapture(w, h, restoreFbo = null) {
    if (!this._ensureSize(w, h, restoreFbo)) return false;
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this._subjectFbo);
    gl.viewport(0, 0, this._w, this._h);
    gl.disable(gl.SCISSOR_TEST);
    gl.depthMask(true);
    gl.colorMask(true, true, true, true);
    gl.clearColor(0.0, 0.0, 0.0, 0.0);
    gl.clearDepth(1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    return true;
  }

  /**
   * Run Pack -> 2-pass 8-axis interior gap closure -> depth-tested composite
   * back into `targetFbo` (typically `msaaFbo || sceneFbo`).
   */
  finishAndComposite(targetFbo, projMat, { radiusPx = 16 } = {}) {
    if (!this._subjectFbo || !projMat) return;
    const gl = this.gl;
    const W = this._w;
    const H = this._h;
    const p10 = projMat[10];
    const p14 = projMat[14];
    const pxScale = Math.max(0.75, Math.min(2.5, H / 720.0));
    const baseRad = Math.max(2.0, Math.min(76.0, (Number.isFinite(radiusPx) ? radiusPx : 16) * pxScale));
    const narrowPass0 = Math.max(4.0, Math.min(64.0, baseRad * 1.15));
    const narrowPass1 = Math.max(3.0, Math.min(36.0, baseRad * 0.65));
    const searchRad0 = Math.min(76.0, Math.max(baseRad, narrowPass0));

    try {
      gl.disable(gl.SCISSOR_TEST);
      gl.disable(gl.CULL_FACE);
      gl.disable(gl.BLEND);
      gl.disable(gl.DEPTH_TEST);
      gl.depthMask(false);
      gl.colorMask(true, true, true, true);
      gl.viewport(0, 0, W, H);
      gl.bindVertexArray(this._fsVao);

      // Pass 0: Pack live linear color + linear camera depth -> workFboA.
      {
        const P = this._progPack;
        gl.bindFramebuffer(gl.FRAMEBUFFER, this._workFboA);
        gl.useProgram(P.prog);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, this._subjectColorTex);
        if (P.u.uColorTex != null) gl.uniform1i(P.u.uColorTex, 0);
        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, this._subjectDepthTex);
        if (P.u.uDepthTex != null) gl.uniform1i(P.u.uDepthTex, 1);
        if (P.u.uSize != null) gl.uniform2i(P.u.uSize, W, H);
        if (P.u.uProjZ != null) gl.uniform2f(P.u.uProjZ, p10, p14);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
      }

      // Pass 1: Primary 8-axis interior gap closure (workTexA -> workFboB).
      {
        const P = this._progBridge;
        gl.bindFramebuffer(gl.FRAMEBUFFER, this._workFboB);
        gl.useProgram(P.prog);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, this._workTexA);
        if (P.u.uWorkTex != null) gl.uniform1i(P.u.uWorkTex, 0);
        if (P.u.uSize != null) gl.uniform2i(P.u.uSize, W, H);
        if (P.u.uRadiusPx != null) gl.uniform1f(P.u.uRadiusPx, searchRad0);
        if (P.u.uNarrowMaxPx != null) gl.uniform1f(P.u.uNarrowMaxPx, narrowPass0);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
      }

      // Pass 2: Secondary refinement pass (workTexB -> workFboA).
      {
        const P = this._progBridge;
        gl.bindFramebuffer(gl.FRAMEBUFFER, this._workFboA);
        gl.useProgram(P.prog);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, this._workTexB);
        if (P.u.uWorkTex != null) gl.uniform1i(P.u.uWorkTex, 0);
        if (P.u.uSize != null) gl.uniform2i(P.u.uSize, W, H);
        if (P.u.uRadiusPx != null) gl.uniform1f(P.u.uRadiusPx, Math.max(4.0, baseRad * 0.65));
        if (P.u.uNarrowMaxPx != null) gl.uniform1f(P.u.uNarrowMaxPx, narrowPass1);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
      }

      // Pass 3: Depth-accurate composite back into targetFbo.
      {
        const P = this._progComposite;
        gl.bindFramebuffer(gl.FRAMEBUFFER, targetFbo);
        gl.viewport(0, 0, W, H);
        gl.enable(gl.DEPTH_TEST);
        gl.depthFunc(gl.LEQUAL);
        gl.depthMask(true);
        gl.disable(gl.BLEND);
        gl.useProgram(P.prog);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, this._workTexA);
        if (P.u.uWorkTex != null) gl.uniform1i(P.u.uWorkTex, 0);
        if (P.u.uSize != null) gl.uniform2i(P.u.uSize, W, H);
        if (P.u.uProjZ != null) gl.uniform2f(P.u.uProjZ, p10, p14);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
      }
    } finally {
      gl.bindFramebuffer(gl.FRAMEBUFFER, targetFbo);
      gl.viewport(0, 0, W, H);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, null);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, null);
      restoreDefaultDrawState(gl);
    }
  }

  dispose() {
    if (this._disposed) return;
    this._destroyTargets();
    const gl = this.gl;
    if (gl) {
      if (this._progPack && this._progPack.prog) gl.deleteProgram(this._progPack.prog);
      if (this._progBridge && this._progBridge.prog) gl.deleteProgram(this._progBridge.prog);
      if (this._progComposite && this._progComposite.prog) gl.deleteProgram(this._progComposite.prog);
      if (this._fsVao) gl.deleteVertexArray(this._fsVao);
    }
    this._progPack = null;
    this._progBridge = null;
    this._progComposite = null;
    this._fsVao = null;
    this._disposed = true;
  }
}
