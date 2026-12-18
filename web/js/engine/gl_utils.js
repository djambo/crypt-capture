// Shared WebGL2 helpers: program compilation with line-numbered errors, cached uniforms,
// growable dynamic buffers, xy_table textures, and XR-safe ping-pong float FBOs.

export function compileShader(gl, type, source, label) {
  const sh = gl.createShader(type);
  gl.shaderSource(sh, source);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(sh) || 'unknown compile error';
    gl.deleteShader(sh);
    const numbered = source
      .split('\n')
      .map((line, i) => `${String(i + 1).padStart(4, ' ')}: ${line}`)
      .join('\n');
    throw new Error(`Shader compile failed [${label}]: ${log}\n${numbered}`);
  }
  return sh;
}

export function createProgram(gl, name, vsSrc, fsSrc) {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc, `${name}.vs`);
  let fs;
  try {
    fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc, `${name}.fs`);
  } catch (err) {
    gl.deleteShader(vs);
    throw err;
  }
  const prog = gl.createProgram();
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    const log = gl.getProgramInfoLog(prog) || 'unknown link error';
    gl.deleteProgram(prog);
    throw new Error(`Program link failed [${name}]: ${log}`);
  }
  const u = Object.create(null);
  const nUniforms = gl.getProgramParameter(prog, gl.ACTIVE_UNIFORMS);
  for (let i = 0; i < nUniforms; i++) {
    const info = gl.getActiveUniform(prog, i);
    if (!info) continue;
    const rawName = info.name;
    u[rawName] = gl.getUniformLocation(prog, rawName);
    if (rawName.endsWith('[0]')) {
      const base = rawName.slice(0, -3);
      u[base] = u[rawName];
    }
  }
  return { name, prog, u };
}

export function createDynamicBuffer(gl, target = gl.ARRAY_BUFFER) {
  return { buf: gl.createBuffer(), cap: 0, target };
}

export function uploadDynamicBuffer(gl, entry, typedArray, usage = gl.DYNAMIC_DRAW) {
  const target = entry.target || gl.ARRAY_BUFFER;
  gl.bindBuffer(target, entry.buf);
  const bytes = typedArray ? typedArray.byteLength : 0;
  if (bytes > entry.cap) {
    const nextCap = Math.max(bytes, Math.ceil(entry.cap * 1.35), 4096);
    gl.bufferData(target, nextCap, usage);
    entry.cap = nextCap;
  }
  if (bytes > 0) {
    gl.bufferSubData(target, 0, typedArray);
  }
}

export function deleteDynamicBuffer(gl, entry) {
  if (entry && entry.buf) {
    gl.deleteBuffer(entry.buf);
    entry.buf = null;
    entry.cap = 0;
  }
}

export function createFullscreenVao(gl) {
  // FULLSCREEN_VS synthesizes a fullscreen triangle from gl_VertexID (0, 1, 2).
  return gl.createVertexArray();
}

export const XY_INVALID_SENTINEL = 1e9;

/**
 * Pack an RGBA-layout `xyTable` (`Float32Array(w*h*4)` storing `[x, y, valid, 0]`)
 * into a 2-channel `Float32Array(w*h*2)` for `RG32F` upload, halving GPU VRAM
 * and vertex-fetch bandwidth. Invalid pixels (`valid < 0.5`) store `[1e9, 1e9]`.
 */
export function packXyTableRg32f(xyTable) {
  const w = xyTable.width | 0;
  const h = xyTable.height | 0;
  const n = w * h;
  if (xyTable.rg instanceof Float32Array && xyTable.rg.length === n * 2) {
    return xyTable.rg;
  }
  const src = xyTable.xy;
  const rg = new Float32Array(n * 2);
  if (src && src.length >= n * 4) {
    for (let i = 0; i < n; i++) {
      const i4 = i * 4;
      const i2 = i * 2;
      if (src[i4 + 2] >= 0.5 && Number.isFinite(src[i4]) && Number.isFinite(src[i4 + 1])) {
        rg[i2] = src[i4];
        rg[i2 + 1] = src[i4 + 1];
      } else {
        rg[i2] = XY_INVALID_SENTINEL;
        rg[i2 + 1] = XY_INVALID_SENTINEL;
      }
    }
  } else if (src && src.length >= n * 2) {
    rg.set(src.subarray(0, n * 2));
  } else {
    rg.fill(XY_INVALID_SENTINEL);
  }
  xyTable.rg = rg;
  return rg;
}

export function uploadXyTableTexture(gl, xyTable, existing = null) {
  const tex = existing ? existing.tex : gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
  const rg = packXyTableRg32f(xyTable);
  const useRg = gl.RG32F !== undefined && gl.RG !== undefined;
  gl.texImage2D(
    gl.TEXTURE_2D,
    0,
    useRg ? gl.RG32F : gl.RGBA32F,
    xyTable.width,
    xyTable.height,
    0,
    useRg ? gl.RG : gl.RGBA,
    gl.FLOAT,
    useRg ? rg : xyTable.xy
  );
  gl.bindTexture(gl.TEXTURE_2D, null);
  return { tex, width: xyTable.width, height: xyTable.height, format: useRg ? 'RG32F' : 'RGBA32F' };
}

/**
 * Explicitly restore canonical default opaque scene WebGL2 draw state without
 * issuing any synchronous `gl.getParameter` / `gl.isEnabled` readbacks.
 * Intentionally leaves `SCISSOR_TEST` and bound FBO/viewport untouched (XR-safe).
 */
export function restoreDefaultDrawState(gl) {
  const ONE = gl.ONE ?? 1;
  const ZERO = gl.ZERO ?? 0;
  const LESS = gl.LESS ?? 0x0201;
  if (typeof gl.bindVertexArray === 'function') gl.bindVertexArray(null);
  gl.disable(gl.BLEND);
  if (typeof gl.blendEquation === 'function') {
    gl.blendEquation(gl.FUNC_ADD ?? 0x8006);
  }
  if (typeof gl.blendFuncSeparate === 'function') {
    gl.blendFuncSeparate(ONE, ZERO, ONE, ZERO);
  } else if (typeof gl.blendFunc === 'function') {
    gl.blendFunc(ONE, ZERO);
  }
  gl.enable(gl.DEPTH_TEST);
  if (typeof gl.depthFunc === 'function') gl.depthFunc(LESS);
  gl.depthMask(true);
  if (gl.CULL_FACE !== undefined) gl.disable(gl.CULL_FACE);
  if (typeof gl.cullFace === 'function') gl.cullFace(gl.BACK ?? 0x0405);
  if (typeof gl.frontFace === 'function') gl.frontFace(gl.CCW ?? 0x0901);
}

export function createDataTexture(gl, width, height, internalFormat, format, type, data = null) {
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
  gl.texImage2D(gl.TEXTURE_2D, 0, internalFormat, width, height, 0, format, type, data);
  gl.bindTexture(gl.TEXTURE_2D, null);
  return tex;
}

/** Pick the best renderable RGBA float FBO format supported by this WebGL2 context. */
export function detectFloatRenderFormat(gl) {
  const hasFloat = Boolean(gl.getExtension('EXT_color_buffer_float'));
  if (hasFloat) {
    return { internalFormat: gl.RGBA32F, format: gl.RGBA, type: gl.FLOAT, isHalf: false };
  }
  const hasHalf = Boolean(gl.getExtension('EXT_color_buffer_half_float'));
  if (hasHalf) {
    return { internalFormat: gl.RGBA16F, format: gl.RGBA, type: gl.HALF_FLOAT, isHalf: true };
  }
  return null;
}

/** Convert a Float32Array to Uint16Array IEEE-754 half-floats (for RGBA16F-only GPUs). */
const _f32 = new Float32Array(1);
const _u32 = new Uint32Array(_f32.buffer);
export function floatToHalf(val) {
  _f32[0] = val;
  const x = _u32[0];
  const sign = (x >>> 16) & 0x8000;
  let exp = ((x >>> 23) & 0xff) - 127 + 15;
  let mant = x & 0x7fffff;
  if (exp <= 0) {
    if (exp < -10) return sign;
    mant = (mant | 0x800000) >>> (1 - exp);
    return sign | ((mant + 0x1000) >>> 13);
  }
  if (exp >= 31) {
    return sign | 0x7c00;
  }
  return sign | (exp << 10) | ((mant + 0x1000) >>> 13);
}

export function float32ToHalfArray(src, dst = null) {
  const out = dst && dst.length === src.length ? dst : new Uint16Array(src.length);
  for (let i = 0; i < src.length; i++) out[i] = floatToHalf(src[i]);
  return out;
}

/**
 * Create a ping-pong pair of renderable RGBA float FBOs (RGBA32F preferred, RGBA16F fallback).
 * Returns null if the context cannot render to float/half-float textures.
 * Always restores the caller's bound framebuffer (safe during WebXR sessions).
 */
export function createPingPongFbo(gl, width, height, initialFloat32 = null, fmt = null) {
  const chosen = fmt || detectFloatRenderFormat(gl);
  if (!chosen) return null;
  const prevFbo = gl.getParameter(gl.FRAMEBUFFER_BINDING);
  const uploadData = initialFloat32
    ? (chosen.isHalf ? float32ToHalfArray(initialFloat32) : initialFloat32)
    : null;

  const makeOne = () => {
    const tex = createDataTexture(
      gl, width, height, chosen.internalFormat, chosen.format, chosen.type, uploadData
    );
    const fbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
    if (status !== gl.FRAMEBUFFER_COMPLETE) {
      gl.deleteFramebuffer(fbo);
      gl.deleteTexture(tex);
      return null;
    }
    return { tex, fbo };
  };

  const a = makeOne();
  const b = a ? makeOne() : null;
  gl.bindFramebuffer(gl.FRAMEBUFFER, prevFbo);
  if (!a || !b) {
    if (a) { gl.deleteFramebuffer(a.fbo); gl.deleteTexture(a.tex); }
    return null;
  }

  return {
    width,
    height,
    fmt: chosen,
    read: a,
    write: b,
    swap() {
      const tmp = this.read;
      this.read = this.write;
      this.write = tmp;
    },
    uploadBoth(float32) {
      const data = chosen.isHalf ? float32ToHalfArray(float32) : float32;
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
      for (const side of (this.read === this.write ? [this.read] : [this.read, this.write])) {
        gl.bindTexture(gl.TEXTURE_2D, side.tex);
        gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, width, height, chosen.format, chosen.type, data);
      }
      gl.bindTexture(gl.TEXTURE_2D, null);
    },
    dispose() {
      for (const side of [this.read, this.write]) {
        if (side) {
          gl.deleteFramebuffer(side.fbo);
          gl.deleteTexture(side.tex);
        }
      }
      this.read = null;
      this.write = null;
    },
  };
}

/** Run a callback targeting an offscreen FBO while saving/restoring FBO, viewport, scissor, blend, depth. */
export function withOffscreenPass(gl, fbo, width, height, fn) {
  const prevFbo = gl.getParameter(gl.FRAMEBUFFER_BINDING);
  const prevVp = gl.getParameter(gl.VIEWPORT);
  const prevBlend = gl.isEnabled(gl.BLEND);
  const prevDepth = gl.isEnabled(gl.DEPTH_TEST);
  const prevScissor = gl.isEnabled(gl.SCISSOR_TEST);
  const prevCull = gl.isEnabled(gl.CULL_FACE);

  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
  gl.viewport(0, 0, width, height);
  gl.disable(gl.BLEND);
  gl.disable(gl.DEPTH_TEST);
  gl.disable(gl.SCISSOR_TEST);
  gl.disable(gl.CULL_FACE);
  try {
    fn();
  } finally {
    if (prevBlend) gl.enable(gl.BLEND);
    if (prevDepth) gl.enable(gl.DEPTH_TEST);
    if (prevScissor) gl.enable(gl.SCISSOR_TEST);
    if (prevCull) gl.enable(gl.CULL_FACE);
    gl.bindFramebuffer(gl.FRAMEBUFFER, prevFbo);
    gl.viewport(prevVp[0], prevVp[1], prevVp[2], prevVp[3]);
  }
}
