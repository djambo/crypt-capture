// Zero-dependency WebSocket + HTTP client for the crypt-capture preview relay
// (see docs/preview_protocol.md).
//
// Features:
// - Same-origin default WS URL derivation (`defaultWsUrl`) with `?ws=` override
//   and HTTP base derivation (`wsUrlToHttpBase`).
// - Exponential-backoff reconnect (default 500 ms -> 4000 ms cap), canceled
//   cleanly on `disconnect()`, with generation tokens that ignore stale socket
//   events after reconnect/disconnect.
// - Latest-frame-per-sensor mailbox (`enqueue` / `drainLatestFrames`) using
//   cheap `peekHeader` so slow renders never queue up stale frames, plus
//   always-on `onRawFrame(sensorId, arrayBuffer, header)` for arrival-driven
//   environment-plate freeze and optional `onFrame(rawBuffer, parsedFrame)`
//   when `autoParse: true`.
// - Per-sensor and aggregate sliding-window receive FPS and KB/s (KiB/s) stats,
//   emitting `onStats` at ~2 Hz and resetting a sensor's FPS to 0 after ~1.5 s
//   of silence so `node_admin` recovery detection observes 0 -> >0.
// - 4 s command watchdog (`watchdogKey`), auto-cleared on matching downstream
//   `calib_status`, `rig_poses`, `record_status`, `recordings`, or `cmd_error`.
// - Injectable `WebSocketImpl`, `fetchImpl`, `now`, and timer functions for
//   deterministic Node testing.

import { CpvScratchPool, parseFrame, peekHeader } from './cpv.js';

const DEFAULT_RECONNECT_MIN_MS = 500;
const DEFAULT_RECONNECT_MAX_MS = 4000;
const DEFAULT_STATS_INTERVAL_MS = 500;
const DEFAULT_STATS_WINDOW_MS = 1500;
const DEFAULT_SENSOR_SILENCE_MS = 1500;
const DEFAULT_WATCHDOG_TIMEOUT_MS = 4000;
const MIN_RATE_SPAN_MS = 500;

const CALIB_KEYS = new Set([
  'calib',
  'calib_status',
  'calibrate_rough',
  'calibrate_fine',
  'calibrate_floor',
  'clear_rig_calib',
]);
const CALIB_CMDS = new Set([
  'calibrate_rough',
  'calibrate_fine',
  'calibrate_floor',
  'clear_rig_calib',
]);

const RIG_KEYS = new Set([
  'rig',
  'rig_poses',
  'calib',
  'reload_rig_calib',
  'clear_rig_calib',
]);
const RIG_CMDS = new Set([
  'reload_rig_calib',
  'clear_rig_calib',
  'calibrate_rough',
  'calibrate_fine',
  'calibrate_floor',
]);

const RECORD_KEYS = new Set([
  'record',
  'record_status',
  'record_start',
  'record_stop',
]);
const RECORD_CMDS = new Set(['record_start', 'record_stop']);

const RECORDINGS_KEYS = new Set([
  'recordings',
  'list_recordings',
  'delete_recording',
]);
const RECORDINGS_CMDS = new Set(['list_recordings', 'delete_recording']);

const AVATARS_KEYS = new Set([
  'avatars',
  'list_avatars',
  'delete_avatar',
]);
const AVATARS_CMDS = new Set(['list_avatars', 'delete_avatar']);

const AVATAR_STATUS_KEYS = new Set([
  'avatar_status',
  'fit_avatar',
]);
const AVATAR_STATUS_CMDS = new Set(['fit_avatar']);

function defaultNow() {
  if (typeof performance !== 'undefined' && typeof performance.now === 'function') {
    return performance.now();
  }
  return Date.now();
}

/**
 * Derive the default relay WebSocket URL from a `Location`-like object
 * (same-origin host and port, `wss://` on `https:`), honoring `?ws=` override.
 */
export function defaultWsUrl(locationObj = globalThis.location) {
  if (!locationObj) return 'ws://localhost:8080';
  if (typeof locationObj.search === 'string' && locationObj.search.length > 0) {
    const override = new URLSearchParams(locationObj.search).get('ws');
    if (override && override.trim()) {
      return override.trim();
    }
  }
  const scheme = locationObj.protocol === 'https:' ? 'wss' : 'ws';
  const host =
    locationObj.host ||
    (locationObj.hostname
      ? `${locationObj.hostname}${locationObj.port ? `:${locationObj.port}` : ''}`
      : 'localhost:8080');
  return `${scheme}://${host}`;
}

/**
 * Convert a `ws://` or `wss://` URL to its `http://` or `https://` base URL,
 * stripping any query string, fragment, and trailing slashes.
 */
export function wsUrlToHttpBase(wsUrl) {
  if (!wsUrl || typeof wsUrl !== 'string') return '';
  const trimmed = wsUrl.trim();
  if (!trimmed) return '';
  try {
    const u = new URL(trimmed);
    let proto = u.protocol;
    if (proto === 'ws:') proto = 'http:';
    else if (proto === 'wss:') proto = 'https:';
    const path = u.pathname.replace(/\/+$/, '');
    return `${proto}//${u.host}${path}`;
  } catch {
    return trimmed
      .replace(/^wss:/i, 'https:')
      .replace(/^ws:/i, 'http:')
      .split(/[?#]/, 1)[0]
      .replace(/\/+$/, '');
  }
}

export class RelayClient {
  /**
   * @param {object} [callbacks] Event callbacks (and optional config keys).
   * @param {object} [options] Optional runtime overrides (`WebSocketImpl`,
   *   `fetchImpl`, `autoParse`, `httpBase`, `reconnectMinMs`, `reconnectMaxMs`,
   *   `statsIntervalMs`, `statsWindowMs`, `sensorSilenceMs`,
   *   `watchdogTimeoutMs`, `now`, `setTimeoutImpl`, `clearTimeoutImpl`,
   *   `setIntervalImpl`, `clearIntervalImpl`).
   */
  constructor(callbacks = {}, options = {}) {
    const cfg = { ...(callbacks || {}), ...(options || {}) };

    this._onStateChange = cfg.onStateChange || null;
    this._onRawFrame = cfg.onRawFrame || null;
    this._onFrame = cfg.onFrame || null;
    this._onSensorCalib = cfg.onSensorCalib || null;
    this._onRigPoses = cfg.onRigPoses || null;
    this._onCalibStatus = cfg.onCalibStatus || null;
    this._onSkeleton = cfg.onSkeleton || null;
    this._onRecordStatus = cfg.onRecordStatus || null;
    this._onRecordings = cfg.onRecordings || null;
    this._onAvatars = cfg.onAvatars || null;
    this._onAvatarStatus = cfg.onAvatarStatus || null;
    this._onNodeStatus = cfg.onNodeStatus || null;
    this._onSyncRestartStatus = cfg.onSyncRestartStatus || null;
    this._onRelayState = cfg.onRelayState || null;
    this._onXrPose = cfg.onXrPose || null;
    this._onMotionBranch = cfg.onMotionBranch || null;
    this._onCmdError = cfg.onCmdError || null;
    this._onWatchdogTimeout = cfg.onWatchdogTimeout || null;
    this._onStats = cfg.onStats || null;

    this._autoParse = Boolean(cfg.autoParse);
    this._WebSocketImpl = cfg.WebSocketImpl || null;
    this._fetchImpl = cfg.fetchImpl || null;
    this._now = cfg.now || defaultNow;
    this._setTimeout = cfg.setTimeoutImpl || ((fn, ms) => globalThis.setTimeout(fn, ms));
    this._clearTimeout = cfg.clearTimeoutImpl || ((id) => globalThis.clearTimeout(id));
    this._setInterval = cfg.setIntervalImpl || ((fn, ms) => globalThis.setInterval(fn, ms));
    this._clearInterval = cfg.clearIntervalImpl || ((id) => globalThis.clearInterval(id));

    this._reconnectMinMs = cfg.reconnectMinMs ?? DEFAULT_RECONNECT_MIN_MS;
    this._reconnectMaxMs = cfg.reconnectMaxMs ?? DEFAULT_RECONNECT_MAX_MS;
    this._statsIntervalMs = cfg.statsIntervalMs ?? DEFAULT_STATS_INTERVAL_MS;
    this._statsWindowMs = cfg.statsWindowMs ?? DEFAULT_STATS_WINDOW_MS;
    this._sensorSilenceMs = cfg.sensorSilenceMs ?? DEFAULT_SENSOR_SILENCE_MS;
    this._watchdogTimeoutMs = cfg.watchdogTimeoutMs ?? DEFAULT_WATCHDOG_TIMEOUT_MS;

    this._url = '';
    this._httpBase = cfg.httpBase ? String(cfg.httpBase).replace(/\/+$/, '') : '';
    this._state = 'disconnected';
    this._ws = null;
    this._gen = 0;
    this._shouldReconnect = false;
    this._reconnectAttempt = 0;
    this._reconnectTimer = null;
    this._statsTimer = null;

    this._mailbox = new Map(); // sensorId -> { buffer, header, parsed, arrivedMs }
    this._mailboxFirstEnqueueMs = 0;
    this._frameBuckets = new Map(); // frameId -> { arrivedMs, entries: Map<sid, entry> }
    this._cpvPool = new CpvScratchPool(4);
    this._watchdogs = new Map(); // key -> { timer, cmd, cmdObj }

    this._sensorStats = new Map(); // sensorId -> stats record
    this._totalFrames = 0;
    this._totalBytes = 0;
    this._droppedFrames = 0;
  }

  getState() {
    return this._state;
  }

  getUrl() {
    return this._url;
  }

  getHttpBase() {
    return this._httpBase;
  }

  _setState(next, info = {}) {
    const changed = this._state !== next;
    this._state = next;
    if (changed && typeof this._onStateChange === 'function') {
      this._onStateChange(next, info);
    } else if (!changed && next === 'reconnecting' && typeof this._onStateChange === 'function') {
      // Notify subsequent backoff attempts so UI can show updated retry count/delay.
      this._onStateChange(next, info);
    }
  }

  _closeCurrentSocket() {
    const ws = this._ws;
    this._ws = null;
    if (ws) {
      ws.onopen = null;
      ws.onmessage = null;
      ws.onerror = null;
      ws.onclose = null;
      try {
        ws.close();
      } catch {
        // Ignore close errors on already-closed or failing sockets.
      }
    }
  }

  _cancelReconnect() {
    if (this._reconnectTimer !== null) {
      this._clearTimeout(this._reconnectTimer);
      this._reconnectTimer = null;
    }
  }

  _startStatsTimer() {
    if (this._statsTimer !== null || !(this._statsIntervalMs > 0)) return;
    if (typeof this._onStats !== 'function') return;
    const id = this._setInterval(() => {
      if (typeof this._onStats === 'function') {
        this._onStats(this.getStats());
      }
    }, this._statsIntervalMs);
    if (id && typeof id.unref === 'function') id.unref();
    this._statsTimer = id;
  }

  _stopStatsTimer() {
    if (this._statsTimer !== null) {
      this._clearInterval(this._statsTimer);
      this._statsTimer = null;
    }
  }

  connect(wsUrl) {
    const url = wsUrl || this._url || defaultWsUrl();
    const urlChanged = this._url !== '' && this._url !== url;

    this._gen++;
    this._cancelReconnect();
    this._closeCurrentSocket();
    this._clearAllWatchdogs();
    this._mailbox.clear();
    if (urlChanged) {
      this.resetStats();
    }

    this._url = url;
    this._httpBase = wsUrlToHttpBase(url);
    this._shouldReconnect = true;
    this._reconnectAttempt = 0;

    this._setState('connecting', { url });
    this._startStatsTimer();
    this._openSocket();
  }

  disconnect() {
    this._shouldReconnect = false;
    this._gen++;
    this._cancelReconnect();
    this._stopStatsTimer();
    this._clearAllWatchdogs();
    this._closeCurrentSocket();
    this._mailbox.clear();
    this._mailboxFirstEnqueueMs = 0;
    this._frameBuckets.clear();
    this._cpvPool.clear();
    this._setState('disconnected', { url: this._url });
  }

  dispose() {
    this.disconnect();
  }

  _openSocket() {
    const WS = this._WebSocketImpl || globalThis.WebSocket;
    if (!WS) {
      this._shouldReconnect = false;
      this._stopStatsTimer();
      this._setState('disconnected', { url: this._url });
      throw new Error('WebSocket is not available in this environment');
    }

    const gen = ++this._gen;
    let ws;
    try {
      ws = new WS(this._url);
    } catch {
      this._scheduleReconnect(gen, null);
      return;
    }

    ws.binaryType = 'arraybuffer';
    this._ws = ws;

    ws.onopen = () => {
      if (gen !== this._gen || this._ws !== ws) return;
      this._reconnectAttempt = 0;
      this._setState('connected', { url: this._url });
    };

    ws.onmessage = (event) => {
      if (gen !== this._gen || this._ws !== ws) return;
      const data = event ? event.data : null;
      if (typeof data === 'string') {
        this._handleText(data);
      } else if (data instanceof ArrayBuffer) {
        this.enqueue(data);
      } else if (ArrayBuffer.isView(data)) {
        const ab =
          data.byteOffset === 0 && data.byteLength === data.buffer.byteLength &&
          data.buffer instanceof ArrayBuffer
            ? data.buffer
            : data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength);
        this.enqueue(ab);
      }
    };

    ws.onerror = () => {
      if (gen !== this._gen || this._ws !== ws) return;
      try {
        ws.close();
      } catch {
        // Ignore close errors.
      }
    };

    ws.onclose = (event) => {
      if (gen !== this._gen || this._ws !== ws) return;
      this._ws = null;
      this._clearAllWatchdogs();
      if (this._shouldReconnect) {
        this._scheduleReconnect(gen, event);
      } else {
        this._setState('disconnected', {
          url: this._url,
          code: event && event.code,
          reason: event && event.reason,
        });
      }
    };
  }

  _scheduleReconnect(gen, event) {
    if (!this._shouldReconnect || gen !== this._gen) return;
    this._cancelReconnect();
    const attempt = this._reconnectAttempt++;
    const delayMs = Math.min(
      this._reconnectMaxMs,
      this._reconnectMinMs * Math.pow(2, attempt)
    );
    this._setState('reconnecting', {
      url: this._url,
      attempt: attempt + 1,
      delayMs,
      code: event && event.code,
      reason: event && event.reason,
    });
    const timer = this._setTimeout(() => {
      this._reconnectTimer = null;
      if (!this._shouldReconnect || gen !== this._gen) return;
      this._openSocket();
    }, delayMs);
    if (timer && typeof timer.unref === 'function') timer.unref();
    this._reconnectTimer = timer;
  }

  /**
   * Enqueue a raw binary `CPV1`/`CPV2`/`CPV3` `ArrayBuffer` into the
   * latest-frame-per-sensor mailbox, record receive stats, and invoke
   * `onRawFrame` (plus `onFrame` when `autoParse: true`).
   * Returns the peeked header, or `null` if the buffer is not a valid CPV frame.
   */
  enqueue(arrayBuffer) {
    const header = peekHeader(arrayBuffer);
    if (!header) return null;

    const sid = header.sensorId;
    const nowMs = this._now();
    const bytes = arrayBuffer.byteLength;
    const hadUnread = this._mailbox.has(sid);

    let rec = this._sensorStats.get(sid);
    if (!rec) {
      rec = {
        samples: [],
        streamStartMs: nowMs,
        lastSeenMs: nowMs,
        totalFrames: 0,
        totalBytes: 0,
        lastCount: header.count,
        lastMagic: header.magic,
        lastFrameId: header.frameId,
        dropped: 0,
      };
      this._sensorStats.set(sid, rec);
    } else if (nowMs - rec.lastSeenMs >= this._sensorSilenceMs) {
      rec.samples.length = 0;
      rec.streamStartMs = nowMs;
    }

    rec.samples.push({ t: nowMs, bytes });
    this._pruneSamples(rec.samples, nowMs);
    rec.lastSeenMs = nowMs;
    rec.totalFrames++;
    rec.totalBytes += bytes;
    rec.lastCount = header.count;
    rec.lastMagic = header.magic;
    rec.lastFrameId = header.frameId;
    this._totalFrames++;
    this._totalBytes += bytes;

    if (hadUnread) {
      rec.dropped++;
      this._droppedFrames++;
    }

    let parsed = null;
    if (this._autoParse && typeof this._onFrame === 'function') {
      parsed = parseFrame(arrayBuffer, 0, undefined, { pool: this._cpvPool });
    }
    if (this._mailbox.size === 0) {
      this._mailboxFirstEnqueueMs = nowMs;
    }
    const entry = { buffer: arrayBuffer, header, parsed, arrivedMs: nowMs };
    this._mailbox.set(sid, entry);

    // Record into frameId bucket for coherent multi-camera bundle assembly
    // (capped at the 8 most recent frameIds so memory never grows unbounded).
    const fid = header.frameId;
    let bucket = this._frameBuckets.get(fid);
    if (!bucket) {
      bucket = { arrivedMs: nowMs, entries: new Map() };
      this._frameBuckets.set(fid, bucket);
      if (this._frameBuckets.size > 8) {
        let oldestFid = null;
        for (const k of this._frameBuckets.keys()) {
          if (oldestFid === null || k < oldestFid) oldestFid = k;
        }
        if (oldestFid !== null) this._frameBuckets.delete(oldestFid);
      }
    }
    bucket.entries.set(sid, entry);

    if (typeof this._onRawFrame === 'function') {
      this._onRawFrame(sid, arrayBuffer, header);
    }
    if (this._autoParse && parsed && typeof this._onFrame === 'function') {
      this._onFrame(arrayBuffer, parsed);
    }
    return header;
  }

  _finalizeEntries(entries, raw = false) {
    if (raw) {
      return entries.map((e) => ({
        sensorId: e.header.sensorId,
        buffer: e.buffer,
        header: e.header,
        parsed: e.parsed || null,
        arrivedMs: e.arrivedMs,
      }));
    }
    const out = [];
    for (let i = 0; i < entries.length; i++) {
      const entry = entries[i];
      const frame = entry.parsed || parseFrame(entry.buffer, 0, undefined, { pool: this._cpvPool });
      if (frame) out.push(frame);
    }
    return out;
  }

  /**
   * Parse and return only the freshest queued `NormalizedFrame` per sensor,
   * clearing the mailbox. Malformed frames are skipped.
   */
  drainLatestFrames({ raw = false } = {}) {
    if (this._mailbox.size === 0) return [];
    const entries = Array.from(this._mailbox.values());
    this._mailbox.clear();
    this._mailboxFirstEnqueueMs = 0;
    this._frameBuckets.clear();
    return this._finalizeEntries(entries, raw);
  }

  /**
   * Coherent multi-camera drain: groups live frames by `frameId` when multiple
   * active sensors share close `frameId`s (`spread <= maxFrameIdSpread`),
   * committing a bundle ONLY once all expected active sensors have arrived for
   * the newest complete `frameId` (dropping older partial bundles). Falls back
   * to a generous `maxWaitMs` (default 90 ms) timeout only if a sensor drops
   * out or nodes have unsynced local `frameId`s.
   */
  drainCoherentFrames({
    expectedSensors = null,
    maxWaitMs = 90,
    activeWindowMs = 600,
    maxFrameIdSpread = 4,
    raw = false,
  } = {}) {
    if (this._mailbox.size === 0 && this._frameBuckets.size === 0) return [];
    const nowMs = this._now();

    const expectedIds = [];
    if (expectedSensors && expectedSensors.size > 0) {
      for (const sid of expectedSensors) expectedIds.push(sid);
    } else {
      for (const [sid, rec] of this._sensorStats.entries()) {
        if (nowMs - rec.lastSeenMs <= activeWindowMs) expectedIds.push(sid);
      }
    }

    if (expectedIds.length <= 1) {
      return this.drainLatestFrames({ raw });
    }

    // Check whether expected sensors have synchronized frameIds (spread <= 4).
    let minFid = Infinity;
    let maxFid = -Infinity;
    let allHaveFid = true;
    for (let i = 0; i < expectedIds.length; i++) {
      const rec = this._sensorStats.get(expectedIds[i]);
      const fid = rec ? rec.lastFrameId : 0;
      if (!(fid > 0)) {
        allHaveFid = false;
        break;
      }
      if (fid < minFid) minFid = fid;
      if (fid > maxFid) maxFid = fid;
    }
    const frameIdsSynced = allHaveFid && (maxFid - minFid <= maxFrameIdSpread);

    if (frameIdsSynced) {
      // Find the HIGHEST frameId bucket containing every expected active sensor.
      let bestFid = -1;
      for (const [fid, bucket] of this._frameBuckets.entries()) {
        if (fid <= bestFid) continue;
        let complete = true;
        for (let i = 0; i < expectedIds.length; i++) {
          if (!bucket.entries.has(expectedIds[i])) {
            complete = false;
            break;
          }
        }
        if (complete) bestFid = fid;
      }

      if (bestFid >= 0) {
        const chosen = this._frameBuckets.get(bestFid);
        const entries = Array.from(chosen.entries.values()).sort(
          (a, b) => a.header.sensorId - b.header.sensorId
        );
        // Prune all buckets at or before bestFid (drop older partial bundles).
        for (const fid of Array.from(this._frameBuckets.keys())) {
          if (fid <= bestFid) this._frameBuckets.delete(fid);
        }
        // Clear mailbox entries at or before bestFid; keep any newer arrivals.
        let nextOldest = Infinity;
        for (const [sid, mEntry] of Array.from(this._mailbox.entries())) {
          if (mEntry.header.frameId <= bestFid) {
            this._mailbox.delete(sid);
          } else if (mEntry.arrivedMs < nextOldest) {
            nextOldest = mEntry.arrivedMs;
          }
        }
        this._mailboxFirstEnqueueMs = nextOldest < Infinity ? nextOldest : 0;
        return this._finalizeEntries(entries, raw);
      }

      // No complete bundle yet: wait up to maxWaitMs before falling back to partial drain.
      let oldestPendingMs = this._mailboxFirstEnqueueMs || nowMs;
      for (const bucket of this._frameBuckets.values()) {
        if (bucket.arrivedMs < oldestPendingMs) oldestPendingMs = bucket.arrivedMs;
      }
      if (nowMs - oldestPendingMs < maxWaitMs) {
        return [];
      }
      return this.drainLatestFrames({ raw });
    }

    // Unsynced frameIds fallback: wait until all expected sensors land or maxWaitMs expires.
    if (
      this._mailbox.size < expectedIds.length &&
      nowMs - this._mailboxFirstEnqueueMs < maxWaitMs
    ) {
      return [];
    }
    return this.drainLatestFrames({ raw });
  }

  clearMailbox() {
    this._mailbox.clear();
    this._mailboxFirstEnqueueMs = 0;
    this._frameBuckets.clear();
  }

  getPendingCount() {
    return this._mailbox.size;
  }

  _pruneSamples(samples, nowMs) {
    const cutoff = nowMs - this._statsWindowMs;
    let drop = 0;
    while (drop < samples.length && samples[drop].t < cutoff) {
      drop++;
    }
    if (drop > 0) {
      samples.splice(0, drop);
    }
  }

  /**
   * Return per-sensor and aggregate sliding-window receive FPS and KB/s
   * (1024-byte KiB/s). A sensor silent for `>= sensorSilenceMs` reports 0 FPS.
   */
  getStats(nowMs = this._now()) {
    const sensors = {};
    let aggFps = 0;
    let aggKbps = 0;

    for (const [sid, rec] of this._sensorStats) {
      this._pruneSamples(rec.samples, nowMs);
      let fps = 0;
      let kbps = 0;
      const silent =
        rec.lastSeenMs === null ||
        nowMs - rec.lastSeenMs >= this._sensorSilenceMs ||
        rec.samples.length === 0;
      if (!silent) {
        const spanMs = Math.max(
          MIN_RATE_SPAN_MS,
          Math.min(this._statsWindowMs, nowMs - rec.streamStartMs)
        );
        const spanSec = spanMs / 1000;
        let winBytes = 0;
        for (let i = 0; i < rec.samples.length; i++) {
          winBytes += rec.samples[i].bytes;
        }
        fps = rec.samples.length / spanSec;
        kbps = winBytes / 1024 / spanSec;
      }
      aggFps += fps;
      aggKbps += kbps;
      sensors[sid] = {
        sensorId: sid,
        fps,
        kbps,
        lastSeenMs: rec.lastSeenMs,
        totalFrames: rec.totalFrames,
        totalBytes: rec.totalBytes,
        lastCount: rec.lastCount,
        lastMagic: rec.lastMagic,
        dropped: rec.dropped,
      };
    }

    return {
      fps: aggFps,
      kbps: aggKbps,
      totalFrames: this._totalFrames,
      totalBytes: this._totalBytes,
      droppedFrames: this._droppedFrames,
      sensors,
    };
  }

  resetStats() {
    this._sensorStats.clear();
    this._totalFrames = 0;
    this._totalBytes = 0;
    this._droppedFrames = 0;
  }

  _clearMatchingWatchdogs(keySet, cmdSet) {
    if (this._watchdogs.size === 0) return;
    for (const [key, entry] of Array.from(this._watchdogs.entries())) {
      if ((keySet && keySet.has(key)) || (cmdSet && entry.cmd && cmdSet.has(entry.cmd))) {
        this._clearTimeout(entry.timer);
        this._watchdogs.delete(key);
      }
    }
  }

  _clearWatchdogsForCmd(cmdName) {
    if (!cmdName || this._watchdogs.size === 0) return;
    for (const [key, entry] of Array.from(this._watchdogs.entries())) {
      if (key === cmdName || entry.cmd === cmdName) {
        this._clearTimeout(entry.timer);
        this._watchdogs.delete(key);
      }
    }
  }

  clearWatchdog(key) {
    const entry = this._watchdogs.get(key);
    if (!entry) return false;
    this._clearTimeout(entry.timer);
    this._watchdogs.delete(key);
    return true;
  }

  _clearAllWatchdogs() {
    for (const entry of this._watchdogs.values()) {
      this._clearTimeout(entry.timer);
    }
    this._watchdogs.clear();
  }

  _handleText(text) {
    let msg;
    try {
      msg = JSON.parse(text);
    } catch {
      return;
    }
    if (!msg || typeof msg !== 'object') return;

    switch (msg.type) {
      case 'sensor_calib':
        if (this._onSensorCalib) this._onSensorCalib(msg);
        break;
      case 'rig_poses':
        this._clearMatchingWatchdogs(RIG_KEYS, RIG_CMDS);
        if (this._onRigPoses) this._onRigPoses(msg);
        break;
      case 'calib_status':
        this._clearMatchingWatchdogs(CALIB_KEYS, CALIB_CMDS);
        if (this._onCalibStatus) this._onCalibStatus(msg);
        break;
      case 'skeleton':
        if (this._onSkeleton) this._onSkeleton(msg);
        break;
      case 'record_status':
        this._clearMatchingWatchdogs(RECORD_KEYS, RECORD_CMDS);
        if (this._onRecordStatus) this._onRecordStatus(msg);
        break;
      case 'recordings':
        this._clearMatchingWatchdogs(RECORDINGS_KEYS, RECORDINGS_CMDS);
        if (this._onRecordings) this._onRecordings(msg);
        break;
      case 'avatars':
        this._clearMatchingWatchdogs(AVATARS_KEYS, AVATARS_CMDS);
        if (this._onAvatars) this._onAvatars(msg);
        break;
      case 'avatar_status':
        this._clearMatchingWatchdogs(AVATAR_STATUS_KEYS, AVATAR_STATUS_CMDS);
        if (this._onAvatarStatus) this._onAvatarStatus(msg);
        break;
      case 'node_status':
        if (this._onNodeStatus) this._onNodeStatus(msg);
        break;
      case 'sync_restart_status':
        if (this._onSyncRestartStatus) this._onSyncRestartStatus(msg);
        break;
      case 'relay_state':
        if (this._onRelayState) this._onRelayState(msg);
        break;
      case 'xr_pose':
        if (this._onXrPose) this._onXrPose(msg);
        break;
      case 'motion_branch':
        if (this._onMotionBranch) this._onMotionBranch(msg);
        break;
      case 'cmd_error':
        this._clearWatchdogsForCmd(msg.cmd);
        if (this._onCmdError) this._onCmdError(msg);
        break;
      default:
        // Silently ignore unknown message types for forward compatibility.
        break;
    }
  }

  /**
   * Send an upstream JSON command if the socket is currently open.
   * Returns `true` if sent, `false` otherwise.
   */
  send(cmdObj, { watchdogKey = null, timeoutMs = this._watchdogTimeoutMs } = {}) {
    if (!cmdObj || typeof cmdObj !== 'object') return false;
    const openState =
      (this._WebSocketImpl && this._WebSocketImpl.OPEN !== undefined
        ? this._WebSocketImpl.OPEN
        : globalThis.WebSocket && globalThis.WebSocket.OPEN !== undefined
          ? globalThis.WebSocket.OPEN
          : 1);
    if (!this._ws || this._ws.readyState !== openState) return false;

    try {
      this._ws.send(JSON.stringify(cmdObj));
    } catch {
      return false;
    }

    if (watchdogKey) {
      this.clearWatchdog(watchdogKey);
      const timer = this._setTimeout(() => {
        const cur = this._watchdogs.get(watchdogKey);
        if (!cur || cur.timer !== timer) return;
        this._watchdogs.delete(watchdogKey);
        if (typeof this._onWatchdogTimeout === 'function') {
          this._onWatchdogTimeout(watchdogKey, cmdObj);
        }
      }, timeoutMs);
      if (timer && typeof timer.unref === 'function') timer.unref();
      this._watchdogs.set(watchdogKey, {
        timer,
        cmd: typeof cmdObj.cmd === 'string' ? cmdObj.cmd : null,
        cmdObj,
      });
    }
    return true;
  }

  // --- Upstream command convenience methods (docs/preview_protocol.md) ------

  captureBg(frames = 60, opts) {
    return this.send({ cmd: 'capture_bg', frames }, opts);
  }

  clearBg(opts) {
    return this.send({ cmd: 'clear_bg' }, opts);
  }

  setBgMargin(mm, opts) {
    return this.send({ cmd: 'set_bg_margin', mm }, opts);
  }

  setDenoise(minNeighbors, opts) {
    return this.send({ cmd: 'set_denoise', min_neighbors: minNeighbors }, opts);
  }

  setErode(px, opts) {
    return this.send({ cmd: 'set_erode', px }, opts);
  }

  setCamera(camOpts = {}, opts) {
    const cmd = { cmd: 'set_camera' };
    if (camOpts) {
      const depthMode = camOpts.depth_mode ?? camOpts.depthMode;
      const colorRes = camOpts.color_resolution ?? camOpts.colorResolution;
      if (depthMode !== undefined) cmd.depth_mode = depthMode;
      if (colorRes !== undefined) cmd.color_resolution = colorRes;
      if (camOpts.fps !== undefined) cmd.fps = camOpts.fps;
      if (camOpts.align !== undefined) cmd.align = camOpts.align;
    }
    return this.send(cmd, opts);
  }

  setColorControls(ctrlOpts = {}, opts) {
    const cmd = { cmd: 'set_color_controls' };
    if (ctrlOpts) {
      if (ctrlOpts.sensor !== undefined && ctrlOpts.sensor !== null) {
        cmd.sensor = ctrlOpts.sensor;
      }
      const autoExp = ctrlOpts.auto_exposure ?? ctrlOpts.autoExposure;
      if (autoExp !== undefined && autoExp !== null) {
        cmd.auto_exposure = Boolean(autoExp);
      }
      const expUs = ctrlOpts.exposure_us ?? ctrlOpts.exposureUs;
      if (expUs !== undefined && expUs !== null) {
        cmd.exposure_us = Math.round(Number(expUs));
      }
      if (ctrlOpts.gain !== undefined && ctrlOpts.gain !== null) {
        cmd.gain = Math.round(Number(ctrlOpts.gain));
      }
      if (ctrlOpts.brightness !== undefined && ctrlOpts.brightness !== null) {
        cmd.brightness = Math.round(Number(ctrlOpts.brightness));
      }
      const bl = ctrlOpts.backlight_compensation ?? ctrlOpts.backlightCompensation;
      if (bl !== undefined && bl !== null) {
        cmd.backlight_compensation = Boolean(bl);
      }
      if (ctrlOpts.powerline !== undefined && ctrlOpts.powerline !== null) {
        cmd.powerline = Math.round(Number(ctrlOpts.powerline));
      }
    }
    return this.send(cmd, opts);
  }

  setImu(enabled, opts) {
    return this.send({ cmd: 'set_imu', enabled: Boolean(enabled) }, opts);
  }

  refreshImu(opts) {
    return this.send({ cmd: 'set_imu', once: true }, opts);
  }

  setRotation(sensor, rotation, opts) {
    return this.send({ cmd: 'set_rotation', sensor, rotation }, opts);
  }

  setTexture(enabled, quality, opts) {
    const cmd = { cmd: 'set_texture', enabled: Boolean(enabled) };
    if (quality !== undefined && quality !== null) cmd.quality = quality;
    return this.send(cmd, opts);
  }

  setIr(enabled, gamma, opts) {
    const cmd = { cmd: 'set_ir', enabled: Boolean(enabled) };
    if (gamma !== undefined && gamma !== null) cmd.gamma = gamma;
    return this.send(cmd, opts);
  }

  setEnhance(enhanceOpts = {}, opts) {
    const o = typeof enhanceOpts === 'boolean' ? { enabled: enhanceOpts } : (enhanceOpts || {});
    const cmd = { cmd: 'set_enhance', enabled: Boolean(o.enabled) };
    const holeFill = o.hole_fill_px ?? o.holeFillPx;
    if (holeFill !== undefined && holeFill !== null) {
      cmd.hole_fill_px = Math.max(0, Math.min(5, Math.round(Number(holeFill))));
    }
    const smoothSigma = o.smooth_sigma ?? o.smoothSigma;
    if (smoothSigma !== undefined && smoothSigma !== null) {
      cmd.smooth_sigma = Math.max(0, Math.min(150, Number(smoothSigma)));
    }
    return this.send(cmd, opts);
  }

  spawnBranch(branchOpts = {}, opts) {
    const o = branchOpts || {};
    const cmd = { cmd: 'spawn_branch' };
    if (o.count !== undefined && o.count !== null) {
      cmd.count = Math.max(1, Math.min(3, Math.round(Number(o.count))));
    }
    if (typeof o.style === 'string' && o.style.length > 0) {
      cmd.style = o.style;
    }
    const horizon = o.horizon_s ?? o.horizonS;
    if (horizon !== undefined && horizon !== null) {
      cmd.horizon_s = Math.max(0.5, Math.min(12.0, Number(horizon)));
    }
    return this.send(cmd, opts);
  }

  clearBranches(opts) {
    return this.send({ cmd: 'clear_branches' }, opts);
  }

  nodeAdmin(sensor, action, opts) {
    const cmd = { cmd: 'node_admin', action };
    if (sensor !== undefined && sensor !== null) cmd.sensor = sensor;
    return this.send(cmd, opts);
  }

  syncRestartRig(action = 'restart', opts) {
    return this.send(
      { cmd: 'sync_restart_rig', action: action === 'reboot' ? 'reboot' : 'restart' },
      opts
    );
  }

  calibrateRough(seconds = 10, extra = {}, opts = {}) {
    return this.send(
      { ...(extra || {}), cmd: 'calibrate_rough', seconds },
      { watchdogKey: 'calib', ...(opts || {}) }
    );
  }

  calibrateFine(seconds = 30, ballRadius = 0.10, extra = {}, opts = {}) {
    return this.send(
      { ...(extra || {}), cmd: 'calibrate_fine', seconds, ball_radius: ballRadius },
      { watchdogKey: 'calib', ...(opts || {}) }
    );
  }

  calibrateFloor(seconds = 3, opts = {}) {
    const { seeds, ...sendOpts } = opts || {};
    const cmd = { cmd: 'calibrate_floor', seconds };
    if (seeds && typeof seeds === 'object' && Object.keys(seeds).length > 0) {
      cmd.seeds = seeds;
    }
    return this.send(cmd, { watchdogKey: 'calib', ...sendOpts });
  }

  reloadRigCalib(opts) {
    // Note: the relay only broadcasts rig_poses if rig_calib.json exists or a
    // previously loaded rig was removed, so no watchdog is armed by default.
    return this.send({ cmd: 'reload_rig_calib' }, opts);
  }

  clearRigCalib(opts = {}) {
    return this.send(
      { cmd: 'clear_rig_calib' },
      { watchdogKey: 'rig_poses', ...(opts || {}) }
    );
  }

  recordStart(name, opts = {}) {
    const cmd = { cmd: 'record_start' };
    if (name !== undefined && name !== null && name !== '') cmd.name = name;
    return this.send(cmd, { watchdogKey: 'record', ...(opts || {}) });
  }

  recordStop(opts = {}) {
    return this.send(
      { cmd: 'record_stop' },
      { watchdogKey: 'record', ...(opts || {}) }
    );
  }

  listRecordings(opts = {}) {
    return this.send(
      { cmd: 'list_recordings' },
      { watchdogKey: 'recordings', ...(opts || {}) }
    );
  }

  deleteRecording(id, opts = {}) {
    return this.send(
      { cmd: 'delete_recording', id },
      { watchdogKey: 'recordings', ...(opts || {}) }
    );
  }

  listAvatars(opts = {}) {
    return this.send(
      { cmd: 'list_avatars' },
      { watchdogKey: 'avatars', ...(opts || {}) }
    );
  }

  fitAvatar(fitOpts = {}, opts = {}) {
    const o = fitOpts || {};
    const takeId = o.take_id ?? o.takeId;
    const cmd = { cmd: 'fit_avatar', take_id: takeId != null ? String(takeId) : '' };
    if (typeof o.name === 'string' && o.name.trim()) cmd.name = o.name.trim();
    if (typeof o.backend === 'string' && o.backend.trim()) cmd.backend = o.backend.trim();
    const maxFrames = o.max_frames ?? o.maxFrames;
    if (maxFrames !== undefined && maxFrames !== null && Number.isFinite(Number(maxFrames))) {
      cmd.max_frames = Math.max(1, Math.round(Number(maxFrames)));
    }
    return this.send(
      cmd,
      { watchdogKey: 'avatar_status', timeoutMs: 10000, ...(opts || {}) }
    );
  }

  selectAvatar(id, opts) {
    return this.send(
      { cmd: 'select_avatar', id: id ? String(id) : null },
      opts
    );
  }

  deleteAvatar(id, opts = {}) {
    return this.send(
      { cmd: 'delete_avatar', id: String(id) },
      { watchdogKey: 'avatars', ...(opts || {}) }
    );
  }

  setClientTier(tier, opts) {
    const norm = tier === 'standalone' ? 'standalone' : 'high';
    return this.send({ cmd: 'set_client_tier', tier: norm }, opts);
  }

  sendXrPose(pose, opts) {
    return this.send({ ...(pose || {}), cmd: 'xr_pose' }, opts);
  }

  // --- HTTP endpoints (same port as the WebSocket) --------------------------

  _getFetch() {
    const fn = this._fetchImpl || globalThis.fetch;
    if (typeof fn !== 'function') {
      throw new Error('fetch is not available in this environment');
    }
    return fn;
  }

  async fetchHealth() {
    const doFetch = this._getFetch();
    const res = await doFetch(`${this._httpBase}/api/health`);
    if (!res.ok) {
      throw new Error(`Health check failed (HTTP ${res.status})`);
    }
    return res.json();
  }

  async fetchRecordings() {
    const doFetch = this._getFetch();
    const res = await doFetch(`${this._httpBase}/recordings`);
    if (!res.ok) {
      throw new Error(`Failed to list recordings (HTTP ${res.status})`);
    }
    const data = await res.json();
    if (Array.isArray(data)) return data;
    if (data && Array.isArray(data.items)) return data.items;
    return [];
  }

  async fetchRecordingMeta(id) {
    const doFetch = this._getFetch();
    const res = await doFetch(
      `${this._httpBase}/recordings/${encodeURIComponent(String(id))}/meta`
    );
    if (!res.ok) {
      throw new Error(`Failed to fetch recording metadata (HTTP ${res.status})`);
    }
    return res.json();
  }

  async fetchRecordingSkeleton(id) {
    const doFetch = this._getFetch();
    const res = await doFetch(
      `${this._httpBase}/recordings/${encodeURIComponent(String(id))}/skeleton`
    );
    if (res.status === 404) return null;
    if (!res.ok) {
      throw new Error(`Failed to fetch recording skeleton (HTTP ${res.status})`);
    }
    return res.json();
  }

  /**
   * Download a `CPR1` recording as an `ArrayBuffer`. If `onProgress` is
   * provided and the response body is streamable, calls
   * `onProgress(fractionOrNull, loadedBytes, totalBytes)`.
   */
  async fetchRecording(id, onProgress = null) {
    const doFetch = this._getFetch();
    const res = await doFetch(
      `${this._httpBase}/recordings/${encodeURIComponent(String(id))}`
    );
    if (!res.ok) {
      throw new Error(`Failed to download recording (HTTP ${res.status})`);
    }

    const lenHeader = res.headers && typeof res.headers.get === 'function'
      ? res.headers.get('content-length')
      : null;
    const total = lenHeader ? Number.parseInt(lenHeader, 10) : 0;
    const hasProgress = typeof onProgress === 'function';

    if (!hasProgress || !res.body || typeof res.body.getReader !== 'function') {
      const ab = await res.arrayBuffer();
      if (hasProgress) onProgress(1, ab.byteLength, ab.byteLength);
      return ab;
    }

    const reader = res.body.getReader();
    const chunks = [];
    let loaded = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (!value) continue;
      chunks.push(value);
      loaded += value.byteLength;
      const frac = total > 0 ? Math.min(1, loaded / total) : null;
      onProgress(frac, loaded, total > 0 ? total : 0);
    }

    const merged = new Uint8Array(loaded);
    let pos = 0;
    for (let i = 0; i < chunks.length; i++) {
      merged.set(chunks[i], pos);
      pos += chunks[i].byteLength;
    }
    if (total <= 0) {
      onProgress(1, loaded, loaded);
    }
    return merged.buffer;
  }

  /**
   * Fetch an inclusive byte range `[startByte, endByteInclusive]` of a `CPR2`
   * recording via HTTP `Range` for instant-start GOP streaming and fast scrub.
   * Gracefully slices if a proxy/server returns `200 OK` with the full body.
   */
  async fetchRecordingRange(id, startByte, endByteInclusive) {
    const start = Math.max(0, Math.floor(startByte));
    const end = Math.max(start, Math.floor(endByteInclusive));
    const doFetch = this._getFetch();
    const res = await doFetch(
      `${this._httpBase}/recordings/${encodeURIComponent(String(id))}`,
      { headers: { Range: `bytes=${start}-${end}` } }
    );
    if (!res.ok && res.status !== 206) {
      throw new Error(`Failed to range-fetch recording (HTTP ${res.status})`);
    }
    const ab = await res.arrayBuffer();
    if (res.status === 200 && ab.byteLength > end - start + 1) {
      return ab.slice(start, end + 1);
    }
    return ab;
  }

  async fetchAvatars({ signal } = {}) {
    const doFetch = this._getFetch();
    const init = signal ? { signal } : undefined;
    const res = await doFetch(`${this._httpBase}/avatars`, init);
    if (!res.ok) {
      throw new Error(`Failed to list avatars (HTTP ${res.status})`);
    }
    const data = await res.json();
    if (Array.isArray(data)) return data;
    if (data && Array.isArray(data.items)) return data.items;
    if (data && Array.isArray(data.avatars)) return data.avatars;
    return [];
  }

  async fetchAvatarCpg(id, tier = 'high', { signal } = {}) {
    const doFetch = this._getFetch();
    const normTier = tier === 'standalone' ? 'standalone' : 'high';
    const url = `${this._httpBase}/avatars/${encodeURIComponent(String(id))}?tier=${encodeURIComponent(normTier)}`;
    const init = signal ? { signal } : undefined;
    const res = await doFetch(url, init);
    if (!res.ok) {
      throw new Error(`Failed to download avatar (HTTP ${res.status})`);
    }
    return res.arrayBuffer();
  }

  avatarPlyUrl(id) {
    return `${this._httpBase}/avatars/${encodeURIComponent(String(id))}.ply`;
  }
}
