// Node v22 unit/contract tests for web/js/engine/engine.js.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { CryptEngine, DEFAULT_STATE, resolveAvatarTier } from '../web/js/engine/engine.js';
import { m4Identity, rollPoseForRotation } from '../web/js/engine/math3d.js';
import { normalizeSensorCalib } from '../web/js/protocol/k4a_data.js';
import { RelayClient } from '../web/js/protocol/relay_client.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ENGINE_PATH = path.resolve(__dirname, '../web/js/engine/engine.js');

const REQUIRED_STATE_KEYS = [
  'source', 'renderMode', 'colorMode', 'pointSize', 'cloudAsParticles', 'shellSeparation',
  'beamStyle', 'beamIntensity', 'showSubject', 'showEnvironment', 'envRenderMode',
  'showFloor', 'showGrid', 'showFrustums', 'showFloorCloud', 'showSkeleton',
  'perCameraSkeletons', 'showLabels', 'showGravity', 'showXrGizmo', 'autoOrbit',
  'depthMode', 'unprojection', 'noiseScale', 'flyingPixels', 'playing', 'speed',
  'frameIndex', 'irMode', 'meshTextureEnabled', 'meshMaxEdge', 'meshSmoothing',
  'fusionEnabled', 'fusionEps', 'fusionFeather', 'fusionAnglePow', 'fusionDebug',
  'splatScale', 'splatEps', 'splatSharp', 'splatCore', 'splatMaxEdge', 'splatBlend',
  'voxelSize', 'voxelFill', 'voxelFaceShade', 'persistPosEase', 'persistColorEase',
  'persistSnap', 'persistAcquire', 'persistFade', 'persistMinConf', 'persistBlend',
  'exposure', 'bloomStrength', 'vignette', 'shaded', 'ambient', 'baseLight',
  'roomBrightness', 'spotlight', 'spotIntensity', 'spotRoom', 'depthMinM', 'depthMaxM',
  'playbackParticlesEnabled', 'xrUseSkeleton', 'xrDesktopMirror',
  'avatarMode', 'avatarTier', 'avatarOpacity', 'avatarDepthBiasM', 'avatarId',
];

const REQUIRED_METHODS = [
  'start', 'stop', 'dispose', 'resize', 'setState', 'getState', 'setSource',
  'setDataset', 'stepFrame', 'triggerRebeam', 'getCameraPresets', 'setCameraPreset',
  'resetCamera', 'setSensorVisible', 'getSensors', 'setLiveSensorCalib',
  'setLiveRigPoses', 'setLiveSensorRotations', 'pushLiveFrame', 'removeLiveSensor', 'clearLive',
  'clearLiveTextures', 'getLatestFrame', 'getLiveSensorCalib', 'getLiveSensorDisplayRig', 'getLiveRigPoses',
  'setPlaybackCalibs', 'pushPlaybackFrame', 'clearPlayback', 'setPlaybackVisible',
  'setEnvironmentSnapshots', 'clearEnvironment', 'getEnvironmentInfo',
  'updateLiveSkeleton', 'clearLiveSkeletons', 'setCalibBalls', 'updateRemoteXrPose',
  'detectAndSnapFloor', 'snapFloorAtSeed', 'resetFloorSnap', 'getCaptureMat',
  'setSubjectParticleOptions', 'getSubjectParticleOptions',
  'setEnvParticleOptions', 'getEnvParticleOptions', 'hitParticles',
  'enterXr', 'exitXr', 'isXrPresenting', 'setXrHostKey', 'setXrOffset',
  'getXrOffset', 'resetXrOffset', 'startOrFinishXrAlign', 'cancelXrAlign',
  'getXrAlignState', 'setFlashlightOn', 'setFlashlightOptions',
  'sampleActiveCloud', 'getDebugInfo',
  'loadAvatar', 'clearAvatar', 'setAvatarPose', 'setDemoAvatarSkeletons', 'getAvatarInfo',
];

let passed = 0;
function test(name, fn) {
  fn();
  passed++;
  console.log(`PASS  ${name}`);
}

test('DEFAULT_STATE has all required contract keys and safe defaults', () => {
  for (const k of REQUIRED_STATE_KEYS) {
    assert.ok(k in DEFAULT_STATE, `Missing DEFAULT_STATE.${k}`);
  }
  assert.equal(DEFAULT_STATE.source, 'demo');
  assert.equal(DEFAULT_STATE.renderMode, 'points');
  assert.equal(DEFAULT_STATE.colorMode, 'sensor');
  assert.equal(DEFAULT_STATE.exposure, 1.0);
  assert.equal(DEFAULT_STATE.bloomStrength, 1.0);
  assert.equal(DEFAULT_STATE.vignette, 1.0);
  assert.equal(DEFAULT_STATE.avatarMode, 'off');
  assert.equal(DEFAULT_STATE.avatarTier, 'auto');
  assert.equal(DEFAULT_STATE.avatarOpacity, 1.0);
  assert.equal(DEFAULT_STATE.avatarDepthBiasM, 0.018);
  assert.equal(DEFAULT_STATE.avatarId, '');
  assert.equal('surfacePolish' in DEFAULT_STATE, false);
  assert.equal(Object.isFrozen(DEFAULT_STATE), true);
});

test('CryptEngine exports all required static and prototype methods', () => {
  assert.equal(typeof CryptEngine.isXrSupported, 'function');
  for (const m of REQUIRED_METHODS) {
    assert.equal(typeof CryptEngine.prototype[m], 'function', `Missing CryptEngine.prototype.${m}`);
  }
});

test('engine.js has no Unicode em-dashes', () => {
  const src = fs.readFileSync(ENGINE_PATH, 'utf8');
  assert.equal(src.includes('\u2014'), false, 'Found Unicode em-dash in engine.js');
});

test('CryptEngine.isXrSupported resolves boolean cleanly in Node', async () => {
  const res = await CryptEngine.isXrSupported();
  assert.equal(typeof res, 'boolean');
  assert.equal(res, false);
});

test('resolveAvatarTier maps auto/overrides accurately across desktop, mobile, and XR', () => {
  const desktopUa = 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/130.0.0.0 Safari/537.36';
  const questUa = 'Mozilla/5.0 (X11; Linux x86_64; Quest 3) OculusBrowser/34.0';
  const androidUa = 'Mozilla/5.0 (Linux; Android 15; Pixel 9 Pro Fold) Mobile Safari/537.36';
  const visionUa = 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) visionOS/2.0 Safari/605.1.15';

  assert.equal(resolveAvatarTier('auto', { userAgent: desktopUa, isXr: false, isMobile: false, viewportW: 1280, hasTouch: false }), 'high');
  assert.equal(resolveAvatarTier('auto', { userAgent: desktopUa, isXr: false, isMobile: false, viewportW: 1280, hasTouch: true }), 'high');
  assert.equal(resolveAvatarTier('auto', { userAgent: desktopUa, isXr: false, isMobile: false, viewportW: 720, hasTouch: true }), 'standalone');
  assert.equal(resolveAvatarTier('auto', { userAgent: desktopUa, isXr: true, isMobile: false }), 'standalone');
  assert.equal(resolveAvatarTier('auto', { userAgent: questUa, isXr: false, isMobile: false }), 'standalone');
  assert.equal(resolveAvatarTier('auto', { userAgent: androidUa, isXr: false, isMobile: false }), 'standalone');
  assert.equal(resolveAvatarTier('auto', { userAgent: visionUa, isXr: true, isMobile: false }), 'high');
  assert.equal(resolveAvatarTier('high', { userAgent: questUa, isXr: true, isMobile: true }), 'high');
  assert.equal(resolveAvatarTier('standalone', { userAgent: desktopUa, isXr: false, isMobile: false }), 'standalone');
});

test('RelayClient avatar WS commands, event dispatch, and HTTP helpers match contract', () => {
  const sent = [];
  const events = [];
  const timeouts = [];
  class FakeWs {
    static OPEN = 1;
    constructor() {
      this.readyState = 1;
      FakeWs.last = this;
    }
    send(s) { sent.push(JSON.parse(s)); }
    close() { this.readyState = 3; }
  }
  const client = new RelayClient(
    {
      onAvatars: (m) => events.push(['avatars', m]),
      onAvatarStatus: (m) => events.push(['avatar_status', m]),
      onWatchdogTimeout: (k) => timeouts.push(k),
    },
    {
      WebSocketImpl: FakeWs,
      httpBase: 'http://127.0.0.1:8795',
      setTimeoutImpl: (fn) => ({ fn }),
      clearTimeoutImpl: () => {},
    }
  );
  client.connect('ws://127.0.0.1:8795');
  FakeWs.last.onopen();

  assert.equal(client.listAvatars(), true);
  assert.equal(client.fitAvatar({ takeId: 'synth-turnaround-3cam', name: 'Test', backend: 'pca', maxFrames: 24 }), true);
  assert.equal(client.selectAvatar('synth-mannequin'), true);
  assert.equal(client.selectAvatar(null), true);
  assert.equal(client.deleteAvatar('old-id'), true);
  assert.equal(client.setClientTier('standalone'), true);
  assert.equal(client.setClientTier('high'), true);

  assert.deepEqual(sent, [
    { cmd: 'list_avatars' },
    { cmd: 'fit_avatar', take_id: 'synth-turnaround-3cam', name: 'Test', backend: 'pca', max_frames: 24 },
    { cmd: 'select_avatar', id: 'synth-mannequin' },
    { cmd: 'select_avatar', id: null },
    { cmd: 'delete_avatar', id: 'old-id' },
    { cmd: 'set_client_tier', tier: 'standalone' },
    { cmd: 'set_client_tier', tier: 'high' },
  ]);

  assert.equal(client._watchdogs.has('avatars'), true);
  assert.equal(client._watchdogs.has('avatar_status'), true);

  FakeWs.last.onmessage({ data: JSON.stringify({ type: 'avatars', items: [{ id: 'synth-mannequin' }] }) });
  FakeWs.last.onmessage({ data: JSON.stringify({ type: 'avatar_status', state: 'fitting', progress: 0.4, message: 'PCA' }) });
  assert.equal(client._watchdogs.has('avatars'), false);
  assert.equal(client._watchdogs.has('avatar_status'), false);
  assert.equal(events.length, 2);
  assert.equal(events[0][0], 'avatars');
  assert.equal(events[0][1].items[0].id, 'synth-mannequin');
  assert.equal(events[1][0], 'avatar_status');
  assert.equal(events[1][1].progress, 0.4);
  assert.equal(timeouts.length, 0);
  assert.equal(client.avatarPlyUrl('my avatar/1'), 'http://127.0.0.1:8795/avatars/my%20avatar%2F1.ply');
  client.disconnect();
});

{
  const urls = [];
  const sampleBuf = new Uint8Array([0x43, 0x50, 0x47, 0x31]).buffer;
  const httpClient = new RelayClient({}, {
    httpBase: 'http://127.0.0.1:8795/',
    fetchImpl: async (url) => {
      urls.push(url);
      if (url.endsWith('/avatars')) {
        return { ok: true, status: 200, json: async () => [{ id: 'synth-mannequin', has_ply: true }] };
      }
      return { ok: true, status: 200, arrayBuffer: async () => sampleBuf };
    },
  });
  const list = await httpClient.fetchAvatars();
  assert.equal(list.length, 1);
  assert.equal(list[0].id, 'synth-mannequin');
  const ab = await httpClient.fetchAvatarCpg('synth-mannequin', 'standalone');
  assert.equal(ab.byteLength, 4);
  assert.deepEqual(urls, [
    'http://127.0.0.1:8795/avatars',
    'http://127.0.0.1:8795/avatars/synth-mannequin?tier=standalone',
  ]);
  passed++;
  console.log('PASS  RelayClient fetchAvatars and fetchAvatarCpg HTTP helpers');
}

test('CryptEngine avatar lifecycle & demo/live pose lockstep (stubbed renderer)', () => {
  const poses = [];
  let loaded = false;
  let count = 0;
  const fakeRenderer = {
    loadAvatar(p) { loaded = true; count = p.count; return true; },
    clear() { loaded = false; count = 0; },
    hasAvatar() { return loaded; },
    getCount() { return count; },
    setPose(j) { poses.push(j); },
    getStats() { return { count, hasAvatar: loaded }; },
  };
  const eng = Object.create(CryptEngine.prototype);
  eng._disposed = false;
  eng._contextLost = false;
  eng._isGlReady = () => true;
  eng.state = { ...DEFAULT_STATE, source: 'demo', frameIndex: 1, avatarMode: 'hybrid' };
  eng._avatarRenderer = fakeRenderer;
  eng._avatarData = null;
  eng._avatarInfo = null;
  eng._avatarPose = null;
  eng._avatarPoseDirty = false;
  eng._demoAvatarSkeletons = null;
  eng._liveFusedSkel = null;

  const f0 = { '0': [0, 1.5, 0, 1] };
  const f1 = { '0': [0.1, 1.52, 0.2, 1] };
  eng.setDemoAvatarSkeletons({ schema: 'crypt_walk_skeletons_v1', frames: [f0, f1] });
  assert.equal(eng._shouldDrawAvatar(), false);

  const ok = eng.loadAvatar(
    { count: 1200, numBones: 10, meta: { id: 'demo', name: 'Demo', tier: 'standalone', backend: 'canonical-pca' } },
    { source: 'demo' }
  );
  assert.equal(ok, true);
  assert.equal(eng._shouldDrawAvatar(), true);
  assert.equal(poses[poses.length - 1], f1, 'loadAvatar in demo immediately applies current frameIndex skeleton');

  const info = eng.getAvatarInfo();
  assert.equal(info.count, 1200);
  assert.equal(info.tier, 'standalone');
  assert.equal(info.backend, 'canonical-pca');
  assert.equal(info.loaded, true);

  // Switching to frame 0 marks pose dirty and flushes f0.
  eng.state.frameIndex = 0;
  eng._syncAvatarPoseForSource({ force: false });
  eng._flushAvatarPose();
  assert.equal(poses[poses.length - 1], f0);

  // When avatarMode is off, setAvatarPose defers setPose until flushed.
  eng.state.avatarMode = 'off';
  assert.equal(eng._shouldDrawAvatar(), false);
  const prevLen = poses.length;
  const liveJ = { '0': [0.3, 1.55, -0.1, 0.9] };
  eng.setAvatarPose(liveJ);
  assert.equal(poses.length, prevLen, 'no eager skinning while avatarMode is off');
  eng.state.avatarMode = 'avatar';
  eng._flushAvatarPose();
  assert.equal(poses[poses.length - 1], liveJ);

  // Live Time Freeze holds the already-set avatar pose (matching pushLiveFrame),
  // still accepts an initial pose when none is set yet, and resumes on unfreeze.
  eng.state.source = 'live';
  eng.state.avatarMode = 'hybrid';
  eng.state.timeFreeze = true;
  const frozenLen = poses.length;
  const movedJ = { '0': [0.3, 1.55, -0.1, 0.9], '15': [0.0628, 0.1273, 0.2876, 1.0] };
  eng.setAvatarPose(movedJ);
  assert.equal(eng._avatarPose, liveJ, 'live timeFreeze holds existing avatar pose');
  assert.equal(poses.length, frozenLen, 'live timeFreeze does not flush newer pose to renderer');

  // Reloading an avatar (e.g. LOD switch) while frozen preserves the frozen pose.
  eng._liveFusedSkel = { joints: movedJ, t: 1000 };
  eng.loadAvatar(
    { count: 2400, numBones: 10, meta: { id: 'live', name: 'Live', tier: 'high', backend: 'canonical-pca' } },
    { source: 'live' }
  );
  assert.equal(eng._avatarPose, liveJ, 'loadAvatar while frozen retains frozen live pose');
  assert.equal(poses[poses.length - 1], liveJ);

  // If no pose was set yet when frozen, the first live pose is accepted and then held.
  eng._avatarPose = null;
  eng.setAvatarPose(liveJ);
  assert.equal(eng._avatarPose, liveJ, 'live timeFreeze accepts initial pose when none is set');
  eng.setAvatarPose(movedJ);
  assert.equal(eng._avatarPose, liveJ, 'subsequent pose stays frozen once initial pose is set');

  // Unfreezing resumes live pose updates.
  eng.state.timeFreeze = false;
  eng.setAvatarPose(movedJ);
  assert.equal(eng._avatarPose, movedJ, 'unfreezing resumes live avatar pose updates');
  assert.equal(poses[poses.length - 1], movedJ);

  eng.clearAvatar();
  assert.equal(eng.getAvatarInfo(), null);
  assert.equal(eng._shouldDrawAvatar(), false);
});

test('CryptEngine uncalibrated displayRig rolls preview without marking calibrated or double-rotating', () => {
  // Minimal headless instance using real prototype methods without a WebGL2 context.
  const layerRigs = new Map();
  const layerCalibs = new Map();
  let lastEnvRigs = null;
  let envHasContent = false;
  let lastEnvSnaps = null;
  const eng = Object.create(CryptEngine.prototype);
  Object.assign(eng, {
    _disposed: false,
    _contextLost: true,
    gl: null,
    state: { ...DEFAULT_STATE, source: 'live' },
    _liveSensors: new Map(),
    _liveSorted: [],
    _liveVis: new Map(),
    _liveRigPoses: new Map(),
    _liveRigRef: null,
    _liveManualRotations: new Map(),
    _liveCablesMesh: null,
    _liveCaptureMat: m4Identity(),
    _hasFloorSnap: false,
    _liveFusedSkel: null,
    _liveRawSkels: new Map(),
    _overlays: null,
    _subjectParticles: null,
    _subjectParticlesDirty: false,
    _envParticles: null,
    _envParticlesNeedSeed: false,
    _onSensorsChange: null,
    _onStats: null,
    _liveLayer: {
      setSensorStyle: () => {},
      setSensorVisible: () => {},
      setSensorRig: (sid, r) => layerRigs.set(sid, r),
      setSensorCalib: (sid, c) => layerCalibs.set(sid, c),
      setFrame: () => {},
      clear: () => {},
    },
    _envLayer: {
      hasContent: () => envHasContent,
      updateRigPoses: (m) => { lastEnvRigs = new Map(m); },
      setSnapshots: (entries) => { lastEnvSnaps = entries; envHasContent = true; },
      getPoints: () => ({ positions: new Float32Array(0), rgb: null, count: 0 }),
    },
    _isGlReady: () => false,
    _deleteMesh: () => {},
    _deleteBeamGpu: () => {},
    _emitStats: () => {},
    _clearLabelsOnce: () => {},
  });

  const baseCalib = normalizeSensorCalib({
    sensor: 0,
    rotation: 90,
    rotation_mode: 'auto',
    depth: { w: 8, h: 8, fx: 8, fy: 8, cx: 4, cy: 4, dist: [] },
    rig: null,
  });
  eng.setLiveSensorCalib(0, baseCalib);

  // Preview roll is applied to displayRig and _liveLayer, while real rig stays null.
  assert.equal(eng.getLiveSensorCalib(0).rig, null);
  assert.deepEqual(eng.getLiveSensorDisplayRig(0), rollPoseForRotation(90));
  assert.deepEqual(layerCalibs.get(0).rig, rollPoseForRotation(90));
  let s0 = eng.getSensors()[0];
  assert.equal(s0.calibrated, false);
  assert.equal(s0.rotation, 90);
  assert.equal(s0.rotationMode, 'auto');

  // CPV1/CPV2 (xyz) gravity is already rotated by the relay; must NOT overwrite auto rotation.
  eng.pushLiveFrame(0, { kind: 'xyz', count: 0, gravity: [0, -1, 0] });
  assert.equal(eng.getSensors()[0].rotation, 90);

  // CPV3/CPV4 (depth) gravity is raw view-frame; updates auto rotation when mode is 'auto'.
  eng.pushLiveFrame(0, { kind: 'depth', gridW: 8, gridH: 8, count: 0, gravity: [-1, 0, 0] });
  assert.equal(eng.getSensors()[0].rotation, 270);
  assert.deepEqual(eng.getLiveSensorDisplayRig(0), rollPoseForRotation(270));
  // Raw gravity (-1, 0, 0) rotated by R_z(-270) lands on (0, -1, 0).
  const gCap = eng._liveSensors.get(0).gravityCap;
  assert.ok(Math.abs(gCap[0]) < 1e-6 && Math.abs(gCap[1] + 1) < 1e-6 && Math.abs(gCap[2]) < 1e-6);

  // Manual override wins over IMU, and defaults rigAtCapture to displayRig on env freeze.
  eng.setLiveSensorRotations({ 0: 90 });
  s0 = eng.getSensors()[0];
  assert.equal(s0.rotation, 90);
  assert.equal(s0.rotationMode, 90);
  assert.equal(s0.calibrated, false);
  eng.setEnvironmentSnapshots([{ sensorId: 0, frame: { kind: 'depth', count: 1 } }]);
  assert.deepEqual(lastEnvSnaps[0].rigAtCapture, rollPoseForRotation(90));

  // Transition to a real calibrated rig: replaces (does NOT multiply) the preview roll.
  const realRig = { R: [0, 1, 0, -1, 0, 0, 0, 0, 1], t: [0.5, 1.2, -0.3] };
  eng.setLiveRigPoses({ ref: 0, sensors: { 0: realRig } });
  assert.equal(eng.getSensors()[0].calibrated, true);
  assert.deepEqual(eng.getLiveSensorDisplayRig(0), realRig);
  assert.deepEqual(layerRigs.get(0), realRig);
  assert.deepEqual(lastEnvRigs.get(0), realRig);

  // Clearing rig falls back to the manual 90 deg preview roll without marking calibrated.
  eng.setLiveRigPoses({ sensors: {} });
  assert.equal(eng.getSensors()[0].calibrated, false);
  assert.deepEqual(eng.getLiveSensorDisplayRig(0), rollPoseForRotation(90));
  assert.deepEqual(lastEnvRigs.get(0), rollPoseForRotation(90));

  // Returning to auto restores last depth-frame autoRotation (270).
  eng.setLiveSensorRotations({});
  assert.equal(eng.getSensors()[0].rotationMode, 'auto');
  assert.equal(eng.getSensors()[0].rotation, 270);
});

console.log(`\nAll ${passed} engine contract tests passed.`);
