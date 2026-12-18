// Node v22 unit/contract tests for web/js/engine/engine.js.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { CryptEngine, DEFAULT_STATE } from '../web/js/engine/engine.js';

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
];

const REQUIRED_METHODS = [
  'start', 'stop', 'dispose', 'resize', 'setState', 'getState', 'setSource',
  'setDataset', 'stepFrame', 'triggerRebeam', 'getCameraPresets', 'setCameraPreset',
  'resetCamera', 'setSensorVisible', 'getSensors', 'setLiveSensorCalib',
  'setLiveRigPoses', 'pushLiveFrame', 'removeLiveSensor', 'clearLive',
  'clearLiveTextures', 'getLatestFrame', 'getLiveSensorCalib', 'getLiveRigPoses',
  'setPlaybackCalibs', 'pushPlaybackFrame', 'clearPlayback', 'setPlaybackVisible',
  'setEnvironmentSnapshots', 'clearEnvironment', 'getEnvironmentInfo',
  'updateLiveSkeleton', 'clearLiveSkeletons', 'setCalibBalls', 'updateRemoteXrPose',
  'detectAndSnapFloor', 'resetFloorSnap', 'getCaptureMat',
  'setSubjectParticleOptions', 'getSubjectParticleOptions',
  'setEnvParticleOptions', 'getEnvParticleOptions', 'hitParticles',
  'enterXr', 'exitXr', 'isXrPresenting', 'setXrHostKey', 'setXrOffset',
  'getXrOffset', 'resetXrOffset', 'startOrFinishXrAlign', 'cancelXrAlign',
  'getXrAlignState', 'setFlashlightOn', 'setFlashlightOptions',
  'sampleActiveCloud', 'getDebugInfo',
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

console.log(`\nAll ${passed} engine contract tests passed.`);
