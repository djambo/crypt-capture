import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { CprPlayer, parseCpr2Meta } from '../web/js/protocol/cpr.js';
import {
  FLAG_V4_DEPTH_RVL,
  FLAG_V4_HAS_TEXTURE,
  FLAG_V4_TEXTURE_SYNCED,
  parseFrame,
} from '../web/js/protocol/cpv.js';
import { RelayClient } from '../web/js/protocol/relay_client.js';
import { LiveVolumeRenderer } from '../web/js/engine/renderers/live_volume.js';
import { CryptEngine } from '../web/js/engine/engine.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, '..');

let passed = 0;
let failed = 0;

async function test(name, fn) {
  try {
    await fn();
    passed++;
    console.log(`PASS  ${name}`);
  } catch (err) {
    failed++;
    console.error(`FAIL  ${name}: ${err && err.stack ? err.stack : err}`);
  }
}

function findPython() {
  for (const bin of ['python', 'python3']) {
    try {
      execFileSync(bin, ['--version'], { stdio: 'ignore' });
      return bin;
    } catch (_) {
      // try next
    }
  }
  throw new Error('No python executable found');
}

await test('CprPlayer cross-GOP same-frameId bundling & seek lookahead alignment (0 GOP splits)', async () => {
  const py = findPython();
  // Build a CPR2 file where sensor 0 is +9 ms ahead of sensors 1 & 2 on the same frameId,
  // AND force a manual GOP split right between sensor 1/2 (end of GOP 0) and sensor 0 (start of GOP 1)
  // to test playback resilience even on older recordings written before the recorder fix!
  const pyOut = execFileSync(py, ['-c', `
import base64, json, os, struct, tempfile, zlib, numpy as np, sys
sys.path.insert(0, ${JSON.stringify(REPO_ROOT)})
from protocol import rvl
from central.wire_preview import build_message_v4
from central import recording

w, h = 16, 16
d = np.zeros((h, w), dtype=np.uint16)
d[4:12, 4:12] = 1400
rvl_b = rvl.compress(d)

def mk_frame(sid, fid):
  return build_message_v4(sensor_id=sid, frame_id=fid, depth_bytes=rvl_b, grid_w=w, grid_h=h, count=64, depth_rvl=True)

# Construct 2 GOPs where frame_id=505 is deliberately split across GOP 0 (s1, s2 at t=0.1667s)
# and GOP 1 (s0 at t=0.1757s, +9ms later).
gop0_items = []
for i in range(6):
  fid = 500 + i
  t = i * (1.0 / 30.0)
  gop0_items.append((t, mk_frame(1, fid)))
  gop0_items.append((t + 0.0002, mk_frame(2, fid)))
  if i < 5:
    gop0_items.append((t + 0.009, mk_frame(0, fid)))

gop1_items = [
  (5 * (1.0 / 30.0) + 0.009, mk_frame(0, 505)),
]
for i in range(6, 10):
  fid = 500 + i
  t = i * (1.0 / 30.0)
  gop1_items.append((t, mk_frame(1, fid)))
  gop1_items.append((t + 0.0002, mk_frame(2, fid)))
  gop1_items.append((t + 0.009, mk_frame(0, fid)))

# Serialize valid CPR2 container using recording.py's exact binary helpers
calib_bytes = recording._encode_cpr2_calib_json(
  {"0": {"sensor": 0}, "1": {"sensor": 1}, "2": {"sensor": 2}},
  None, {0, 1, 2}, {"CPV4"}
)
calib_pad = recording._pad4(len(calib_bytes))
buf = bytearray()
buf += recording._CPR2_HEADER.pack(
  recording.CPR2_MAGIC, recording.CPR2_VERSION, recording.CPR2_FLAG_ZLIB_GOPS,
  200, 3, recording._CPR2_HEADER.size, len(calib_bytes), 0
)
buf += calib_bytes + recording._PAD4[calib_pad]

seek_index = []
for items in (gop0_items, gop1_items):
  gop_bytes, gflags = recording._pack_cpr2_gop(items, compress=True)
  pad_pre = recording._pad4(len(buf))
  if pad_pre:
    buf += recording._PAD4[pad_pre]
  off = len(buf)
  buf += gop_bytes
  pad_post = recording._pad4(len(gop_bytes))
  if pad_post:
    buf += recording._PAD4[pad_post]
  seek_index.append({
    "t": round(float(items[0][0]), 6),
    "offset": off,
    "len": len(gop_bytes),
    "frames": len(items),
    "flags": gflags,
  })

idx_pad = recording._pad4(len(buf))
if idx_pad:
  buf += recording._PAD4[idx_pad]
idx_off = len(buf)
idx_bytes = b"".join(
  recording._CPR2_INDEX_ENTRY.pack(
    float(e["t"]), int(e["offset"]), int(e["len"]),
    int(e["frames"]) & 0xFFFF, int(e["flags"]) & 0xFFFF
  )
  for e in seek_index
)
crc = zlib.crc32(idx_bytes) & 0xffffffff
buf += idx_bytes
buf += recording._CPR2_FOOTER.pack(idx_off, len(idx_bytes), len(seek_index), recording.CPR2_FOOTER_MAGIC, crc)

meta = {
  "id": "split-gop-test",
  "format": "CPR2",
  "duration_s": float(gop1_items[-1][0]),
  "frames": len(gop0_items) + len(gop1_items),
  "seek_index": seek_index,
  "calibrations": {"0": {"sensor": 0}, "1": {"sensor": 1}, "2": {"sensor": 2}},
}
print(json.dumps({"meta": meta, "cpr_b64": base64.b64encode(bytes(buf)).decode()}))
`], { encoding: 'utf8' });

  const { meta, cpr_b64 } = JSON.parse(pyOut);
  const bytes = new Uint8Array(Buffer.from(cpr_b64, 'base64'));
  const ab = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
  const parsed = parseCpr2Meta(ab);
  assert.equal(parsed.seekIndex.length, 2);

  const fetchRange = async (start, end) => ab.slice(start, end + 1);
  const player = new CprPlayer({ loop: false });
  await player.loadStreaming(meta, fetchRange, { maxCachedGops: 4, prefetchGops: 2 });
  await new Promise((r) => setTimeout(r, 30)); // let GOP 1 prefetch settle

  // Step through entire recording at 16.6 ms display ticks and track every bundle emitted!
  player.play({ fromStart: true });
  const bundles = [];
  for (let step = 0; step < 30; step++) {
    const tickFrames = [];
    player.update(1 / 60, (f) => tickFrames.push([f.sensorId, f.frameId]));
    if (tickFrames.length > 0) bundles.push(tickFrames);
  }

  // Every emitted bundle across all 10 frames (including the split GOP seam fid=505!)
  // must contain ALL 3 sensors with the EXACT SAME frameId!
  assert.equal(bundles.length, 10, `expected 10 complete bundles, got ${bundles.length}: ${JSON.stringify(bundles)}`);
  for (let i = 0; i < bundles.length; i++) {
    const b = bundles[i];
    assert.equal(b.length, 3, `bundle ${i} must have 3 sensors, got ${JSON.stringify(b)}`);
    const fids = new Set(b.map((x) => x[1]));
    assert.equal(fids.size, 1, `bundle ${i} must have 1 unified frameId across all 3 cameras, got ${JSON.stringify(b)}`);
    assert.equal([...fids][0], 500 + i, `bundle ${i} frameId expected ${500 + i}`);
  }

  // Seek directly onto the split seam (t = 5/30 = 0.1667 s, where s1/s2 are in GOP 0 and s0 is in GOP 1)
  const seekFrames = [];
  player.seek(5 / 30, (f) => seekFrames.push([f.sensorId, f.frameId]));
  await new Promise((r) => setTimeout(r, 30));
  assert.equal(seekFrames.length, 3, `seek on split seam must emit all 3 sensors, got ${JSON.stringify(seekFrames)}`);
  const seekFids = new Set(seekFrames.map((x) => x[1]));
  assert.equal(seekFids.size, 1, `seek on split seam must align frameId across all 3 sensors, got ${JSON.stringify(seekFrames)}`);
  assert.equal([...seekFids][0], 505, `seek on split seam must pull s0(505) from GOP 1`);

  player.dispose();
});

await test('RelayClient.fetchRecordingSkeleton handles 200 JSON and 404 null cleanly', async () => {
  const seen = [];
  const sampleSkel = { format: 'crypt-skel-1', frames: [{ t: 0.1, joints: { '0': [0, 1.6, 0, 0.9] } }] };
  const rc = new RelayClient({
    httpBase: 'http://relay.test:8080',
    fetchImpl: async (url) => {
      seen.push(url);
      if (url.endsWith('/take-ok/skeleton')) {
        return { ok: true, status: 200, json: async () => sampleSkel };
      }
      return { ok: false, status: 404 };
    },
  });
  const ok = await rc.fetchRecordingSkeleton('take-ok');
  assert.deepEqual(ok, sampleSkel);
  const miss = await rc.fetchRecordingSkeleton('take-missing');
  assert.equal(miss, null);
  assert.deepEqual(seen, [
    'http://relay.test:8080/recordings/take-ok/skeleton',
    'http://relay.test:8080/recordings/take-missing/skeleton',
  ]);
});

await test('CryptEngine exposes setPlaybackSkeleton & resetPlaybackVolumeMemory contract', () => {
  assert.equal(typeof CryptEngine.prototype.setPlaybackSkeleton, 'function');
  assert.equal(typeof CryptEngine.prototype.resetPlaybackVolumeMemory, 'function');
});

await test('CPV4 FLAG_V4_TEXTURE_SYNCED (0x40) & LiveVolume motion CTEX gating', () => {
  const makeCpv4 = (synced) => {
    const flags = FLAG_V4_DEPTH_RVL | FLAG_V4_HAS_TEXTURE | (synced ? FLAG_V4_TEXTURE_SYNCED : 0);
    const total = 28 + 16 + 12 + 4;
    const ab = new ArrayBuffer(total);
    const u8 = new Uint8Array(ab);
    const dv = new DataView(ab);
    u8[0] = 67; u8[1] = 80; u8[2] = 86; u8[3] = 52;
    dv.setUint16(4, 4, true);
    dv.setUint16(6, flags, true);
    dv.setUint32(8, 0, true);
    dv.setUint32(12, 42, true);
    dv.setUint32(16, 0, true);
    dv.setUint16(20, 4, true);
    dv.setUint16(22, 4, true);
    dv.setUint8(24, 1);
    dv.setUint8(25, 1);
    dv.setUint16(44, 0, true);
    dv.setUint16(46, 0, true);
    dv.setUint16(48, 8, true);
    dv.setUint16(50, 8, true);
    dv.setUint32(52, 4, true);
    u8.set([0xff, 0xd8, 0xff, 0xd9], 56);
    return ab;
  };

  const fSync = parseFrame(makeCpv4(true), 0, undefined, { decodeDepth: false });
  const fLag = parseFrame(makeCpv4(false), 0, undefined, { decodeDepth: false });
  assert.equal(fSync.texture.synced, true);
  assert.equal(fLag.texture.synced, false);

  const fakeTex = { id: 99 };
  const fakeColorTex = { id: 77 };
  const mkItem = (synced) => ({
    sensorId: 0,
    slotIndex: 0,
    frame: { frameId: 42 },
    depthGpu: {
      gridW: 64, gridH: 48, stepU: 1, stepV: 1, _curr: 0, isIrGray: false,
      _depthSlots: [{ tex: fakeColorTex }],
      _normalSlots: [{ tex: fakeColorTex }],
      _colorSlots: [{ hasColor: true, tex: fakeColorTex, allocW: 64, allocH: 48, contentW: 64, contentH: 48, crop: [0, 0, 64, 48] }],
      _ctex: { hasColor: true, tex: fakeTex, allocW: 128, allocH: 128, contentW: 100, contentH: 100 },
      _ctexNormCrop: [0, 0, 1, 1],
      isCtexFresh: () => true,
      isCtexExactMatch: () => synced,
    },
    calib: {
      depth: { fx: 500, fy: 500, cx: 32, cy: 24, dist: [] },
      color: { fx: 900, fy: 900, cx: 64, cy: 48, w: 128, h: 128, dist: [] },
    },
    g2c: { R: new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1]), t: [0, 0, 0] },
    transforms: {
      g2w: new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]),
      sensorOrigin: [0, 1, 2],
    },
  });

  const lv = new LiveVolumeRenderer(null);
  lv._motionFactor = 0.85;
  lv._ctexLatched = false;
  lv._packCameraUniforms([mkItem(true), mkItem(false)], true);
  assert.equal(lv._uHasCtex[0], 1.0, 'Synced 0 ms CTEX must stay active during motion');
  assert.equal(lv._uHasCtex[1], 0.0, 'Unsynced legacy CTEX must stay latched off during motion');
  lv.dispose();
});

console.log(`\nSummary: ${passed} passed, ${failed} failed`);
if (failed > 0) process.exit(1);
