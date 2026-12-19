// Standalone Node 22 static verification suite for the Crypt Studio UI shell.
// Does NOT import web/js/engine/engine.js so it can run independently of Wave 2
// engine compilation.
// Run: /usr/local/google/home/martinig/.nvm/versions/node/v22.20.0/bin/node tests_js/test_ui_static.mjs

import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');
const WEB = path.join(ROOT, 'web');

const HTML_FILE = path.join(WEB, 'index.html');
const CSS_FILE = path.join(WEB, 'style.css');
const JS_FILES = [
  path.join(WEB, 'js/app.js'),
  path.join(WEB, 'js/ui/hud.js'),
  path.join(WEB, 'js/ui/drawer.js'),
  path.join(WEB, 'js/ui/feeds.js'),
  path.join(WEB, 'js/ui/transport.js'),
];
const ALL_UI_FILES = [HTML_FILE, CSS_FILE, ...JS_FILES];

let passed = 0;
function test(name, fn) {
  fn();
  passed++;
  console.log(`PASS  ${name}`);
}

const html = fs.readFileSync(HTML_FILE, 'utf8');
const css = fs.readFileSync(CSS_FILE, 'utf8');
const jsContents = new Map(JS_FILES.map((f) => [f, fs.readFileSync(f, 'utf8')]));

// Strip CSS comments for accurate rule parsing.
const cssNoComments = css.replace(/\/\*[\s\S]*?\*\//g, '');

function extractCssRules(src) {
  const rules = [];
  let i = 0;
  const n = src.length;
  while (i < n) {
    const open = src.indexOf('{', i);
    if (open === -1) break;
    const selector = src.slice(i, open).trim();
    if (selector.startsWith('@media') || selector.startsWith('@supports')) {
      let depth = 1;
      let j = open + 1;
      while (j < n && depth > 0) {
        if (src[j] === '{') depth++;
        else if (src[j] === '}') depth--;
        j++;
      }
      rules.push(...extractCssRules(src.slice(open + 1, j - 1)));
      i = j;
    } else if (selector.startsWith('@keyframes')) {
      let depth = 1;
      let j = open + 1;
      while (j < n && depth > 0) {
        if (src[j] === '{') depth++;
        else if (src[j] === '}') depth--;
        j++;
      }
      i = j;
    } else {
      const close = src.indexOf('}', open + 1);
      if (close === -1) break;
      rules.push({ selector, body: src.slice(open + 1, close) });
      i = close + 1;
    }
  }
  return rules;
}

const cssRules = extractCssRules(cssNoComments);

test('all UI JS files pass node --check', () => {
  for (const file of JS_FILES) {
    execFileSync(process.execPath, ['--check', file], { stdio: 'pipe' });
  }
});

test('zero Unicode em-dashes in UI files', () => {
  const emDash = /\u2014/;
  const htmlEntity = /&mdash;|&#8212;|&#x2014;/i;
  for (const file of ALL_UI_FILES) {
    const content = fs.readFileSync(file, 'utf8');
    const rel = path.relative(ROOT, file);
    assert.equal(emDash.test(content), false, `Found U+2014 em-dash in ${rel}`);
    assert.equal(htmlEntity.test(content), false, `Found em-dash HTML entity in ${rel}`);
  }
});

test('zero cursor: not-allowed or cursor: help in CSS/HTML/JS', () => {
  const forbidden = /cursor\s*:\s*(not-allowed|help)\b/i;
  for (const file of ALL_UI_FILES) {
    const content = fs.readFileSync(file, 'utf8');
    const rel = path.relative(ROOT, file);
    assert.equal(forbidden.test(content), false, `Found forbidden cursor in ${rel}`);
  }
});

test('zero external http:// or https:// URLs in index.html and style.css', () => {
  const urlRe = /https?:\/\//i;
  assert.equal(urlRe.test(html), false, 'Found http(s):// URL in web/index.html');
  assert.equal(urlRe.test(css), false, 'Found http(s):// URL in web/style.css');
});

test('zero :hover translate/transform rules in style.css', () => {
  for (const rule of cssRules) {
    if (!rule.selector.includes(':hover')) continue;
    assert.equal(
      /\btransform\s*:|\btranslate\s*[:(]/i.test(rule.body),
      false,
      `Found transform/translate in :hover rule: ${rule.selector}`
    );
  }
});

test('zero font-weight or padding shifts on active/selected/pressed/expanded states', () => {
  const stateSelRe = /(:hover|:active|\[aria-selected|\[aria-pressed|\[aria-expanded|\.is-active|\.is-confirm)/;
  for (const rule of cssRules) {
    if (!stateSelRe.test(rule.selector)) continue;
    assert.equal(
      /\bfont-weight\s*:/i.test(rule.body),
      false,
      `Found font-weight change in state rule: ${rule.selector}`
    );
    assert.equal(
      /\bpadding(-[a-z]+)?\s*:/i.test(rule.body),
      false,
      `Found padding change in state rule: ${rule.selector}`
    );
  }
});

test('repeat(5, and repeat(6, are never used in style.css', () => {
  assert.equal(/repeat\(\s*[56]\s*,/i.test(cssNoComments), false, 'Found repeat(5/6, in style.css');
});

test('no justify-content: space-between on flex-direction: column rules', () => {
  for (const rule of cssRules) {
    if (/flex-direction\s*:\s*column/i.test(rule.body)) {
      assert.equal(
        /justify-content\s*:\s*space-between/i.test(rule.body),
        false,
        `Found space-between on vertical flex column: ${rule.selector}`
      );
    }
  }
});

test('no nested overflow-y: auto/scroll inside drawer beyond .sheet-scroll-body', () => {
  const scrollSelectors = cssRules
    .filter((r) => /overflow(-y)?\s*:\s*(auto|scroll)/i.test(r.body))
    .map((r) => r.selector);
  const allowed = new Set(['.sheet-scroll-body', '.feeds-grid']);
  for (const sel of scrollSelectors) {
    assert.equal(
      allowed.has(sel),
      true,
      `Unexpected vertical scroll container in style.css: ${sel}`
    );
  }
});

test('dynamic --sensor-color styling without hardcoded sensor-btn--k0..k2', () => {
  assert.match(cssNoComments, /color-mix\(in srgb,\s*var\(--sensor-color/);
  assert.equal(/sensor-(btn|dot)--k\d/.test(cssNoComments), false, 'Found hardcoded sensor-btn/dot--kN in CSS');
  assert.equal(/sensor-(btn|dot)--k\d/.test(html), false, 'Found hardcoded sensor-btn/dot--kN in HTML');
});

test('no window.confirm / alert / prompt or innerHTML in UI JS', () => {
  for (const [file, content] of jsContents) {
    const rel = path.relative(ROOT, file);
    assert.equal(/\b(window\.)?(confirm|alert|prompt)\s*\(/.test(content), false, `Found blocking dialog in ${rel}`);
    assert.equal(/\.innerHTML\b/.test(content), false, `Found innerHTML in ${rel}`);
  }
});

test('index.html has unique IDs, collapsed drawer on load, and 5 static tabs', () => {
  const idRe = /\bid="([^"]+)"/g;
  const ids = new Set();
  const dupes = [];
  let m;
  while ((m = idRe.exec(html)) !== null) {
    if (ids.has(m[1])) dupes.push(m[1]);
    ids.add(m[1]);
  }
  assert.deepEqual(dupes, [], `Duplicate IDs in index.html: ${dupes.join(', ')}`);

  assert.match(html, /<title>Crypt Studio<\/title>/);
  assert.match(html, /<aside id="controlsDrawer"[^>]*\bhidden\b/);
  assert.match(html, /<aside id="feedsTray"[^>]*\bhidden\b/);
  assert.match(html, /<script type="module" src="js\/app\.js"><\/script>/);

  const tabMatches = Array.from(
    html.matchAll(/<button[^>]*role="tab"[^>]*>([^<]+)<\/button>/g),
    (x) => x[1].trim()
  );
  assert.deepEqual(tabMatches, ['Scene', 'Rig', 'Align', 'Takes', 'View']);

  // 3DGS Avatar disclosure lives in Scene; ToF Depth Denoise (PC) lives in Rig #sectionBackground.
  const sceneStart = html.indexOf('id="panelScene"');
  const rigStart = html.indexOf('id="panelRig"');
  const alignStart = html.indexOf('id="panelAlign"');
  assert.ok(sceneStart !== -1 && rigStart > sceneStart && alignStart > rigStart);
  const sceneHtml = html.slice(sceneStart, rigStart);
  const rigHtml = html.slice(rigStart, alignStart);
  assert.match(sceneHtml, /id="btnAvatarToggle"/);
  assert.match(sceneHtml, /3DGS Avatar/);
  assert.match(sceneHtml, /data-avatar-mode="off"/);
  assert.match(sceneHtml, /data-avatar-mode="hybrid"/);
  assert.match(sceneHtml, /data-avatar-mode="avatar"/);
  assert.match(sceneHtml, /data-avatar-tier="auto"/);
  assert.match(sceneHtml, /data-avatar-tier="standalone"/);
  assert.match(sceneHtml, /data-avatar-tier="high"/);
  assert.match(sceneHtml, /id="selectAvatar"/);
  assert.match(sceneHtml, /id="avatarStatusText"[^>]*class="status-note"/);
  assert.match(sceneHtml, /id="sliderAvatarOpacity"/);
  assert.match(sceneHtml, /id="sliderAvatarBias"/);
  assert.match(sceneHtml, /id="selectAvatarTake"/);
  assert.match(sceneHtml, /id="btnAvatarFit"/);
  assert.match(sceneHtml, /id="btnAvatarExportPly"/);
  assert.equal(/id="btnPcDepthEnhance"/.test(sceneHtml), false, 'PC depth denoise moved out of Scene');
  assert.match(rigHtml, /id="btnPcDepthEnhance"/);
  assert.match(rigHtml, /ToF Depth Denoise \(PC\)/);
  assert.equal(/data-surface-polish|btnSurfacePolishToggle/i.test(html), false, 'Old polish controls removed');

  // Every aria-controls / aria-labelledby / label[for] points to an existing ID.
  for (const attr of ['aria-controls', 'aria-labelledby', 'for']) {
    const re = new RegExp(`\\b${attr}="([^"]+)"`, 'g');
    while ((m = re.exec(html)) !== null) {
      for (const target of m[1].split(/\s+/).filter(Boolean)) {
        assert.equal(ids.has(target), true, `Missing ${attr} target #${target} in index.html`);
      }
    }
  }
});

test('every DOM ID referenced in app.js and ui/*.js exists in index.html', () => {
  const htmlIds = new Set(Array.from(html.matchAll(/\bid="([^"]+)"/g), (m) => m[1]));
  const missing = [];
  const patterns = [
    /getElementById\(\s*['"]([^'"]+)['"]\s*\)/g,
    /\$\(\s*['"]([^'"]+)['"]\s*\)/g,
    /\b(?:id|valId)\s*:\s*['"]([^'"]+)['"]/g,
    /bindDisclosure\(\s*['"]([^'"]+)['"]\s*,\s*['"]([^'"]+)['"]/g,
    /querySelector(?:All)?\(\s*['"]#([A-Za-z_][\w-]*)['"]\s*\)/g,
  ];

  let checked = 0;
  for (const [file, content] of jsContents) {
    const rel = path.relative(ROOT, file);
    for (const re of patterns) {
      re.lastIndex = 0;
      let m;
      while ((m = re.exec(content)) !== null) {
        for (let g = 1; g < m.length; g++) {
          const id = m[g];
          if (!id) continue;
          checked++;
          if (!htmlIds.has(id)) {
            missing.push(`${rel}: #${id}`);
          }
        }
      }
    }
  }
  assert.ok(checked > 80, `Expected >80 ID references checked, got ${checked}`);
  assert.deepEqual(missing, [], `Missing DOM IDs:\n${missing.join('\n')}`);
});

test('all relative ES module imports resolve to existing files (except pending engine.js)', () => {
  const importRe = /\bfrom\s+['"](\.[^'"]+)['"]/g;
  for (const [file, content] of jsContents) {
    const dir = path.dirname(file);
    let m;
    while ((m = importRe.exec(content)) !== null) {
      const resolved = path.resolve(dir, m[1]);
      if (resolved === path.join(WEB, 'js/engine/engine.js')) continue;
      assert.equal(
        fs.existsSync(resolved),
        true,
        `Broken import "${m[1]}" in ${path.relative(ROOT, file)}`
      );
    }
  }
});

test('all CryptEngine calls and callbacks match WAVE2_CONTRACT.md', () => {
  const allowedMethods = new Set([
    'start', 'stop', 'dispose', 'resize',
    'setState', 'getState', 'setSource', 'setDataset',
    'stepFrame', 'triggerRebeam',
    'getCameraPresets', 'setCameraPreset', 'resetCamera',
    'setSensorVisible', 'getSensors',
    'setLiveSensorCalib', 'setLiveRigPoses', 'setLiveSensorRotations', 'pushLiveFrame',
    'removeLiveSensor', 'clearLive', 'clearLiveTextures',
    'getLatestFrame', 'getLiveSensorCalib', 'getLiveSensorDisplayRig', 'getLiveRigPoses',
    'setPlaybackCalibs', 'pushPlaybackFrame', 'setPlaybackOffset', 'clearPlayback', 'setPlaybackVisible',
    'setEnvironmentSnapshots', 'clearEnvironment', 'getEnvironmentInfo',
    'updateLiveSkeleton', 'clearLiveSkeletons', 'setCalibBalls', 'updateRemoteXrPose',
    'detectAndSnapFloor', 'snapFloorAtSeed', 'resetFloorSnap', 'getCaptureMat',
    'setSubjectParticleOptions', 'getSubjectParticleOptions',
    'setEnvParticleOptions', 'getEnvParticleOptions', 'hitParticles',
    'enterXr', 'exitXr', 'isXrPresenting',
    'setXrHostKey', 'setXrOffset', 'getXrOffset', 'resetXrOffset',
    'startOrFinishXrAlign', 'cancelXrAlign', 'getXrAlignState',
    'setFlashlightOn', 'setFlashlightOptions',
    'sampleActiveCloud', 'getDebugInfo',
    'addEcho', 'clearEchoes', 'getEchoCount',
    'forkParallelPaths', 'clearParallelPaths', 'getParallelPathCount',
    'clearTimeTrails',
    'loadAvatar', 'clearAvatar', 'setAvatarPose', 'setDemoAvatarSkeletons', 'getAvatarInfo',
  ]);
  const allowedStatic = new Set(['isXrSupported']);
  const appSrc = jsContents.get(path.join(WEB, 'js/app.js'));

  const extra = [];
  for (const m of appSrc.matchAll(/\bengine\.([A-Za-z_]\w*)\s*\(/g)) {
    if (!allowedMethods.has(m[1])) extra.push(`engine.${m[1]}`);
  }
  for (const m of appSrc.matchAll(/\bCryptEngine\.([A-Za-z_]\w*)/g)) {
    if (!allowedStatic.has(m[1])) extra.push(`CryptEngine.${m[1]}`);
  }
  assert.deepEqual(extra, [], `Non-contract CryptEngine calls: ${extra.join(', ')}`);
});

test('all exported UI helper modules (hud, feeds, transport, drawer) import cleanly without engine.js', async () => {
  // Checked synchronously below via top-level await.
});

// Run dynamic import check for pure UI modules (none import engine.js or touch DOM at module scope).
const hudMod = await import('../web/js/ui/hud.js');
const feedsMod = await import('../web/js/ui/feeds.js');
const transportMod = await import('../web/js/ui/transport.js');
const drawerMod = await import('../web/js/ui/drawer.js');

assert.equal(typeof hudMod.createHud, 'function');
assert.equal(typeof feedsMod.createFeedsTray, 'function');
assert.equal(typeof transportMod.createTransport, 'function');
assert.equal(typeof drawerMod.createDrawer, 'function');
assert.equal(hudMod.formatPointsWithUnit(42150), '42.1k pts');
assert.equal(transportMod.formatDurationMmSs(72), '01:12');
assert.equal(
  transportMod.formatRecordReadout({ state: 'recording', seconds: 12, frames: 360, bytes: 18400000, dropped: 2 }),
  'REC 00:12 \u00b7 360f \u00b7 18.4 MB \u00b7 2 dropped'
);
assert.equal(drawerMod.BALL_RADIUS_DEFAULT_CM, 10);
assert.equal(drawerMod.ROUGH_ALIGN_SECONDS, 10);
assert.equal(drawerMod.SLIDER_DEBOUNCE_MS, 100);
assert.deepEqual(transportMod.PLAYBACK_SPEEDS, [0.25, 0.5, 1, 1.5, 2]);
console.log('PASS  UI module imports and pure formatters');
passed++;

console.log(`\nAll ${passed} UI static checks passed.`);
