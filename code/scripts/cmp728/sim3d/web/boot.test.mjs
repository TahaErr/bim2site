// Tests of boot.js, the page's start-up safety net. Run from the project root:
// node --test "scripts/cmp728/sim3d/web/*.test.mjs" (the quoted glob). Fake canvases only; no browser.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { LOADING, WAIT_MS, webglStatus, failMessage, describeEvent } from './boot.js';

const DEBUG_RENDERER = 37446;                              // WEBGL_debug_renderer_info.UNMASKED_RENDERER_WEBGL
const fakeGl = (renderer, lost) => ({
  RENDERER: 7937,
  getExtension: (n) => {
    if (n === 'WEBGL_debug_renderer_info') return { UNMASKED_RENDERER_WEBGL: DEBUG_RENDERER };
    if (n === 'WEBGL_lose_context') return { loseContext: () => lost.push(renderer) };
    return null;
  },
  getParameter: (p) => (p === DEBUG_RENDERER ? renderer : 'WebKit WebGL'),
});
const fakeDoc = (gl) => ({ createElement: () => ({ getContext: (kind) => (kind === 'webgl2' ? gl : null) }) });

test('boot: no WebGL 2 context reads as none, and so does a canvas that throws', () => {
  assert.equal(webglStatus(fakeDoc(null)), 'none');
  assert.equal(webglStatus({ createElement: () => { throw new Error('no canvas'); } }), 'none');
});

test('boot: a software renderer is told apart from a graphics card, and the test context is released', () => {
  const lost = [];
  const soft = [
    'ANGLE (Google, Vulkan 1.3.0 (SwiftShader Device (Subzero) (0x0000C0DE)), SwiftShader driver)',
    'ANGLE (Microsoft, Microsoft Basic Render Driver Direct3D11 vs_5_0 ps_5_0, D3D11)',
    'llvmpipe (LLVM 15.0.7, 256 bits)',
  ];
  for (const r of soft) assert.equal(webglStatus(fakeDoc(fakeGl(r, lost))), 'software', r);
  const card = 'ANGLE (NVIDIA, NVIDIA GeForce RTX 4060 Laptop GPU (0x000028E0) Direct3D11 vs_5_0 ps_5_0, D3D11)';
  assert.equal(webglStatus(fakeDoc(fakeGl(card, lost))), 'hardware');
  assert.equal(lost.length, soft.length + 1, 'every test context is given back');
});

test('boot: the messages name the cause in plain Turkish', () => {
  assert.match(failMessage('none', 'Error creating WebGL context.'), /WebGL 2/);
  assert.match(failMessage('none', null), /grafik hızlandırma/);
  assert.match(failMessage('hardware', '/web/app.js yüklenemedi'), /^Sayfa başlatılamadı: \/web\/app\.js yüklenemedi\./);
  assert.match(failMessage('software', 'x'), /^Sayfa başlatılamadı: x\./);
  assert.match(failMessage('software', null), /yazılımla/);
  assert.match(failMessage('hardware', null), /^Hâlâ yükleniyor…/);
  assert.ok(WAIT_MS >= 15000, 'a slow machine gets time before the page says it is slow');
  const three = 'Error creating WebGL context with your selected attributes.';   // most errors end in a period
  assert.equal(failMessage('hardware', three),
    `Sayfa başlatılamadı: ${three} Sayfayı yenile (F5); sürerse bu yazıyı gönder.`);
});

test('boot: an event is described by what failed', () => {
  const win = {};
  const script = { tagName: 'SCRIPT', getAttribute: (k) => (k === 'src' ? '/web/app.js' : null) };
  // a module that does not load fails at the top-level script element, whichever file of its graph failed
  assert.equal(describeEvent({ target: script }, win), '/web/app.js ya da yüklediği dosyalardan biri yüklenemedi');
  assert.equal(describeEvent({ target: win, error: new Error('boom'), message: 'Uncaught Error: boom' }, win), 'boom');
  assert.equal(describeEvent({ reason: new Error('rejected') }, win), 'rejected');
  assert.equal(describeEvent({ reason: 'plain text' }, win), 'plain text');
  assert.equal(describeEvent({ target: win, message: 'only a message' }, win), 'only a message');
  assert.equal(describeEvent({}, win), 'bilinmeyen hata');
});

test('boot: index.html loads boot.js before app.js, and its HUD starts with the text boot.js watches', () => {
  const html = readFileSync(new URL('./index.html', import.meta.url), 'utf8');
  const boot = html.indexOf('<script type="module" src="/web/boot.js"></script>');
  const app = html.indexOf('<script type="module" src="/web/app.js"></script>');
  const map = html.indexOf('<script type="importmap">');
  assert.ok(boot >= 0 && app > boot, 'boot.js comes first');
  assert.ok(map >= 0 && map < boot, 'after the importmap, which must be there');
  assert.ok(html.includes(`<div class="hud" id="hud">${LOADING}</div>`));
});
