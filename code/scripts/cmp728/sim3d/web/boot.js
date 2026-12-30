// boot.js -- the page's start-up safety net, loaded before app.js (index.html).
//
// When app.js cannot start, it writes the reason into the HUD in plain Turkish instead of leaving the first text
// ('Yükleniyor…') on screen: a script that does not load, an error while the page starts (a browser without WebGL 2
// fails in app.js's first lines, where three.js creates its renderer), or a start that takes longer than WAIT_MS.
// It writes only while the HUD still shows that first text, so it never overwrites the running page; app.js replaces
// the HUD as soon as it draws its first frame. A start() that fails before that reaches it too: app.js rethrows the
// error after writing its own status line, and the unhandled rejection lands here.
// Exported for the tests: LOADING, WAIT_MS, webglStatus, failMessage, describeEvent.

export const LOADING = 'Yükleniyor…';                     // the HUD's first text in index.html
export const WAIT_MS = 25000;

/** 'hardware' | 'software' | 'none': whether this browser can draw WebGL 2, and whether on a graphics card. */
export function webglStatus(doc) {
  let gl = null;
  try {
    gl = doc.createElement('canvas').getContext('webgl2');
  } catch (e) {
    gl = null;
  }
  if (!gl) return 'none';
  let name = '';
  try {
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    name = String(gl.getParameter(ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER) || '');
  } catch (e) {
    name = '';
  }
  try {
    const lose = gl.getExtension('WEBGL_lose_context');  // give the test context back at once
    if (lose) lose.loseContext();
  } catch (e) { /* nothing to give back */ }
  return /swiftshader|basic render|llvmpipe|software/i.test(name) ? 'software' : 'hardware';
}

/** The HUD text for a start that failed: error is a message, or null when the start only took too long. */
export function failMessage(webgl, error) {
  if (webgl === 'none') {
    return '3B çizim başlatılamadı: bu tarayıcıda WebGL 2 (ekran kartıyla çizim) kullanılamıyor. Chrome\'da Ayarlar > ' +
      'Sistem > "Kullanılabilir olduğunda grafik hızlandırmayı kullan" açık olmalı; açıp Chrome\'u yeniden başlat. ' +
      'Uzak masaüstüyle bağlıysan ekran kartı o oturumda kullanılamıyor olabilir.';
  }
  if (error) {
    const reason = String(error).trim().replace(/\.$/, '');       // most error texts already end in a period
    return `Sayfa başlatılamadı: ${reason}. Sayfayı yenile (F5); sürerse bu yazıyı gönder.`;
  }
  if (webgl === 'software') {
    return 'Hâlâ yükleniyor… Bu tarayıcı 3B çizimi ekran kartı olmadan, yazılımla yapıyor; hazırlık çok uzun ' +
      'sürebilir. Grafik hızlandırma açılırsa hızlanır.';
  }
  return 'Hâlâ yükleniyor… Hazırlık beklenenden uzun sürüyor. Biraz daha bekle ya da sayfayı yenile (F5).';
}

/** What an 'error' or 'unhandledrejection' event says failed. win: the window (an event on it is not a script). */
export function describeEvent(ev, win) {
  const t = ev && ev.target;
  if (t && t !== win && t.tagName === 'SCRIPT') {
    // a module graph that does not load fails at its top-level script element, whichever of its files failed
    return `${t.getAttribute('src') || 'bir betik'} ya da yüklediği dosyalardan biri yüklenemedi`;
  }
  const e = ev && (ev.error || ev.reason);
  return String((e && e.message) || (ev && ev.message) || e || 'bilinmeyen hata');
}

if (typeof window !== 'undefined' && typeof document !== 'undefined') {
  const hud = () => document.getElementById('hud');
  const stillLoading = () => {
    const h = hud();
    return Boolean(h) && h.textContent === LOADING;
  };
  const show = (error) => {
    if (stillLoading()) hud().textContent = failMessage(webglStatus(document), error);
  };
  window.addEventListener('error', (ev) => show(describeEvent(ev, window)), true);   // capture: script loads too
  window.addEventListener('unhandledrejection', (ev) => show(describeEvent(ev, window)));
  setTimeout(() => show(null), WAIT_MS);
}
