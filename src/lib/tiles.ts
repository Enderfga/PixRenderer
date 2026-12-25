/** The tile engine behind every moving picture on this page: a picture is finished token by token, and each token
 *  passes the four denoising steps on its way. The grid is the model's own, 40 x 22 tokens and 80 x 44 latents. */
export const COLS = 40, ROWS = 22, ASPECT = 1280 / 704, STEPS = [1, 0.8, 0.5, 0.16];
export type Src = CanvasImageSource; export type Box = { x: number; y: number; w: number; h: number };
type G = CanvasRenderingContext2D;
export const clamp = (v: number, a = 0, b = 1) => Math.max(a, Math.min(b, v));
export const inOut = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2);
export const reduced = () => typeof window !== 'undefined' && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

export function hash(a: number, b: number, c: number) {
  let h = Math.imul(a, 374761393) ^ Math.imul(b, 668265263) ^ Math.imul(c, 506952113);
  h = Math.imul(h ^ (h >>> 13), 1274126177); return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}
const GAUSS = new Float32Array(4096); let filled = false;
function gauss(a: number, b: number, c: number) {
  if (!filled) { for (let i = 0; i < 4096; i++) GAUSS[i] = Math.sqrt(-2 * Math.log(hash(i, 3, 1) + 1e-6)) * Math.cos(6.28318 * hash(i, 9, 2)); filled = true; }
  return GAUSS[(hash(a, b, c) * 4096) | 0];
}
const canvas = (w: number, h: number) => { const c = document.createElement('canvas'); c.width = w; c.height = h; const g = c.getContext('2d', { willReadFrequently: true })!; g.imageSmoothingQuality = 'high'; return [c, g] as const; };

export class Tiles {
  private far = canvas(10, 6); private low = canvas(80, 44); private mos = canvas(80, 44); private mask = canvas(COLS, ROWS); private layer = canvas(8, 8);
  /** Draws `src` over `at`. state(c, r) < 0 leaves the token alone, 0 to 4 is one of the four steps, 4 and up is finished. */
  wave(g: G, src: Src, from: Box | null, at: Box, state: (c: number, r: number) => number, tick = 0) {
    const put = (t: G, x: number, y: number, w: number, h: number) => (from ? t.drawImage(src, from.x, from.y, from.w, from.h, x, y, w, h) : t.drawImage(src, x, y, w, h));
    const s = new Float32Array(COLS * ROWS); let act = 0, fin = 0;
    for (let r = 0; r < ROWS; r++) for (let c = 0; c < COLS; c++) { const p = state(c, r); s[r * COLS + c] = p; if (p >= 4) fin++; else if (p >= 0) act++; }
    if (fin === COLS * ROWS) { put(g, at.x, at.y, at.w, at.h); return; }
    if (fin) {
      const [m, mg] = this.mask, d = mg.createImageData(COLS, ROWS); for (let i = 0; i < s.length; i++) d.data[i * 4 + 3] = s[i] >= 4 ? 255 : 0; mg.putImageData(d, 0, 0);
      const t = g.getTransform(), W = Math.max(1, Math.round(at.w * t.a)), H = Math.max(1, Math.round(at.h * t.d)), [l, lg] = this.layer; if (l.width !== W || l.height !== H) { l.width = W; l.height = H; }
      lg.globalCompositeOperation = 'copy'; lg.imageSmoothingEnabled = false; lg.drawImage(m, 0, 0, W, H); lg.globalCompositeOperation = 'source-in'; lg.imageSmoothingEnabled = true; put(lg, 0, 0, W, H); g.drawImage(l, at.x, at.y, at.w, at.h);
    }
    if (!act) return;
    const [lc, lx] = this.low, [fc, fx] = this.far, [mc, mx] = this.mos; void lc; void fc; put(lx, 0, 0, 80, 44); put(fx, 0, 0, 10, 6);
    const px = lx.getImageData(0, 0, 80, 44).data, soft = fx.getImageData(0, 0, 10, 6).data, o = mx.createImageData(80, 44);
    for (let r = 0; r < ROWS; r++) for (let c = 0; c < COLS; c++) {
      const p = s[r * COLS + c]; if (p < 0 || p >= 4) continue; const k = STEPS[p | 0];
      for (let v = 0; v < 2; v++) for (let u = 0; u < 2; u++) {
        const i = c * 2 + u, j = r * 2 + v, q = (j * 80 + i) * 4, a = clamp((i + 0.5) / 8 - 0.5, 0, 8.999), b = clamp((j + 0.5) / 7.333 - 0.5, 0, 4.999), x = a | 0, y = b | 0, e = a - x, f = b - y, l = gauss(i, j, tick) * 34;
        for (let n = 0; n < 3; n++) {
          const z = (m: number, w: number) => soft[(w * 10 + m) * 4 + n], base = 52 + 0.56 * ((z(x, y) * (1 - e) + z(x + 1, y) * e) * (1 - f) + (z(x, y + 1) * (1 - e) + z(x + 1, y + 1) * e) * f);
          o.data[q + n] = px[q + n] * (1 - k) + (base + l + (n === 1 ? 0 : gauss(i, j, tick + 101 + n) * 11)) * k;
        }
        o.data[q + 3] = 255;
      }
    }
    mx.putImageData(o, 0, 0); g.imageSmoothingEnabled = false; g.drawImage(mc, at.x, at.y, at.w, at.h); g.imageSmoothingEnabled = true;
  }
}
/** Calls `draw` on every frame while the element is on screen, and once when motion is unwanted. */
export function onScreen(el: Element, draw: (now: number) => void, still?: () => void) {
  if (reduced()) { still?.(); const t = window.setInterval(() => still?.(), 400); const s = window.setTimeout(() => window.clearInterval(t), 5000); return () => { window.clearInterval(t); window.clearTimeout(s); }; }
  let raf = 0, seen = false; const tick = (now: number) => { draw(now); raf = seen ? requestAnimationFrame(tick) : 0; };
  const io = new IntersectionObserver(([e]) => { seen = e.isIntersecting; if (seen && !raf) raf = requestAnimationFrame(tick); }, { rootMargin: '80px' }); io.observe(el);
  return () => { io.disconnect(); cancelAnimationFrame(raf); };
}
/** Keeps a canvas at device resolution; returns its size in CSS pixels. */
export function fit(c: HTMLCanvasElement, g: G) { const d = Math.min(2, window.devicePixelRatio || 1), w = c.clientWidth, h = c.clientHeight, W = Math.round(w * d), H = Math.round(h * d); if (c.width !== W || c.height !== H) { c.width = W; c.height = H; } g.setTransform(d, 0, 0, d, 0, 0); g.imageSmoothingQuality = 'high'; return { w, h }; }
export const INK = '#3570bc', AMBER = '#f4ab1b', GOLD = '#f4ab1b';
export function square(g: G, x: number, y: number, s: number, color = AMBER) { g.fillStyle = color; g.beginPath(); g.roundRect(x, y, s, s, s * 0.1); g.fill(); }
export const picture = (src: string) => { const i = new Image(); i.decoding = 'async'; i.src = src; return i; };
export const ready = (i: HTMLImageElement) => i.complete && i.naturalWidth > 0;
