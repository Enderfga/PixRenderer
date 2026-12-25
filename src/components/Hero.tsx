import { useEffect, useRef } from 'react';
import { asset, media } from '../lib/assets';
import { ASPECT, Tiles, fit, onScreen, picture, ready, reduced, INK } from '../lib/tiles';

type Strip = { frames: number; structure: string; looks: string[] };

/** A strip of the drive moves right. Left of the frame it is structure, inside it takes four steps, right of it it is finished. */
function StripCanvas({ strip }: { strip: Strip }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current!, g = c.getContext('2d')!, t = new Tiles(), n = strip.frames, total = n * strip.looks.length;
    const load = (k: string) => Array.from({ length: n }, (_, i) => picture(media(`media/hero/${k}-${String(i + 1).padStart(2, '0')}.webp`)));
    const structure = load(strip.structure), looks = [load(strip.looks[0])];
    // the other looks wait until the page has loaded; until then the first one stands in
    const rest = () => { strip.looks.slice(1).forEach((k, i) => { looks[i + 1] = load(k); }); }; const later = window.setTimeout(() => (document.readyState === 'complete' ? rest() : window.addEventListener('load', rest, { once: true })), 2500);
    const paint = (now: number) => {
      const { w: W, h: H } = fit(c, g), tight = W < 700 ? 0.6 : 1, w = H * ASPECT * tight, gap = Math.max(4, Math.round(H / 60)), step = w + gap, loop = total * step, still = reduced();
      const s = still ? step * 9.6 : (now / 1000) * Math.max(30, W / 30) + step * 5, ap = Math.min(w * 0.62, W * 0.36), a = Math.round((W - ap) / 2), band = ap / 4, tick = still ? 1 : Math.floor(now / 90);
      g.clearRect(0, 0, W, H); const draw = (im: HTMLImageElement, x: number, l: number, r: number) => { const L = Math.max(x, l), R = Math.min(x + w, r); if (R <= L || !ready(im)) return; const k = im.naturalHeight / H, o = (im.naturalWidth - w * k) * 0.56; g.drawImage(im, o + (L - x) * k, 0, (R - L) * k, im.naturalHeight, L, 0, R - L, H); };
      for (let i = 0; i < total; i++) {
        let x = (((s - i * step) % loop) + loop) % loop - step; if (x > W) x -= loop; if (x + w < 0 || x > W) continue;
        const A = structure[i % n], B0 = looks[Math.floor(i / n)]?.[i % n], B = B0 && ready(B0) ? B0 : looks[0][i % n]; draw(A, x, -1e5, a); draw(B, x, a + ap, 1e5);
        for (let q = 0; q < 4; q++) { const l = a + q * band; if (l > x + w || l + band < x || !ready(B)) continue; g.save(); g.beginPath(); g.rect(l, 0, band, H); g.clip(); g.beginPath(); g.rect(Math.max(l, x), 0, Math.min(l + band, x + w) - Math.max(l, x), H); g.clip(); t.wave(g, B, null, { x: x - (H * ASPECT - w) * 0.56, y: 0, w: H * ASPECT, h: H }, () => q, tick + i * 7); g.restore(); }
      }
      g.strokeStyle = INK; g.lineWidth = 2; g.strokeRect(a, 1, ap, H - 2); g.strokeStyle = 'rgba(255,255,255,.5)'; g.lineWidth = 1; for (let q = 1; q < 4; q++) { g.beginPath(); g.moveTo(a + q * band, 2); g.lineTo(a + q * band, H - 2); g.stroke(); }
    };
    const stop = onScreen(c, paint, () => paint(0)); return () => { window.clearTimeout(later); window.removeEventListener('load', rest); stop(); };
  }, [strip]);
  return <canvas ref={ref} className="strip" role="img" aria-label="Grey structure frames enter from the left, pass four denoising steps and leave on the right as finished video" />;
}

export default function Hero({ title, strip }: { title: string; strip: Strip }) {
  return <section className="hero" id="top">
    <h1 className="word"><img src={asset('brand/letters.svg')} alt="PixRenderer" width="554" height="78" /><i className="slot word-dot" data-slot /></h1>
    <p className="sub">{title.replace(/^PixRenderer:\s*/, '')}</p>
    <StripCanvas strip={strip} />
    <noscript><img src={media(`media/hero/${strip.looks[0]}-04.webp`)} alt="A finished frame: a camper van on a coast road" /></noscript>
    <div className="strip-text" aria-hidden="true"><b>Structure in.</b><span>Four steps, no VAE</span><b>Pixels out.</b></div>
    <p className="say">A game engine or an agent sends rough structure. Finished video comes back while the structure is still arriving.</p>
  </section>;
}
