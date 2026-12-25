import { useEffect, useRef, useState } from 'react';
import { media } from '../lib/assets';
import { Tiles, clamp, fit, inOut, onScreen, picture, ready, reduced, INK } from '../lib/tiles';

type Part = { enc: number; pre: number; den: number; dec: number; per: number };
type Stop = Part & { key: string; tab: string; line: string };
type Props = { base: Part; stops: Stop[]; tiles: { in: string; out: string; tiles: number }; stats: { value: string; text: string; more?: string }[] };
const KEYS: (keyof Part)[] = ['enc', 'pre', 'den', 'dec', 'per'], SLATE = '#7089ab', WASH = '#e0ebf0';
const mix = (a: Part, b: Part, t: number) => Object.fromEntries(KEYS.map(k => [k, a[k] + (b[k] - a[k]) * t])) as Part;

/** Two lanes on one clock. Along a lane, distance is time: a block of 12 frames moves at a constant speed and every
 *  part of the pipeline is as wide as the time it takes. */
export default function Lanes({ base, stops, tiles, stats }: Props) {
  const ref = useRef<HTMLCanvasElement>(null), [stop, setStop] = useState(0), goal = useRef(0), touched = useRef(false);
  const draw = useRef<() => void>(() => {});
  const choose = (i: number) => { touched.current = true; goal.current = i; setStop(i); if (reduced()) window.setTimeout(() => draw.current(), 0); };
  useEffect(() => {
    const c = ref.current!, g = c.getContext('2d')!, engine = new Tiles(), IN = picture(media(tiles.in)), OUT = picture(media(tiles.out)); let start = -1, shown: Part = { ...stops[0] }, from: Part = { ...stops[0] }, last = 0, turn = -1e9, epoch = 0;
    const paint = (now: number) => {
      const { w: W, h: H } = fit(c, g), small = W < 700; if (start < 0) start = now; const t = now - start;
      if (!touched.current && !reduced()) { const auto = small ? 2 : t > 3600 ? 2 : t > 1800 ? 1 : 0; if (auto !== goal.current && t < 5000) { goal.current = auto; setStop(auto); } } else if (reduced() && !touched.current) goal.current = 2;
      if (goal.current !== last) { from = shown; last = goal.current; turn = now; } const p = reduced() ? 1 : inOut(clamp((now - turn) / 460)); shown = mix(from, stops[last], p); if (p < 1 && last) epoch = now;
      const laneH = (H - (small ? 64 : 84)) / 2, th = laneH - (small ? 40 : 44), tw = th * 1280 / 704, unit = small ? W * 0.46 : W * 0.5, x0 = small ? tw * 0.62 : tw + 18, speed = unit / 3.4, run = reduced() ? 7.6 : (now - epoch) / 1000 + 6.6;
      g.clearRect(0, 0, W, H);
      const lane = (top: number, L: Part, ours: boolean, title: string, tail: string) => {
        const y = top + (small ? 26 : 32), h = th + 16, mid = y + h / 2, col = ours ? INK : '#566d88', e = L.enc * unit, q = L.pre * unit, d = L.den * unit, f = L.dec * unit, A = x0, B = A + e, S = B + q, E = S + d, O = E + f;
        g.fillStyle = col; g.font = `650 ${small ? 14 : 19}px Figtree`; g.textAlign = 'left'; g.fillText(title, 0, top + (small ? 16 : 20)); if (!small) { g.font = '560 17px Figtree'; g.fillStyle = '#566d88'; g.textAlign = 'center'; g.fillText('four steps', B + (q + d) / 2, top + 20); if (tail) { g.textAlign = 'left'; g.fillText(tail, E + 2, top + 20); } g.textAlign = 'left'; } g.fillStyle = WASH; g.fillRect(0, mid - th / 2 - 8, W, th + 16);
        for (let n = 0; n < 40; n++) {
          const x = run * speed - tw - n * L.per * unit; if (x > W) continue; if (x < -tw) break; const k = n % tiles.tiles, at = { x, y: mid - th / 2, w: tw, h: th }, src = { x: k * 480, y: 0, w: 480, h: 264 };
          const cut = (l: number, r: number, fn: () => void) => { const a = Math.max(l, x), b = Math.min(r, x + tw); if (b <= a) return; g.save(); g.beginPath(); g.rect(a, at.y, b - a, th); g.clip(); fn(); g.restore(); };
          if (ready(IN)) cut(-1e4, A, () => g.drawImage(IN, src.x, 0, 480, 264, at.x, at.y, tw, th));
          if (ready(OUT)) { const tick = Math.floor(now / 90) + n * 31; cut(B, S, () => engine.wave(g, OUT, src, at, () => 0, tick)); for (let s = 0; s < 4; s++) cut(S + s * d / 4, S + (s + 1) * d / 4, () => engine.wave(g, OUT, src, at, () => s, tick)); cut(O, 1e5, () => g.drawImage(OUT, src.x, 0, 480, 264, at.x, at.y, tw, th)); }
        }
        const block = (x: number, w: number, s: string) => { g.fillStyle = ours ? INK : SLATE; g.fillRect(x, y, Math.max(w, 5), h); if (w > (small ? 60 : 90)) { g.fillStyle = '#fff'; g.font = `600 ${small ? 13 : 18}px Figtree`; g.textAlign = 'center'; g.fillText(s, x + w / 2, mid + 6); } };
        g.strokeStyle = col; g.lineWidth = 2; g.strokeRect(B + 1, y + 1, q + d - 2, h - 2); g.globalAlpha = 0.3; g.lineWidth = 1; for (let s = 1; s < 4; s++) { g.beginPath(); g.moveTo(S + s * d / 4, y); g.lineTo(S + s * d / 4, y + h); g.stroke(); } g.globalAlpha = 1; block(A, e, ''); block(E, f, small ? 'decoder' : 'VAE decoder');
        if (e > 24 && !small) { g.save(); g.translate(A + e / 2 + 6, mid); g.rotate(-Math.PI / 2); g.fillStyle = '#fff'; g.font = '600 18px Figtree'; g.textAlign = 'center'; g.fillText('encoder', 0, 0); g.restore(); }
      };
      lane(0, base, false, 'With a 3D VAE', ''); lane(laneH + (small ? 40 : 52), shown, true, last === 2 ? 'PixRenderer' : last === 1 ? 'With our encoder' : 'The same model', last === 2 ? 'readout' : '');
    };
    draw.current = () => { for (let k = 0; k < 90; k++) paint(k * 40); };
    return onScreen(c, paint, () => paint(0));
  }, [base, stops, tiles]);
  return <section className="band" id="efficiency">
    <h2>No VAE at either end<i className="slot" data-slot /></h2>
    <div className="lane-head"><div className="switch" role="radiogroup" aria-label="Parts of the pipeline">{stops.map((s, i) => <button key={s.key} role="radio" aria-checked={stop === i} tabIndex={stop === i ? 0 : -1} onClick={() => choose(i)} onKeyDown={e => { const d = e.key === 'ArrowRight' ? 1 : e.key === 'ArrowLeft' ? -1 : 0; if (d) { const n = (i + d + stops.length) % stops.length; choose(n); (e.currentTarget.parentElement!.children[n] as HTMLElement).focus(); } }}>{i ? '+ ' : ''}{s.tab}</button>)}</div><p aria-live="polite">{stops[stop].line}</p></div>
    <div className="card"><canvas ref={ref} className="lanes" role="img" aria-label="Two pipelines on one clock. Without the VAE the second one finishes 2.1 times as many frames in the same time." />
    <p className="axis"><span>Distance is time. Each picture is a block of 12 frames.</span></p></div>
    <dl className="stats">{stats.map(s => <div key={s.value}><dt>{s.value}</dt><dd>{s.text}{s.more && <small>{s.more}</small>}</dd></div>)}</dl>
  </section>;
}
