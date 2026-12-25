import { useEffect, useRef, useState } from 'react';
import { media } from '../lib/assets';
import { COLS, ROWS, GOLD, Tiles, fit, hash, reduced, square } from '../lib/tiles';

type Item = { key: string; name: string; looks: string[]; light?: boolean };
const HOLD = 62, SPREAD = 760; // milliseconds: one denoising step, and the front from one corner to the other

/** One structure video and up to three finished looks of it. They share a file, tiled 2 x 2, so they stay in step.
 *  A tap finishes the picture from that token outwards; under the pointer the picture is finished ahead of time. */
export default function Stage({ items }: { items: Item[] }) {
  const box = useRef<HTMLDivElement>(null), dot = useRef<HTMLElement>(null), canvas = useRef<HTMLCanvasElement>(null), video = useRef<HTMLVideoElement>(null), [tab, setTab] = useState(0), [view, setView] = useState(0), item = items[tab];
  const st = useRef({ under: 0, over: 0, born: -1, at: [20, 11] as [number, number], pointer: null as [number, number] | null, lens: new Float32Array(COLS * ROWS), next: 0, done: 0, free: true, views: 4 });
  const tap = (look: number, at?: [number, number]) => { const s = st.current; if (look === s.over && s.born < 0) return; if (s.born >= 0) s.under = s.over; s.over = look; s.at = at ?? s.at; s.born = performance.now(); s.lens.fill(0); setView(look); };
  useEffect(() => { const s = st.current; s.views = item.looks.length + 1; s.under = s.over = 0; s.born = -1; s.lens.fill(0); s.next = performance.now() + 1100; setView(0); const v = video.current!; v.load(); if (!reduced()) void v.play().catch(() => {}); }, [tab]);
  useEffect(() => {
    const c = canvas.current!, v = video.current!, g = c.getContext('2d')!, t = new Tiles(), s = st.current; let raf = 0, seen = false, prev = 0;
    const part = (i: number) => ({ x: (i % 2) * v.videoWidth / 2, y: Math.floor(i / 2) * v.videoHeight / 2, w: v.videoWidth / 2, h: v.videoHeight / 2 });
    const show = (i: number, W: number, H: number) => { const p = part(i); g.drawImage(v, p.x, p.y, p.w, p.h, 0, 0, W, H); };
    const paint = (now: number) => {
      raf = seen ? requestAnimationFrame(paint) : 0; const dt = Math.min(60, now - prev); prev = now; const { w: W, h: H } = fit(c, g); if (v.readyState < 2 || !v.videoWidth) return;
      const [c0, r0] = s.at, far = Math.max(Math.hypot(c0, r0), Math.hypot(COLS - c0, r0), Math.hypot(c0, ROWS - r0), Math.hypot(COLS - c0, ROWS - r0)), tick = Math.floor(now / 80); show(s.under, W, H);
      if (s.born >= 0) { t.wave(g, v, part(s.over), { x: 0, y: 0, w: W, h: H }, (a, b) => (now - s.born - Math.hypot(a - c0, b - r0) / far * SPREAD - hash(a, b, 5) * 110) / HOLD, tick); if (now - s.born > SPREAD + 110 + 4 * HOLD + 30) { s.under = s.over; s.born = -1; s.done = now; s.next = now + (s.over ? 2600 : 1300); } }
      else if (s.under === 0) { let any = false; const p = s.pointer; for (let r = 0; r < ROWS; r++) for (let a = 0; a < COLS; a++) { const i = r * COLS + a, on = p && Math.hypot(a - p[0], (r - p[1]) * 1.05) < 4.6 + hash(a, r, 1) * 1.3; s.lens[i] = Math.max(0, Math.min(4.2, s.lens[i] + (on ? dt / 34 : -dt / 90))); if (s.lens[i] > 0) any = true; } if (any) t.wave(g, v, part(1), { x: 0, y: 0, w: W, h: H }, (a, b) => (s.lens[b * COLS + a] > 0 ? Math.min(4, s.lens[b * COLS + a]) : -1), tick); }
      if (s.free && !s.pointer && s.born < 0 && now > s.next && !reduced()) { const look = (s.under + 1) % s.views; tap(look, look ? [6 + Math.floor(Math.random() * 28), 5 + Math.floor(Math.random() * 12)] : [2, 19]); }
      const [px, py] = s.pointer ?? s.at, z = W / COLS, d = dot.current, k = s.under && s.born < 0 && !s.pointer ? 0.3 ** Math.min(1, Math.max(0, now - s.done) / 420) : 1; if (box.current?.dataset.live) square(g, (px + (1 - k) / 2) * z, py * H / ROWS + (1 - k) / 2 * z, z * k, GOLD); if (d) { d.style.left = `${px / COLS * 100}%`; d.style.top = `${py / ROWS * 100}%`; }
    };
    const io = new IntersectionObserver(([e]) => { seen = e.isIntersecting; if (seen) { if (!reduced()) void v.play().catch(() => {}); if (!raf) raf = requestAnimationFrame(paint); } else v.pause(); }, { rootMargin: '60px' }); io.observe(c);
    return () => { io.disconnect(); cancelAnimationFrame(raf); };
  }, []);
  const where = (e: React.PointerEvent | React.MouseEvent): [number, number] => { const r = canvas.current!.getBoundingClientRect(); return [Math.max(0, Math.min(COLS - 1, Math.floor((e.clientX - r.left) / r.width * COLS))), Math.max(0, Math.min(ROWS - 1, Math.floor((e.clientY - r.top) / r.height * ROWS)))]; };
  return <section className="band night" id="structures">
    <h2>Any structure, many looks.</h2>
    <div className="tabs scrolls" role="tablist" aria-label="Kind of structure">{items.map((x, i) => <button key={x.key} role="tab" aria-selected={tab === i} onClick={() => { st.current.free = true; setTab(i); }}>{x.name}</button>)}</div>
    <div className="stage" ref={box}>
      <video ref={video} src={media(`media/stage/${item.key}.mp4`)} poster="" muted loop playsInline preload={reduced() ? "auto" : "metadata"} />
      <canvas ref={canvas} role="img" aria-label={`${item.name} rendered in several looks`} onPointerMove={e => { if (e.pointerType === 'mouse') st.current.pointer = where(e); }} onPointerLeave={() => { if (st.current.pointer) st.current.at = st.current.pointer; st.current.pointer = null; st.current.done = performance.now(); st.current.next = performance.now() + 1800; }} onClick={e => { st.current.free = false; tap((view + 1) % st.current.views || 1, where(e)); }} />
      <i ref={dot} className="slot stage-dot" data-slot data-tone="gold" />
    </div>
    <div className="looks" role="group" aria-label="Look">{['Structure', ...item.looks].map((n, i) => <button key={n + i} className={i ? '' : 'input'} aria-pressed={view === i} onClick={() => { st.current.free = false; tap(i); }}>{n}</button>)}<span className="hint">Move over the picture or tap it</span></div>
  </section>;
}
