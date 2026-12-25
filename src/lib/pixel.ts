/** There is one golden pixel on the page. It sits in the slot of the section being read and hops to the next one:
 *  first up or down, then across, the way it moves in the film. */
export function goldenPixel() {
  const px = document.createElement('i'); px.className = 'gold-pixel'; px.setAttribute('aria-hidden', 'true'); document.body.appendChild(px);
  const slots = () => [...document.querySelectorAll<HTMLElement>('[data-slot]')].filter(e => e.offsetParent !== null || e.getClientRects().length), calm = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  let at: HTMLElement | null = null, run: Animation | null = null;
  const box = (e: HTMLElement) => { const r = e.getBoundingClientRect(); return { x: r.left + window.scrollX, y: r.top + window.scrollY, s: r.width }; };
  const set = (b: { x: number; y: number; s: number }) => { px.style.transform = `translate(${b.x}px,${b.y}px)`; px.style.width = px.style.height = `${b.s}px`; };
  const pick = () => {
    const line = window.scrollY + window.innerHeight * 0.58, all = slots(); if (!all.length) return null;
    const end = window.scrollY + window.innerHeight > document.documentElement.scrollHeight - 40; if (end) return all[all.length - 1];
    const top = (e: HTMLElement) => { const s = e.closest('section, footer') ?? e; return s.getBoundingClientRect().top + window.scrollY; };
    if (window.scrollY < 40) return all[0];
    let best = all[0]; for (const e of all) if (top(e) <= line) best = e; return best;
  };
  const stage = (e: HTMLElement | null, on: boolean) => { const s = e?.closest<HTMLElement>('.stage'); if (s) s.dataset.live = on ? '1' : ''; px.style.visibility = s && on ? 'hidden' : 'visible'; };
  const go = (force = false) => {
    const next = pick(); if (!next) return; const b = box(next), gold = next.dataset.tone === 'gold';
    if (next === at && !force) { if (!run || run.playState === 'finished') set(b); return; }
    const from = px.getBoundingClientRect(), a = { x: from.left + window.scrollX, y: from.top + window.scrollY, s: from.width }; const first = !at; stage(at, false); at = next; px.classList.toggle('bright', gold); run?.cancel(); set(b);
    if (first || calm) { stage(next, true); return; }
    const y0 = Math.max(a.y, window.scrollY - 60), t = (x: number, y: number) => `translate(${x}px,${y}px)`, m = (a.s + b.s) / 2;
    run = px.animate([{ transform: t(a.x, y0), width: `${a.s}px`, height: `${a.s}px`, easing: 'cubic-bezier(.5,0,.2,1)' }, { transform: t(a.x, b.y), width: `${m}px`, height: `${m}px`, offset: 0.55, easing: 'cubic-bezier(.5,0,.2,1)' }, { transform: t(b.x, b.y), width: `${b.s}px`, height: `${b.s}px` }], { duration: 620 }); run.onfinish = () => { if (at === next) { set(box(next)); stage(next, true); } };
  };
  go(); document.documentElement.classList.add('pixel-on');
  let wait = 0; const soon = () => { if (!wait) wait = requestAnimationFrame(() => { wait = 0; go(); }); };
  window.addEventListener('scroll', soon, { passive: true }); window.addEventListener('resize', soon); window.addEventListener('pixel', () => go(true)); new ResizeObserver(soon).observe(document.body); void document.fonts?.ready.then(() => go());
}
