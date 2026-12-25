import { useEffect, useRef, useState } from 'react';
import { media } from '../lib/assets';
import { reduced } from '../lib/tiles';

const STEPS: { name: string; text: string; view: string; dot: [number, number] }[] = [
  { name: 'Encode', text: 'A 5.47M causal encoder turns 12 structure frames into latents. It is trained with random hue rotation, so it relies on shapes more than on colours.', view: '0 62 470 190', dot: [270, 66] },
  { name: 'Share positions', text: 'Structure and video tokens of the same frame share one time position. The structure is read once, before the first step.', view: '536 0 304 112', dot: [519, 60] },
  { name: 'Denoise', text: 'A 5B causal transformer takes four steps and looks back at earlier blocks in its cache.', view: '524 154 430 194', dot: [738, 143] },
  { name: 'Read out', text: 'A 26.7M head turns the hidden states into pixels. It reuses the frame before, moved into place.', view: '980 78 204 220', dot: [991, 66] },
  { name: 'Training only', text: 'A 3D VAE gives the encoder its start and the readout its targets. Inference never runs it.', view: '724 316 460 88', dot: [1040, 350] },
];
const img = (k: string) => media(`media/method/${k}.webp`), INK = '#3570bc', MUTE = '#566d88', GREY = '#8da5c2';

function P({ k, x, y, w }: { k: string; x: number; y: number; w: number }) { return <image href={img(k)} x={x} y={y} width={w} height={w * 0.55} preserveAspectRatio="none" />; }
function T({ x, y, s, a = 'middle', c = MUTE, w = 560, z = 15 }: { x: number; y: number; s: string; a?: 'middle' | 'start' | 'end'; c?: string; w?: number; z?: number }) { return <text x={x} y={y} textAnchor={a} fill={c} fontWeight={w} fontSize={z}>{s}</text>; }

/** One block of 12 frames on its way through the model. Every picture is a real tensor of the same block. */
function Drawing({ at, view, label, only }: { at: number; view: string; label?: string; only?: number }) {
  const id = view.replace(/\D/g, ''), tip = `url(#tip${id})`, tipg = `url(#tipg${id})`, on = (k: number) => at < 0 || at === k, now = (k: number) => at === k;
  const line = (d: string, dash = false) => <path d={d} fill="none" stroke={dash ? GREY : INK} strokeWidth={dash ? 1.5 : 2} strokeDasharray={dash ? '6 6' : undefined} markerEnd={dash ? tipg : tip} />;
  const step = (k: number, children: React.ReactNode) => only !== undefined && only !== k ? null : <g className={`part ${on(k) ? '' : 'rest'}`}>{children}</g>;
  return <svg viewBox={view} role={label ? 'img' : undefined} aria-label={label} aria-hidden={label ? undefined : true}>
    <defs>{[['tip', INK], ['tipg', GREY]].map(([n, c]) => <marker key={n} id={n + id} viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 .8 7 4 0 7.2z" fill={c} /></marker>)}</defs>
    {step(0, <>{[0, 1, 2].map(i => <P key={i} k={`structure-${i + 1}`} x={i * 12} y={92 + i * 12} w={196} />)}<T x={110} y={246} s="12 structure frames" />{line('M224 159H258')}<rect x={264} y={104} width={12} height={110} fill={INK} /><T x={270} y={92} s="5.47M encoder" c={INK} w={650} />{line('M278 159H306')}<P k="latent" x={312} y={118} w={150} /><T x={387} y={222} s="latents" /></>)}
    {step(1, <>{only === undefined && line('M462 159H494V60H532')}{[4, 5, 6].map((n, i) => <g key={n}><rect x={540 + i * 42} y={42} width={36} height={36} fill={INK} /><T x={558 + i * 42} y={66} s={String(n)} c="#fff" w={650} /><rect x={712 + i * 42} y={42} width={36} height={36} fill="none" stroke={INK} strokeWidth={2} /><T x={730 + i * 42} y={66} s={String(n)} c={INK} w={650} /><path d={`M${558 + i * 42} 40C${558 + i * 42} 8 ${730 + i * 42} 8 ${730 + i * 42} 40`} fill="none" stroke={INK} strokeWidth={1.4} pathLength={1} strokeDasharray="1" style={{ animation: now(1) ? `draw .7s ${i * 0.22}s both` : 'none' }} /></g>)}<T x={600} y={102} s="structure" /><T x={772} y={102} s="video" /></>)}
    {step(2, <>{only === undefined && line('M772 112V150')}<rect x={528} y={158} width={420} height={78} fill="none" stroke={INK} strokeWidth={2} />{[0, 1, 2, 3].map(i => <g key={i} style={{ animation: now(2) ? `appear .4s ${0.3 + i * 0.5}s both` : 'none' }}><P k={`step-${i + 1}`} x={536 + i * 102} y={168.5} w={98} /></g>)}<T x={738} y={261} s="5B causal transformer, four steps" c={INK} w={650} />{line('M738 288V272')}{Array.from({ length: 12 }, (_, i) => <rect key={i} x={560 + i * 29 + (i > 2 ? 14 : 0)} y={294} width={22} height={22} fill={i < 3 ? INK : '#b3c9e3'} />)}<T x={738} y={340} s="first block and the last three" /></>)}
    {step(3, <>{only === undefined && line('M948 197H966V159H978')}<rect x={984} y={104} width={14} height={110} fill={INK} /><T x={982} y={92} a="start" s="26.7M readout" c={INK} w={650} />{[0, 1, 2].map(i => <P key={i} k={`out-${i + 1}`} x={1010 + i * 10} y={104 + i * 10} w={148} />)}<T x={1094} y={226} s="pixels" /><P k="aligned" x={1010} y={242} w={84} /><T x={1102} y={262} s="frame" a="start" /><T x={1102} y={280} s="before" a="start" />{line('M1008 266H991V222')}</>)}
    {step(4, <>{line(only === 4 ? 'M1040 374H736' : 'M1040 374H270V222', true)}{line(only === 4 ? 'M1176 350V322' : 'M1176 350V216', true)}<rect x={1040} y={350} width={144} height={48} fill="#e9f1fa" stroke={GREY} strokeDasharray="6 6" /><T x={1112} y={380} s="3D VAE" c={INK} w={650} /><T x={only === 4 ? 880 : 655} y={396} s="start of the encoder" /><T x={1168} y={334} s="targets" a="end" /></>)}
  </svg>;
}

export default function Method() {
  const [at, set] = useState(-1), held = useRef(false), box = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (reduced()) return; let seen = false, t = 0; const io = new IntersectionObserver(([e]) => { if (e.isIntersecting && !seen) { seen = true; set(0); t = window.setInterval(() => { if (!held.current) set(v => (v + 1) % STEPS.length); }, 3400); } }, { threshold: 0.35 });
    io.observe(box.current!); return () => { io.disconnect(); window.clearInterval(t); };
  }, []);
  const dot = STEPS[Math.max(0, at)].dot; useEffect(() => { window.dispatchEvent(new Event('pixel')); }, [at]);
  return <section className="band" id="method">
    <h2>How it works.</h2>
    <div className="method card" ref={box} onPointerEnter={() => { held.current = true; }} onPointerLeave={() => { held.current = false; }}>
      <div className="figure"><Drawing at={at} view="0 0 1184 404" label="One block through the model: structure encoder, shared positions, four causal steps, readout to pixels. The 3D VAE is used in training only." /><i className="slot method-dot" data-slot style={{ left: `${(dot[0] - 8) / 11.84}%`, top: `${(dot[1] - 8) / 4.04}%` }} /></div>
      <ol>{STEPS.map((s, i) => <li key={s.name} className={at === i ? 'now' : ''}><div className="small" style={{ width: `${Math.min(100, Number(s.view.split(' ')[2]) / (i === 1 || i === 3 ? 3.5 : 4.7))}%` }}><Drawing at={-1} only={i} view={s.view} /></div><button onClick={() => { held.current = true; set(i); }} aria-pressed={at === i}><b>{s.name}</b><span>{s.text}</span></button></li>)}</ol>
    </div>
  </section>;
}
