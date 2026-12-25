import { useEffect, useRef, useState } from 'react';
import { media } from '../lib/assets';
import { reduced } from '../lib/tiles';

type Case = { src: string; name: string; ask?: string[] };
type Group = { key: string; name: string; line: string; columns: string[]; cases?: Case[]; walls?: string; note?: string; seek?: boolean };
type ClipProps = { src: string; label: string; video?: React.RefObject<HTMLVideoElement | null>; onTime?: (v: HTMLVideoElement) => void };

/** Loads when it comes near and plays only while it is on screen. All columns are one file, so they cannot drift. */
function Clip({ src, label, video, onTime }: ClipProps) {
  const own = useRef<HTMLVideoElement>(null), ref = video ?? own, [tall, setTall] = useState(false), [near, setNear] = useState(false);
  useEffect(() => { const v = ref.current!; const io = new IntersectionObserver(([e]) => { if (e.isIntersecting) { setNear(true); if (!reduced()) void v.play().catch(() => {}); } else v.pause(); }, { rootMargin: '120px' }); io.observe(v); return () => io.disconnect(); }, []);
  useEffect(() => { const m = window.matchMedia('(max-width: 760px)'), f = () => setTall(m.matches); f(); m.addEventListener('change', f); return () => m.removeEventListener('change', f); }, []);
  useEffect(() => { if (near && !reduced()) void ref.current?.play().catch(() => {}); }, [near, tall]);
  const file = src + (tall ? '-tall' : '');
  return <video ref={ref} src={near ? media(`${file}.mp4`) : undefined} poster={near ? media(`${file}.jpg`) : undefined} muted loop playsInline controls={near && reduced()} preload="none" aria-label={label} onTimeUpdate={e => onTime?.(e.currentTarget)} />;
}

function Row({ c, columns, seek }: { c: Case; columns: string[]; seek?: boolean }) {
  const video = useRef<HTMLVideoElement>(null), bar = useRef<HTMLInputElement>(null);
  return <figure className="row">
    <figcaption>{c.name}{c.ask && <span className="ask">{c.ask.map(k => <i key={k} style={{ background: k }} />)}</span>}</figcaption>
    <Clip src={c.src} label={`${c.name}: ${columns.join(', ')}`} video={video} onTime={v => { if (bar.current && v.duration) bar.current.value = String(v.currentTime / v.duration * 60); }} />
    {seek && <input ref={bar} type="range" min="0" max="60" step="0.1" defaultValue="0" aria-label={`${c.name}, second`} onChange={e => { const v = video.current!; if (v.duration) v.currentTime = Number(e.target.value) / 60 * v.duration; }} />}
  </figure>;
}

export default function Compare({ groups }: { groups: Group[] }) {
  const [at, set] = useState(0), g = groups[at];
  return <section className="band" id="compare">
    <h2>Takes the motion, leaves the rest<i className="slot" data-slot /></h2>
    <div className="tabs" role="tablist" aria-label="Comparison">{groups.map((x, i) => <button key={x.key} role="tab" aria-selected={at === i} onClick={() => set(i)}>{x.name}</button>)}</div>
    <p className="lead">{g.line}</p>
    <div className="card">{g.walls && <div className="walls">{g.columns.map(c => <span key={c}>{c} <small>{g.note}</small></span>)}<Clip src={g.walls} label={`Eight characters around one block figure: ${g.columns.join(', ')}`} /></div>}
    {g.cases && <div className="heads" aria-hidden="true">{g.columns.map(c => <span key={c}>{c}</span>)}</div>}
    {g.cases?.map(c => <Row key={c.src} c={c} columns={g.columns} seek={g.seek} />)}</div>
  </section>;
}
