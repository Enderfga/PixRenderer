import { useEffect, useRef, useState } from 'react';
import { media } from '../lib/assets';

/** The film. The golden pixel is the play button. */
export default function Film({ src, poster, seconds }: { src: string; poster: string; seconds: number }) {
  const ref = useRef<HTMLVideoElement>(null), [on, set] = useState(false);
  const play = () => { set(true); void ref.current?.play(); };
  useEffect(() => { document.documentElement.classList.toggle('film-on', on); if (on) ref.current?.focus(); window.dispatchEvent(new Event('pixel')); }, [on]);
  return <section className="band film night" id="film" aria-label="The film"><div className={`screen ${on ? 'on' : ''}`}>
    <video ref={ref} src={media(src)} poster={media(poster)} preload="none" playsInline controls={on} onEnded={() => { set(false); ref.current?.load(); }} />
    {!on && <button className="play" onClick={play} aria-label={`Play the film, ${seconds} seconds, with sound`}><i className="slot play-dot" data-slot data-tone="gold" /><svg viewBox="0 0 64 64" aria-hidden="true"><path d="M25 19v26l21-13z" /></svg></button>}
  </div><p className="under">The film, {seconds} seconds, with sound</p></section>;
}
