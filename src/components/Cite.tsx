import { useState } from 'react';
export default function Cite({ bibtex }: { bibtex: string }) {
  const [s, set] = useState('Copy');
  const copy = async () => { try { await navigator.clipboard.writeText(bibtex); set('Copied'); } catch { set('Select the text to copy'); } window.setTimeout(() => set('Copy'), 2400); };
  return <div className="bib"><button onClick={() => void copy()} aria-live="polite">{s}</button><pre tabIndex={0}>{bibtex}</pre></div>;
}
