export function asset(path: string): string {
  if (/^(https?:|data:)/.test(path)) return path;
  return `${import.meta.env.BASE_URL.replace(/\/$/, '')}/${path.replace(/^\//, '')}`;
}
// PUBLIC_MEDIA_VERSION: added to every media address, so that a browser never shows an older file of the same name
export function media(path: string): string { const v = import.meta.env.PUBLIC_MEDIA_VERSION; return place(path) + (v ? `?v=${v}` : ''); }
function place(path: string): string {
  const origin = import.meta.env.PUBLIC_MEDIA_BASE;
  // PUBLIC_MEDIA_FLAT: every media file under one directory, its path folded into its name (preview hosting)
  if (import.meta.env.PUBLIC_MEDIA_FLAT && path.startsWith('media/')) return asset('srp-' + path.slice(6).replace(/\//g, '--'));
  if (origin && path.startsWith('media/')) return `${origin.replace(/\/$/, '')}/${path.slice(6)}`;
  return asset(path);
}
