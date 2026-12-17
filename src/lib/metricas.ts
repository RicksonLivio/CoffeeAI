/**
 * Anonymous usage metrics: the browser side. Events go in small batches, with navigator.sendBeacon,
 * to POST /m on the lesson relay (relay/rag-worker), which keeps only totals per day and hour.
 *
 * Privacy: no cookies, no IP or user agent stored, no question text. The only id is a random string
 * made again every day (localStorage), used only to count unique visitors per day. Nothing is sent
 * outside the published site, or when the browser asks not to be tracked (Do Not Track / GPC).
 * The list of allowed events and values is in relay/rag-worker/metricas.js.
 */

const ENDPOINT = `${import.meta.env.VITE_RAG_ENDPOINT || 'https://coffeeai-rag.ricksonlivio.workers.dev'}/m`;
const CHAVE = 'coffeeai-v';
const MAX_LOTE = 10;
const ESPERA_MS = 4000;

type Props = Record<string, string | number | boolean | null | undefined>;
interface Evento { n: string; p?: Record<string, string> }

let fila: Evento[] = [];
let timer: number | undefined;
let iniciado = false;

function ativo(): boolean {
  if (typeof window === 'undefined' || !import.meta.env.PROD) return false;
  if (window.location.hostname !== 'ricksonlivio.github.io') return false;
  const n = navigator as Navigator & { globalPrivacyControl?: boolean };
  if (n.doNotTrack === '1' || n.globalPrivacyControl === true) return false;
  return typeof navigator.sendBeacon === 'function';
}

function hoje(): string {
  const d = new Date();
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`;
}

/** A random id for today only; a new one tomorrow. */
function visitante(): string {
  try {
    const salvo = JSON.parse(localStorage.getItem(CHAVE) || 'null');
    if (salvo && salvo.dia === hoje() && /^[a-f0-9]{24}$/.test(salvo.id)) return salvo.id;
  } catch { /* new id below */ }
  const id = Array.from(crypto.getRandomValues(new Uint8Array(12)), (b) => b.toString(16).padStart(2, '0')).join('');
  try { localStorage.setItem(CHAVE, JSON.stringify({ dia: hoje(), id })); } catch { /* private mode: one id per page load */ }
  return id;
}

function enviar() {
  window.clearTimeout(timer);
  timer = undefined;
  if (!fila.length) return;
  const lote = fila.splice(0, 25);
  try {
    navigator.sendBeacon(ENDPOINT, new Blob([JSON.stringify({ v: visitante(), e: lote })], { type: 'text/plain' }));
  } catch { /* metrics never break the site */ }
  if (fila.length) enviar();
}

function iniciar() {
  if (iniciado) return;
  iniciado = true;
  const sair = () => { if (document.visibilityState === 'hidden') enviar(); };
  document.addEventListener('visibilitychange', sair);
  window.addEventListener('pagehide', enviar);
  // Downloads anywhere on the site, from one listener: only the kind of file is kept.
  document.addEventListener('click', (e) => {
    const a = (e.target as Element | null)?.closest?.('a[download]') as HTMLAnchorElement | null;
    if (!a) return;
    const h = a.getAttribute('href') || '';
    const arquivo = /Resume/i.test(h) ? 'curriculo' : /Diploma/i.test(h) ? 'diploma' : /\.pdf$/i.test(h) && /paper|ICEIS|artigo/i.test(h) ? 'artigo' : /\/code\//.test(h) ? 'python' : 'outro';
    registrar('download', { arquivo });
  }, true);
}

/** Record one event. Props are turned into strings; the relay drops anything not on its list. */
export function registrar(evento: string, props: Props = {}) {
  if (!ativo()) return;
  iniciar();
  const p: Record<string, string> = {};
  for (const [k, v] of Object.entries(props)) {
    if (v === undefined || v === null) continue;
    p[k] = typeof v === 'boolean' ? (v ? 'sim' : 'nao') : String(v);
  }
  fila.push({ n: evento, p });
  if (fila.length >= MAX_LOTE) enviar();
  else if (timer === undefined) timer = window.setTimeout(enviar, ESPERA_MS);
}

/** Where the visitor came from, only on the first page of the visit. */
export function origemDaVisita(): string {
  let r = '';
  try { r = new URL(document.referrer).hostname; } catch { return 'direto'; }
  if (r === window.location.hostname) return 'interno';
  if (/google\./.test(r)) return 'google';
  if (/linkedin\.|lnkd\.in/.test(r)) return 'linkedin';
  if (/github\./.test(r)) return 'github';
  if (/whatsapp|wa\.me/.test(r)) return 'whatsapp';
  return 'outro';
}

export function tipoDeTela(): string {
  const w = window.innerWidth;
  return w < 640 ? 'celular' : w < 1024 ? 'tablet' : 'computador';
}
