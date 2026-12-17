// Cloudflare Worker: LLM relay for the CoffeeAI RAG lesson (Aula 5).
//
// The browser does the extraction, chunking, embeddings, search and reranking. Only the final
// call to the LLM comes here, because the API keys must never reach the browser.
//
// POST / { sessao, pergunta, trechos, modo } -> { provedor, modelo, cru?, rag? }
//   cru = the question alone; rag = the question plus the retrieved excerpts. Both calls of one
//   request always go to the same provider, so the comparison is fair.
//
// Providers: Groq (primary) and DeepSeek (fallback). Groq's free plan allows ~8,000 tokens per
// minute for the whole account, so when Groq answers 429 (or fails), this isolate skips Groq for
// the time it asks (Retry-After) and uses DeepSeek, which has no per-minute limit.
//
// Abuse limits: only the site's origin; exact limits per IP and per session, kept in a Durable
// Object per IP (Cloudflare's Rate Limiting binding is approximate and let bursts through); a daily
// token cap on the paid fallback (DeepSeek), kept in one Durable Object; body, question and context
// size caps; short answers (max_tokens). Identical requests are answered from a small cache.
// Nothing identifying is logged or forwarded; DeepSeek only receives an opaque session id.
//
// Anonymous usage metrics (metricas.js): POST /m takes small batches of allowed events from the
// site (sendBeacon) and adds them to totals per day and hour in the Metricas Durable Object; the
// relay adds one "llm" event per comparison. GET /metricas?dia=YYYY-MM-DD returns one day's
// totals, which a daily GitHub Action copies to the `metricas` branch. No IP, user agent or
// question text is stored. Everything runs on the Workers Free plan.
import { validateCompare, rawMessages, ragMessages, LIMITS } from './validate.js';
import { Placar, validarLote, canonico, diaHora, resumir, LIMITES_M } from './metricas.js';

export const ALLOWED_ORIGINS = [
  'https://ricksonlivio.github.io',
  'http://localhost:5173',
  'http://localhost:5174',
  'http://localhost:4173',
  'http://localhost:4174',
];

export const PROVIDERS = {
  groq: {
    nome: 'Groq',
    url: 'https://api.groq.com/openai/v1/chat/completions',
    modelo: 'openai/gpt-oss-20b',
    secret: 'GROQ_API_KEY',
    extra: () => ({ reasoning_effort: 'low', reasoning_format: 'hidden', max_completion_tokens: 700 }),
  },
  deepseek: {
    nome: 'DeepSeek',
    url: 'https://api.deepseek.com/chat/completions',
    modelo: 'deepseek-flash',
    secret: 'DEEPSEEK_API_KEY',
    // Thinking mode is on by default; it would add hidden output tokens and latency.
    extra: (sessao) => ({ thinking: { type: 'disabled' }, max_tokens: 700, user_id: `aula5-${sessao}` }),
  },
};

const TIMEOUT_MS = 25000;
export const PER_SESSION = { limit: 8, windowMs: 60000 };
export const PER_IP = { limit: 40, windowMs: 60000 };
/** DeepSeek tokens per UTC day (input + output). About US$ 2 at peak prices. */
export const DEEPSEEK_TOKENS_PER_DAY = 6000000;
const CACHE_MAX = 300;

// Per-isolate state (each Cloudflare isolate has its own copy; that is fine for these purposes).
const state = { groqBlockedUntil: 0, windows: new Map(), cache: new Map() };

/** Test helper: reset the per-isolate state. */
export function _reset() {
  state.groqBlockedUntil = 0;
  state.windows.clear();
  state.cache.clear();
}

function cors(origin) {
  if (!ALLOWED_ORIGINS.includes(origin)) return {};
  return {
    'Access-Control-Allow-Origin': origin,
    'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
    'Access-Control-Allow-Headers': 'Content-Type',
    'Access-Control-Max-Age': '86400',
    Vary: 'Origin',
  };
}

function json(status, body, headers = {}) {
  return new Response(JSON.stringify(body), { status, headers: { ...headers, 'Content-Type': 'application/json; charset=utf-8' } });
}

/** Sliding windows: all keys must have room; only then each one counts the call. */
function checkWindows(windows, checks, now) {
  const arrs = checks.map(({ key, limit, windowMs }) => {
    const arr = (windows.get(key) || []).filter((t) => now - t < windowMs);
    windows.set(key, arr);
    return arr.length < limit ? arr : null;
  });
  if (arrs.some((a) => a === null)) return false;
  arrs.forEach((a) => a.push(now));
  if (windows.size > 5000) windows.delete(windows.keys().next().value);
  return true;
}

/**
 * Durable Object: one instance per IP keeps the exact windows of that IP and of its sessions;
 * the instance named "orcamento" keeps the DeepSeek tokens spent per UTC day (in storage).
 * Durable Objects run one request at a time per instance, so the counts are exact.
 */
export class Cota {
  constructor(ctx) {
    this.ctx = ctx;
    this.windows = new Map();
  }

  async fetch(request) {
    const m = await request.json();
    if (m.acao === 'janela') return Response.json({ ok: checkWindows(this.windows, m.checks, Date.now()) });
    const key = `tokens:${m.dia}`;
    const usado = (await this.ctx.storage.get(key)) || 0;
    if (m.acao === 'orcamento') return Response.json({ ok: usado < m.teto, usado });
    if (m.acao === 'gastar') {
      await this.ctx.storage.put(key, usado + (m.tokens || 0));
      return Response.json({ ok: true, usado: usado + (m.tokens || 0) });
    }
    return Response.json({ ok: false }, { status: 400 });
  }
}

/**
 * Durable Object with the usage totals (one instance, "placar"). The per-IP window for beacons
 * lives only in memory, keyed by a hash of the IP; nothing about the IP is written to storage.
 */
export class Metricas {
  constructor(ctx) {
    this.ctx = ctx;
    this.placar = new Placar(ctx.storage.sql);
    this.windows = new Map();
  }

  async fetch(request) {
    const m = await request.json();
    if (m.acao === 'lote') {
      if (!checkWindows(this.windows, [{ key: m.ip, limit: LIMITES_M.POR_IP_MIN, windowMs: 60000 }], Date.now())) return Response.json({ ok: false });
      this.placar.registrarLote(m.lote);
      return Response.json({ ok: true });
    }
    if (m.acao === 'servidor') {
      const { dia, hora } = diaHora();
      this.placar.contar(dia, hora, m.evento, m.chave);
      for (const [campo, valor] of Object.entries(m.somas || {})) this.placar.somar(dia, campo, valor);
      return Response.json({ ok: true });
    }
    if (m.acao === 'dia') return Response.json(this.placar.dia(m.dia));
    return Response.json({ ok: false }, { status: 400 });
  }
}

function placar(env) {
  return env.METRICAS.get(env.METRICAS.idFromName('placar'));
}

async function metrica(env, body) {
  if (!env.METRICAS) return null;
  const res = await placar(env).fetch('https://metricas.internal/', { method: 'POST', body: JSON.stringify(body) });
  return res.json();
}

/** One "llm" event per comparison, recorded after the answer is sent. Best effort. */
function registrarLlm(env, ctx, d, provedor, status, out) {
  if (!env.METRICAS) return;
  const chave = canonico('llm', { modo: d.modo, provedor, status }, ['llm']);
  const somas = {};
  if (out) {
    const rs = ['cru', 'rag'].map((k) => out[k]).filter(Boolean);
    somas.ms = Math.max(...rs.map((r) => r.ms || 0));
    somas.tokens_entrada = rs.reduce((s, r) => s + (r.tokens_entrada || 0), 0);
    somas.tokens_saida = rs.reduce((s, r) => s + (r.tokens_saida || 0), 0);
  }
  const p = metrica(env, { acao: 'servidor', evento: 'llm', chave, somas }).catch(() => {});
  if (ctx && typeof ctx.waitUntil === 'function') ctx.waitUntil(p);
}

/** POST /m: a batch of events from the site. Always answers 204 (beacons ignore the answer). */
async function beacon(request, env, h) {
  try {
    const text = await request.text();
    if (text.length > LIMITES_M.BODY_MAX) return new Response(null, { status: 204, headers: h });
    const lote = validarLote(JSON.parse(text));
    if (lote.ok && env.METRICAS) {
      const ip = await sha256(`m:${request.headers.get('CF-Connecting-IP') || 'sem-ip'}`);
      await metrica(env, { acao: 'lote', ip: ip.slice(0, 16), lote });
    }
  } catch {
    /* metrics never break the site */
  }
  return new Response(null, { status: 204, headers: h });
}

/** GET /metricas?dia=YYYY-MM-DD: one day's anonymous totals (raw rows and a summary). */
async function lerDia(url, env) {
  const dia = url.searchParams.get('dia') || diaHora().dia;
  if (!/^\d{4}-\d{2}-\d{2}$/.test(dia)) return json(400, { error: 'dia must be YYYY-MM-DD' });
  if (!env.METRICAS) return json(503, { error: 'metrics not configured' });
  const bruto = await metrica(env, { acao: 'dia', dia });
  return json(200, { resumo: resumir(bruto), bruto }, { 'Cache-Control': 'no-store' });
}

async function cota(env, name, body) {
  const stub = env.COTA.get(env.COTA.idFromName(name));
  const res = await stub.fetch('https://cota.internal/', { method: 'POST', body: JSON.stringify(body) });
  return res.json();
}

/** Per-IP and per-session limit. Without the Durable Object binding (tests), an in-memory window. */
async function allowed(env, ip, sessao, now) {
  const checks = [
    { key: `ip:${ip}`, ...PER_IP },
    { key: `s:${sessao}`, ...PER_SESSION },
  ];
  if (env.COTA) {
    try {
      return (await cota(env, `ip:${ip}`, { acao: 'janela', checks })).ok;
    } catch {
      /* fall back to the in-memory window */
    }
  }
  return checkWindows(state.windows, checks, now);
}

const today = () => new Date().toISOString().slice(0, 10);

async function deepseekBudgetOk(env) {
  if (!env.COTA) return true;
  try {
    return (await cota(env, 'orcamento', { acao: 'orcamento', dia: today(), teto: DEEPSEEK_TOKENS_PER_DAY })).ok;
  } catch {
    return true;
  }
}

async function spendDeepseek(env, out) {
  if (!env.COTA) return;
  const tokens = ['cru', 'rag'].reduce((s, k) => s + (out[k]?.tokens_entrada || 0) + (out[k]?.tokens_saida || 0), 0);
  try {
    await cota(env, 'orcamento', { acao: 'gastar', dia: today(), tokens });
  } catch {
    /* counting is best effort */
  }
}

async function sha256(text) {
  const buf = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(text));
  return [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, '0')).join('');
}

class ProviderError extends Error {
  constructor(status, retryAfter) {
    super(`provider ${status}`);
    this.status = status;
    this.retryAfter = retryAfter;
  }
}

async function callProvider(p, env, messages, sessao) {
  const key = env[p.secret];
  if (!key) throw new ProviderError(503, 0);
  const t0 = Date.now();
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), TIMEOUT_MS);
  let res;
  try {
    res = await fetch(p.url, {
      method: 'POST',
      headers: { Authorization: `Bearer ${key}`, 'Content-Type': 'application/json' },
      body: JSON.stringify({ model: p.modelo, messages, temperature: 0.2, ...p.extra(sessao) }),
      signal: ctrl.signal,
    });
  } catch {
    throw new ProviderError(504, 0);
  } finally {
    clearTimeout(timer);
  }
  if (!res.ok) {
    const ra = parseFloat(res.headers.get('retry-after') || '');
    throw new ProviderError(res.status, Number.isFinite(ra) ? ra : 0);
  }
  const data = await res.json();
  const texto = (data?.choices?.[0]?.message?.content || '').trim();
  if (!texto) throw new ProviderError(502, 0);
  const u = data.usage || {};
  return { texto, tokens_entrada: u.prompt_tokens ?? null, tokens_saida: u.completion_tokens ?? null, ms: Date.now() - t0 };
}

/** Run the requested calls (raw and/or RAG) on one provider, in parallel. */
async function runOn(name, env, d) {
  const p = PROVIDERS[name];
  const jobs = {};
  if (d.modo !== 'rag') jobs.cru = callProvider(p, env, rawMessages(d.pergunta), d.sessao);
  if (d.modo !== 'cru') jobs.rag = callProvider(p, env, ragMessages(d.pergunta, d.trechos), d.sessao);
  const keys = Object.keys(jobs);
  const vals = await Promise.all(keys.map((k) => jobs[k]));
  const out = { provedor: p.nome, modelo: p.modelo };
  keys.forEach((k, i) => { out[k] = vals[i]; });
  return out;
}

export default {
  async fetch(request, env = {}, ctx) {
    const origin = request.headers.get('Origin') || '';
    const h = cors(origin);

    if (request.method === 'OPTIONS') return new Response(null, { status: 204, headers: h });
    const url = new URL(request.url);
    if (request.method === 'GET' && url.pathname === '/metricas') return lerDia(url, env);
    if (request.method !== 'POST') return json(405, { error: 'Method not allowed' }, h);
    // Only the site may call this relay. CORS alone would only hide the answer, not stop the spend.
    if (!ALLOWED_ORIGINS.includes(origin)) return json(403, { error: 'Forbidden' });
    if (url.pathname === '/m') return beacon(request, env, h);

    const len = parseInt(request.headers.get('Content-Length') || '0', 10);
    if (len > LIMITS.BODY_MAX) return json(413, { error: 'Payload too large' }, h);
    let body;
    try {
      const text = await request.text();
      if (text.length > LIMITS.BODY_MAX) return json(413, { error: 'Payload too large' }, h);
      body = JSON.parse(text);
    } catch {
      return json(400, { error: 'Invalid JSON' }, h);
    }

    const v = validateCompare(body);
    if (!v.ok) return json(400, { error: v.error }, h);
    const d = v.data;

    const now = Date.now();
    const ip = request.headers.get('CF-Connecting-IP') || 'sem-ip';
    if (!(await allowed(env, ip, d.sessao, now))) {
      registrarLlm(env, ctx, d, 'nenhum', 'limite', null);
      return json(429, { error: 'Muitas perguntas seguidas. Espere alguns segundos e tente de novo.' }, { ...h, 'Retry-After': '15' });
    }

    const cacheKey = await sha256(JSON.stringify([d.modo, d.pergunta, d.trechos.map((t) => t.texto)]));
    const hit = state.cache.get(cacheKey);
    if (hit) {
      registrarLlm(env, ctx, d, hit.provedor, 'cache', null);
      return json(200, { ...hit, cache: true }, h);
    }

    const order = now < state.groqBlockedUntil ? ['deepseek'] : ['groq', 'deepseek'];
    let lastStatus = 502;
    for (const name of order) {
      if (name === 'deepseek' && !(await deepseekBudgetOk(env))) {
        lastStatus = 429;
        continue;
      }
      try {
        const out = await runOn(name, env, d);
        if (name === 'deepseek') {
          const p = spendDeepseek(env, out);
          if (ctx && typeof ctx.waitUntil === 'function') ctx.waitUntil(p);
          else await p;
        }
        state.cache.set(cacheKey, out);
        if (state.cache.size > CACHE_MAX) state.cache.delete(state.cache.keys().next().value);
        registrarLlm(env, ctx, d, out.provedor, 'ok', out);
        return json(200, { ...out, cache: false }, h);
      } catch (e) {
        lastStatus = e instanceof ProviderError ? e.status : 502;
        if (name === 'groq') {
          const wait = e instanceof ProviderError && e.status === 429 ? Math.max(e.retryAfter || 20, 5) : 10;
          state.groqBlockedUntil = Date.now() + wait * 1000;
        }
      }
    }
    registrarLlm(env, ctx, d, 'nenhum', lastStatus === 429 ? 'limite' : 'erro', null);
    // Generic error; provider details are not leaked.
    return json(lastStatus === 429 ? 503 : 502, { error: 'O modelo não respondeu agora. Tente de novo em alguns segundos.' }, h);
  },
};
