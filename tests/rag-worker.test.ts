// Tests for the RAG lesson relay (relay/rag-worker). The provider APIs are mocked through fetch.
import { test, beforeEach, afterEach } from 'node:test';
import assert from 'node:assert/strict';

// @ts-expect-error plain JS module
import worker, { _reset, PROVIDERS, Cota, DEEPSEEK_TOKENS_PER_DAY } from '../relay/rag-worker/worker.js';
// @ts-expect-error plain JS module
import { validateCompare, ragMessages, rawMessages, LIMITS } from '../relay/rag-worker/validate.js';

const env = { GROQ_API_KEY: 'gsk_test', DEEPSEEK_API_KEY: 'sk-test' };
const ORIGIN = 'https://ricksonlivio.github.io';

type Call = { url: string; body: any; auth: string | null };
let calls: Call[] = [];
let groqStatus = 200;
let deepseekStatus = 200;
// @ts-expect-error
let origFetch: typeof globalThis.fetch;

function answer(text: string) {
  return new Response(JSON.stringify({ choices: [{ message: { content: text } }], usage: { prompt_tokens: 50, completion_tokens: 20 } }), {
    status: 200,
    headers: { 'Content-Type': 'application/json' },
  });
}

beforeEach(() => {
  _reset();
  calls = [];
  groqStatus = 200;
  deepseekStatus = 200;
  origFetch = globalThis.fetch;
  // @ts-expect-error
  globalThis.fetch = async (url: string, init: RequestInit) => {
    const body = JSON.parse(String(init.body));
    calls.push({ url, body, auth: new Headers(init.headers).get('Authorization') });
    const isGroq = url.includes('groq.com');
    const status = isGroq ? groqStatus : deepseekStatus;
    if (status !== 200) return new Response('{}', { status, headers: { 'retry-after': '7' } });
    const rag = String(body.messages[1].content).startsWith('Trechos');
    return answer(`${isGroq ? 'groq' : 'deepseek'}-${rag ? 'rag' : 'cru'}`);
  };
});

afterEach(() => {
  globalThis.fetch = origFetch;
});

const good = {
  sessao: 'sessao_teste_123',
  pergunta: 'Quem é o Harvey?',
  trechos: [{ id: 3, texto: 'Harvey é um husky, o cachorro do professor Rickson Gaspar.' }],
};

function req(body: unknown, { origin = ORIGIN, method = 'POST', ip = '1.2.3.4' } = {}) {
  const headers = new Headers({ Origin: origin, 'Content-Type': 'application/json', 'CF-Connecting-IP': ip });
  const init: RequestInit = { method, headers };
  if (body !== undefined) init.body = typeof body === 'string' ? body : JSON.stringify(body);
  return new Request('https://coffeeai-rag.test.workers.dev/', init);
}

test('validateCompare accepts a good body and cleans it', () => {
  const r = validateCompare({ ...good, pergunta: '  Quem é o Harvey?\u0007 ' });
  assert.equal(r.ok, true);
  assert.equal(r.data.pergunta, 'Quem é o Harvey?');
  assert.equal(r.data.modo, 'ambos');
  assert.deepEqual(r.data.trechos, [{ id: 3, texto: good.trechos[0].texto }]);
});

test('validateCompare rejects bad sessions, empty or long questions and oversized context', () => {
  assert.equal(validateCompare({ ...good, sessao: 'abc' }).ok, false);
  assert.equal(validateCompare({ ...good, sessao: 'has space in it' }).ok, false);
  assert.equal(validateCompare({ ...good, pergunta: '   ' }).ok, false);
  assert.equal(validateCompare({ ...good, pergunta: 'x'.repeat(LIMITS.QUESTION_MAX + 1) }).ok, false);
  assert.equal(validateCompare({ ...good, trechos: [] }).ok, false);
  assert.equal(validateCompare({ ...good, trechos: [], modo: 'cru' }).ok, true);
  assert.equal(validateCompare({ ...good, modo: 'tudo' }).ok, false);
  const big = Array.from({ length: 6 }, (_, i) => ({ id: i, texto: 'y'.repeat(2400) }));
  assert.equal(validateCompare({ ...good, trechos: big }).ok, false);
  assert.equal(validateCompare({ ...good, trechos: Array.from({ length: 9 }, (_, i) => ({ id: i, texto: 'ok' })) }).ok, false);
  assert.equal(validateCompare([]).ok, false);
});

test('ragMessages numbers the excerpts; rawMessages has no document', () => {
  const m = ragMessages('P?', [{ id: 9, texto: 'A' }, { id: 2, texto: 'B' }]);
  assert.match(m[1].content, /\[1\] A\n\n\[2\] B\n\nPergunta: P\?$/);
  assert.match(m[0].content, /cite o número do trecho/);
  assert.doesNotMatch(JSON.stringify(rawMessages('P?')), /Trechos/);
});

test('OPTIONS from the site returns 204 with CORS; other methods 405', async () => {
  const pre = await worker.fetch(req(undefined, { method: 'OPTIONS' }), env);
  assert.equal(pre.status, 204);
  assert.equal(pre.headers.get('Access-Control-Allow-Origin'), ORIGIN);
  assert.equal((await worker.fetch(req(undefined, { method: 'GET' }), env)).status, 405);
});

test('other origins and missing origin are refused before any provider call', async () => {
  assert.equal((await worker.fetch(req(good, { origin: 'https://evil.example' }), env)).status, 403);
  assert.equal((await worker.fetch(req(good, { origin: '' }), env)).status, 403);
  assert.equal(calls.length, 0);
});

test('invalid JSON and invalid bodies return 400', async () => {
  assert.equal((await worker.fetch(req('{nope'), env)).status, 400);
  const r = await worker.fetch(req({ ...good, pergunta: '' }), env);
  assert.equal(r.status, 400);
  assert.equal(calls.length, 0);
});

test('happy path: raw and RAG both go to Groq, keys stay server-side', async () => {
  const r = await worker.fetch(req(good), env);
  assert.equal(r.status, 200);
  const d = await r.json();
  assert.equal(d.provedor, 'Groq');
  assert.equal(d.modelo, PROVIDERS.groq.modelo);
  assert.equal(d.cru.texto, 'groq-cru');
  assert.equal(d.rag.texto, 'groq-rag');
  assert.equal(calls.length, 2);
  assert.ok(calls.every((c) => c.url.includes('groq.com') && c.auth === 'Bearer gsk_test'));
  assert.ok(calls.every((c) => c.body.reasoning_effort === 'low' && c.body.max_completion_tokens === 700));
  assert.doesNotMatch(JSON.stringify(d), /gsk_test|sk-test/);
});

test('Groq 429: the same request is answered by DeepSeek (both calls), with thinking off and a session id', async () => {
  groqStatus = 429;
  const r = await worker.fetch(req(good), env);
  assert.equal(r.status, 200);
  const d = await r.json();
  assert.equal(d.provedor, 'DeepSeek');
  assert.equal(d.cru.texto, 'deepseek-cru');
  assert.equal(d.rag.texto, 'deepseek-rag');
  const ds = calls.filter((c) => c.url.includes('deepseek.com'));
  assert.equal(ds.length, 2);
  assert.ok(ds.every((c) => c.body.thinking.type === 'disabled' && c.body.user_id === 'aula5-sessao_teste_123'));
});

test('after a Groq 429, the next request goes straight to DeepSeek', async () => {
  groqStatus = 429;
  await worker.fetch(req(good), env);
  groqStatus = 200;
  calls = [];
  const r = await worker.fetch(req({ ...good, sessao: 'outra_sessao_456', pergunta: 'O que é PUPD?' }, { ip: '5.6.7.8' }), env);
  assert.equal((await r.json()).provedor, 'DeepSeek');
  assert.ok(calls.every((c) => c.url.includes('deepseek.com')));
});

test('modo rag only calls the model once', async () => {
  const r = await worker.fetch(req({ ...good, modo: 'rag' }), env);
  const d = await r.json();
  assert.equal(calls.length, 1);
  assert.equal(d.cru, undefined);
  assert.equal(d.rag.texto, 'groq-rag');
});

test('identical requests are served from the cache', async () => {
  await worker.fetch(req(good), env);
  const r = await worker.fetch(req({ ...good, sessao: 'outra_sessao_789' }, { ip: '9.9.9.9' }), env);
  assert.equal((await r.json()).cache, true);
  assert.equal(calls.length, 2);
});

test('both providers down: generic 502 without details', async () => {
  groqStatus = 500;
  deepseekStatus = 500;
  const r = await worker.fetch(req(good), env);
  assert.equal(r.status, 502);
  assert.doesNotMatch(await r.text(), /groq|deepseek|500/i);
});

test('per-session rate limit: the 9th call in a minute gets 429', async () => {
  for (let i = 0; i < 8; i++) {
    const r = await worker.fetch(req({ ...good, pergunta: `Pergunta ${i}?` }), env);
    assert.equal(r.status, 200);
  }
  const r = await worker.fetch(req({ ...good, pergunta: 'Mais uma?' }), env);
  assert.equal(r.status, 429);
  assert.equal(r.headers.get('Retry-After'), '15');
});

/** A fake Durable Object namespace that runs the real Cota class with an in-memory storage. */
function fakeCota() {
  const objs = new Map<string, any>();
  const store = new Map<string, unknown>();
  const storage = { get: async (k: string) => store.get(k), put: async (k: string, v: unknown) => { store.set(k, v); } };
  return {
    store,
    names: [] as string[],
    idFromName(n: string) { this.names.push(n); return n; },
    get(id: string) {
      if (!objs.has(id)) objs.set(id, new Cota({ storage }));
      const o = objs.get(id);
      return { fetch: (_u: string, init: RequestInit) => o.fetch(new Request('https://cota.internal/', init)) };
    },
  };
}

test('Durable Object: exact limits per IP across sessions, and per session', async () => {
  const COTA = fakeCota();
  const e = { ...env, COTA };
  for (let i = 0; i < 8; i++) assert.equal((await worker.fetch(req({ ...good, pergunta: `P${i}?` }), e)).status, 200);
  assert.equal((await worker.fetch(req({ ...good, pergunta: 'P9?' }), e)).status, 429, 'same session, 9th call');
  // other sessions from the same IP still pass until the IP limit (40)
  let ok = 8;
  for (let i = 0; i < 40; i++) {
    const r = await worker.fetch(req({ ...good, sessao: `sessao_ip_${i}_xx`, pergunta: `Q${i}?` }), e);
    if (r.status === 200) ok++;
  }
  assert.equal(ok, 40);
  assert.ok(COTA.names.every((n) => n === 'ip:1.2.3.4'));
  // another IP is independent
  assert.equal((await worker.fetch(req({ ...good, sessao: 'outra_pessoa_1' }, { ip: '8.8.8.8' }), e)).status, 200);
});

test('Durable Object: DeepSeek tokens are counted per day and the cap stops the fallback', async () => {
  const COTA = fakeCota();
  const e = { ...env, COTA };
  groqStatus = 429;
  const r = await worker.fetch(req(good), e);
  assert.equal((await r.json()).provedor, 'DeepSeek');
  const day = new Date().toISOString().slice(0, 10);
  assert.equal(COTA.store.get(`tokens:${day}`), 140); // 2 calls × (50 in + 20 out)
  COTA.store.set(`tokens:${day}`, DEEPSEEK_TOKENS_PER_DAY);
  _reset();
  calls = [];
  const r2 = await worker.fetch(req({ ...good, pergunta: 'Outra?' }, { ip: '7.7.7.7' }), e);
  assert.equal(r2.status, 503);
  assert.ok(calls.every((c) => c.url.includes('groq.com')), 'DeepSeek is not called over the cap');
});

test('missing keys: 502 and no call to a provider without key', async () => {
  const r = await worker.fetch(req(good), {});
  assert.equal(r.status, 502);
  assert.equal(calls.length, 0);
});
