// Tests for the Cloudflare Worker fetch handler (relay/feedback-worker/worker.js).
// Mocks the global fetch to intercept GitHub API calls.
import { test, beforeEach, afterEach } from 'node:test';
import assert from 'node:assert/strict';

// @ts-expect-error plain JS module
import worker from '../relay/feedback-worker/worker.js';

const env = { GITHUB_TOKEN: 'ghp_test123' };

let interceptedRequests: { url: string; init: RequestInit; body: string }[] = [];
let mockGhStatus = 204;
// @ts-expect-error
let origFetch: typeof globalThis.fetch;

beforeEach(() => {
  interceptedRequests = [];
  mockGhStatus = 204;
  origFetch = globalThis.fetch;
  // @ts-expect-error
  globalThis.fetch = async (url: string, init: RequestInit) => {
    const body = typeof init?.body === 'string' ? init.body : '';
    interceptedRequests.push({ url: url as string, init, body });
    return new Response(null, { status: mockGhStatus });
  };
});

afterEach(() => {
  globalThis.fetch = origFetch;
});

function makeRequest(method: string, body?: unknown, origin = 'https://ricksonlivio.github.io', contentLength?: number): Request {
  const headers: Record<string, string> = {
    Origin: origin,
    'Content-Type': 'application/json',
  };
  if (contentLength !== undefined) {
    headers['Content-Length'] = String(contentLength);
  }
  const init: RequestInit = { method, headers: new Headers(headers) };
  if (body !== undefined) {
    init.body = JSON.stringify(body);
    if (contentLength === undefined) {
      (init.headers as Headers).set('Content-Length', String((init.body as string).length));
    }
  }
  return new Request('https://coffeeai-feedback.test.workers.dev/', init);
}

test('worker: OPTIONS returns 204 with CORS headers', async () => {
  const req = makeRequest('OPTIONS');
  const res = await worker.fetch(req, env);
  assert.equal(res.status, 204);
  assert.equal(res.headers.get('Access-Control-Allow-Origin'), 'https://ricksonlivio.github.io');
});

test('worker: GET returns 405', async () => {
  const req = makeRequest('GET');
  const res = await worker.fetch(req, env);
  assert.equal(res.status, 405);
});

test('worker: POST with valid payload returns 202', async () => {
  const req = makeRequest('POST', { aula: 'Geral', texto: 'Nice', _hp: '' });
  const res = await worker.fetch(req, env);
  assert.equal(res.status, 202);
  assert.equal(interceptedRequests.length, 1);
  assert.ok(interceptedRequests[0].url.includes('dispatches'));
});

test('worker: dispatched body contains only aula, nota, texto (no IP or headers)', async () => {
  const req = makeRequest('POST', { aula: 'Geral', nota: 4, texto: 'Test' });
  await worker.fetch(req, env);
  const dispatched = JSON.parse(interceptedRequests[0].body);
  assert.equal(dispatched.event_type, 'feedback');
  assert.deepEqual(Object.keys(dispatched.client_payload).sort(), ['aula', 'nota', 'texto']);
  assert.equal(dispatched.client_payload.aula, 'Geral');
  assert.equal(dispatched.client_payload.nota, 4);
  assert.equal(dispatched.client_payload.texto, 'Test');
});

test('worker: POST with invalid JSON returns 400', async () => {
  const req = new Request('https://coffeeai-feedback.test.workers.dev/', {
    method: 'POST',
    headers: { Origin: 'https://ricksonlivio.github.io', 'Content-Type': 'application/json', 'Content-Length': '5' },
    body: '{bad}',
  });
  const res = await worker.fetch(req, env);
  assert.equal(res.status, 400);
});

test('worker: POST with invalid payload returns 400', async () => {
  const req = makeRequest('POST', { aula: 'bad', texto: '' });
  const res = await worker.fetch(req, env);
  assert.equal(res.status, 400);
  assert.equal(interceptedRequests.length, 0);
});

test('worker: POST over body size limit returns 413', async () => {
  const req = makeRequest('POST', { aula: 'Geral', texto: 'x' }, 'https://ricksonlivio.github.io', 10000);
  const res = await worker.fetch(req, env);
  assert.equal(res.status, 413);
});

test('worker: honeypot filled returns 200 but does not dispatch', async () => {
  const req = makeRequest('POST', { aula: 'Geral', texto: 'spam', _hp: 'gotcha' });
  const res = await worker.fetch(req, env);
  assert.equal(res.status, 200);
  assert.equal(interceptedRequests.length, 0);
});

test('worker: CORS rejects unknown origin', async () => {
  const req = makeRequest('POST', { aula: 'Geral', texto: 'test' }, 'https://evil.com');
  const res = await worker.fetch(req, env);
  assert.equal(res.headers.get('Access-Control-Allow-Origin'), null);
});

test('worker: POST from an unknown origin or without Origin returns 403 and dispatches nothing', async () => {
  for (const origin of ['https://evil.com', '']) {
    const req = makeRequest('POST', { aula: 'Geral', texto: 'test' }, origin);
    const res = await worker.fetch(req, env);
    assert.equal(res.status, 403, `origin "${origin}" must be refused`);
  }
  assert.equal(interceptedRequests.length, 0);
});

test('worker: localhost origins are allowed', async () => {
  for (const origin of ['http://localhost:5173', 'http://localhost:5174', 'http://localhost:4173', 'http://localhost:4174']) {
    const req = makeRequest('POST', { aula: 'Geral', texto: 'test' }, origin);
    const res = await worker.fetch(req, env);
    assert.equal(res.headers.get('Access-Control-Allow-Origin'), origin, `CORS should allow ${origin}`);
  }
});

test('worker: GitHub error returns 502 (no leak)', async () => {
  mockGhStatus = 500;
  const req = makeRequest('POST', { aula: 'Geral', texto: 'test' });
  const res = await worker.fetch(req, env);
  assert.equal(res.status, 502);
  const body = await res.json();
  assert.equal(body.error, 'Service error');
});

test('worker: missing GITHUB_TOKEN returns 503', async () => {
  const req = makeRequest('POST', { aula: 'Geral', texto: 'test' });
  const res = await worker.fetch(req, {});
  assert.equal(res.status, 503);
});
