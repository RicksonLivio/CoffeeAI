// Tests for the anonymous usage metrics (relay/rag-worker/metricas.js and the /m, /metricas routes).
// The Durable Object's SQL API is emulated with node:sqlite, so the real SQL runs here.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { DatabaseSync } from 'node:sqlite';
// @ts-expect-error plain JS module
import { Placar, validarLote, canonico, diaHora, resumir } from '../relay/rag-worker/metricas.js';
// @ts-expect-error plain JS module
import worker, { Metricas, _reset } from '../relay/rag-worker/worker.js';

/** Cloudflare's ctx.storage.sql.exec(sql, ...params) on top of node:sqlite. */
function sqlFalso() {
  const db = new DatabaseSync(':memory:');
  return {
    exec(sql: string, ...params: unknown[]) {
      const st = db.prepare(sql);
      const rows = /^\s*(SELECT|INSERT[\s\S]*RETURNING)/i.test(sql) ? st.all(...(params as never[])) : (st.run(...(params as never[])), []);
      return { toArray: () => rows };
    },
  };
}

/** A fake Durable Object namespace that runs the real Metricas class. */
function namespaceFalso() {
  const obj = new Metricas({ storage: { sql: sqlFalso() } });
  return { idFromName: (n: string) => n, get: () => ({ fetch: (_u: string, init: RequestInit) => obj.fetch(new Request('https://x/', init)) }) };
}

const VID = 'a1b2c3d4e5f60718293a4b5c';

test('only allowed events, props and values are kept', () => {
  assert.equal(canonico('visita', { rota: 'learn/5', lang: 'pt', tela: 'computador', ip: '1.2.3.4' }), 'lang=pt;rota=learn/5;tela=computador');
  assert.equal(canonico('visita', { rota: '<script>' }), 'rota=outro');
  assert.equal(canonico('pergunta', { modo: 'rag', texto: 'O que é PUPD?' }), 'modo=rag', 'free text is dropped');
  assert.equal(canonico('evento_inventado', {}), null);
  assert.equal(canonico('llm', { modo: 'rag' }), null, 'llm comes only from the server');
  assert.equal(validarLote({ v: 'curto', e: [] }).ok, false);
  const l = validarLote({ v: VID, e: [{ n: 'lab' }, { n: 'xx' }, ...Array.from({ length: 40 }, () => ({ n: 'montar_tudo' }))] });
  assert.equal(l.ok, true);
  assert.equal(l.eventos.length, 24, 'at most 25 events per batch, unknown ones dropped');
});

test('São Paulo day and hour', () => {
  assert.deepEqual(diaHora(Date.parse('2026-12-17T02:30:00Z')), { dia: '2026-12-16', hora: 23 });
  assert.deepEqual(diaHora(Date.parse('2026-12-17T17:05:00Z')), { dia: '2026-12-17', hora: 14 });
});

test('totals per day and hour, unique visitors once per day, old ids forgotten', () => {
  const p = new Placar(sqlFalso());
  const t = Date.parse('2026-12-17T17:05:00Z');
  p.registrarLote(validarLote({ v: VID, e: [{ n: 'visita', p: { rota: 'learn/5' } }, { n: 'aula', p: { n: '5' } }] }), t);
  p.registrarLote(validarLote({ v: VID, e: [{ n: 'pergunta', p: { modo: 'rag', origem: 'sugestao', k: '4' } }] }), t + 60000);
  p.registrarLote(validarLote({ v: 'ffffffffffffffffffff', e: [{ n: 'visita', p: { rota: 'learn/5' } }] }), t + 3600000);
  p.contar('2026-12-17', 14, 'llm', 'modo=rag;provedor=Groq;status=ok');
  p.somar('2026-12-17', 'ms', 600);
  p.somar('2026-12-17', 'ms', 400);
  const r = resumir(p.dia('2026-12-17'));
  assert.equal(r.visitantes, 2);
  assert.equal(r.visitas, 2);
  assert.equal(r.perguntas, 1);
  assert.deepEqual(r.aulas_abertas, { 5: 1 });
  assert.deepEqual(r.perguntas_detalhe.modo, { rag: 1 });
  assert.deepEqual(r.llm.provedor, { Groq: 1 });
  assert.equal(r.llm_media.ms, 500);
  assert.deepEqual(r.por_hora[14], { visitantes: 1, visitas: 1, perguntas: 1 });
  assert.deepEqual(r.por_hora[15], { visitantes: 1, visitas: 1, perguntas: 0 });
  // three days later the ids of the 17th are gone, the counts stay
  p.registrarLote(validarLote({ v: 'eeeeeeeeeeeeeeeeeeee', e: [] }), Date.parse('2026-12-20T15:00:00Z'));
  assert.equal(p.sql.exec('SELECT * FROM visitante WHERE dia = ?', '2026-12-17').toArray().length, 0);
  assert.equal(resumir(p.dia('2026-12-17')).visitantes, 2);
});

const SITE = 'https://ricksonlivio.github.io';
const beacon = (body: string, origin = SITE) => new Request('https://coffeeai-rag.test.workers.dev/m', { method: 'POST', headers: { Origin: origin, 'Content-Type': 'text/plain' }, body });

test('POST /m stores a batch from the site; other origins and junk are ignored; GET /metricas reads it', async () => {
  _reset();
  const env = { METRICAS: namespaceFalso() };
  const ok = await worker.fetch(beacon(JSON.stringify({ v: VID, e: [{ n: 'visita', p: { rota: 'learn/5', lang: 'pt' } }, { n: 'lab' }] })), env);
  assert.equal(ok.status, 204);
  assert.equal(ok.headers.get('Access-Control-Allow-Origin'), SITE);
  assert.equal((await worker.fetch(beacon('{not json'), env)).status, 204);
  assert.equal((await worker.fetch(beacon(JSON.stringify({ v: VID, e: [{ n: 'lab' }] }), 'https://evil.example'), env)).status, 403);
  const res = await worker.fetch(new Request(`https://coffeeai-rag.test.workers.dev/metricas?dia=${diaHora().dia}`), env);
  assert.equal(res.status, 200);
  const d = await res.json();
  assert.equal(d.resumo.visitantes, 1);
  assert.equal(d.resumo.visitas, 1);
  assert.equal(d.resumo.laboratorio_aberto, 1);
  assert.equal((await worker.fetch(new Request('https://coffeeai-rag.test.workers.dev/metricas?dia=ontem'), env)).status, 400);
});

test('beacons are limited per IP (in memory only)', async () => {
  _reset();
  const env = { METRICAS: namespaceFalso() };
  const corpo = JSON.stringify({ v: VID, e: [{ n: 'montar_tudo' }] });
  for (let i = 0; i < 130; i++) await worker.fetch(beacon(corpo), env);
  const d = await (await worker.fetch(new Request(`https://coffeeai-rag.test.workers.dev/metricas?dia=${diaHora().dia}`), env)).json();
  const n = d.bruto.linhas.filter((l: { evento: string }) => l.evento === 'montar_tudo').reduce((s: number, l: { n: number }) => s + l.n, 0);
  assert.equal(n, 120);
});

// @ts-expect-error plain JS module
import { diasPedidos, linha, readme } from '../scripts/metricas/exportar.mjs';

test('the props the site sends are all on the relay list', () => {
  const casos: [string, Record<string, string>][] = [
    ['visita', { rota: 'learn/1,5', lang: 'en', tela: 'celular', origem: 'linkedin' }],
    ['pergunta', { modo: 'ambos', origem: 'digitada', sugestao: 'na', extracao: 'docling', estrategia: 'secoes', tamanho: '900', contexto: 'sim', k: '4', dims: '256', rerank: 'nao', posicao: 'fora', resultado: 'ok' }],
    ['bloco', { nome: 'pergunta', certo: 'nao' }],
    ['modelos', { qual: 'reranker', resultado: 'ok', dispositivo: 'webgpu' }],
    ['download', { arquivo: 'python' }],
  ];
  for (const [ev, p] of casos) assert.ok(!canonico(ev, p).includes('outro'), `${ev}: ${canonico(ev, p)}`);
});

test('export: default days, one summary line per day, README table', () => {
  assert.deepEqual(diasPedidos('', Date.parse('2026-12-17T22:00:00Z')), ['2026-12-16', '2026-12-17']);
  assert.deepEqual(diasPedidos('2026-12-17'), ['2026-12-17']);
  assert.throws(() => diasPedidos('17/12'));
  const p = new Placar(sqlFalso());
  p.registrarLote(validarLote({ v: VID, e: [{ n: 'aula', p: { n: '5' } }, { n: 'pergunta', p: { modo: 'rag' } }, { n: 'pergunta', p: { modo: 'cru' } }] }), Date.parse('2026-12-17T17:05:00Z'));
  const l = linha(resumir(p.dia('2026-12-17')));
  assert.equal(l.perguntas, 2);
  assert.equal(l.perguntas_rag, 1);
  assert.match(readme([l]), /\| 2026-12-17 \| 1 \| 0 \| 5: 1 \| 0 \| 2 \| 1 \/ 1 \/ 0 \|/);
});
