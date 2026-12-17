// Tests for src/lib/rag.ts and the published example document of lesson 5.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import {
  dividir, cosseno, contaCosseno, buscar, truncar, pca3, reordenar, montarPrompt, caberNoLimite,
  PERGUNTAS, contemMarca, posicaoDaResposta, estimarTokens, LIMITES, SISTEMA_RAG,
} from '../src/lib/rag.ts';
// @ts-expect-error plain JS module
import { ragMessages, rawMessages, LIMITS } from '../relay/rag-worker/validate.js';

const simples = readFileSync('public/rag/extracao_simples.txt', 'utf-8');
const docling = readFileSync('public/rag/extracao_docling.md', 'utf-8');

test('both extractions keep the hidden paragraph of page 9 and every preset answer', () => {
  for (const t of [simples, docling]) {
    assert.ok(t.includes('husky'), 'the white 3-pt paragraph is in the extracted text');
    for (const p of PERGUNTAS) if (p.marca) assert.ok(contemMarca(t, p.marca), p.marca);
  }
  assert.ok(!simples.includes('\x7f'));
  assert.ok(docling.includes('| Raiva '), 'Docling keeps the table as Markdown');
  // The hidden paragraph is a surprise for the students: no preset question points to it.
  assert.ok(PERGUNTAS.every((p) => !/husky|harvey/i.test(p.texto + (p.marca ?? '') + p.nota)));
});

test('the precomputed question vectors and the evaluation match the preset questions', () => {
  const pre = JSON.parse(readFileSync('public/rag/vetores/perguntas.json', 'utf-8'));
  assert.deepEqual(pre, PERGUNTAS.map((p) => p.texto));
  const av = JSON.parse(readFileSync('src/content/ragAvaliacao.json', 'utf-8'));
  assert.deepEqual(av.perguntas, PERGUNTAS.map((p) => p.texto));
  for (const l of av.linhas) for (const k of ['busca', 'd256', 'rerank']) assert.equal(l[k].length, PERGUNTAS.length, k);
});

test('the token figures quoted in the lesson match the document', () => {
  const tk = JSON.parse(readFileSync('src/content/ragTokens.json', 'utf-8'));
  assert.equal(tk.documento.caracteres, docling.length);
  assert.equal(tk.llm.tokens.join(''), tk.frase);
  assert.equal(tk.embedding.tokens.join(''), tk.frase);
  assert.ok(Math.abs(docling.length / tk.documento.tokensLlm - 4) < 0.3, 'about 4 characters per token');
  assert.ok(docling.includes(tk.exemplo.trecho.split(' · ')[1]));
});

test('fixed-size chunks respect the size, overlap and cover the text', () => {
  const cs = dividir(simples, { estrategia: 'fixo', tamanho: 500, sobreposicao: 100 });
  assert.ok(cs.length > 30);
  for (const c of cs) assert.ok(c.texto.length <= 500, String(c.texto.length));
  for (let i = 1; i < cs.length; i++) {
    assert.ok(cs[i].inicio < cs[i - 1].fim, 'consecutive chunks overlap');
    assert.ok(cs[i].inicio > cs[i - 1].inicio, 'chunks move forward');
  }
  assert.equal(cs[cs.length - 1].fim, simples.trimEnd().length);
  const sem = dividir(simples, { estrategia: 'fixo', tamanho: 500, sobreposicao: 0 });
  assert.ok(sem.length < cs.length);
});

test('sentence chunks end at sentence or line boundaries and stay under the size when possible', () => {
  const cs = dividir(simples, { estrategia: 'frases', tamanho: 600, sobreposicao: 0 });
  const big = cs.filter((c) => c.texto.length > 600);
  assert.ok(big.length <= 1);
  for (const c of cs) assert.ok(/[.!?:)\]a-zà-ú0-9%"]$/i.test(c.texto), c.texto.slice(-20));
});

test('section chunks follow the Docling headings and keep the section name', () => {
  const cs = dividir(docling, { estrategia: 'secoes', tamanho: 900, sobreposicao: 0 });
  const piometra = cs.filter((c) => /piometra/i.test(c.texto));
  assert.ok(piometra.length >= 1);
  assert.ok(cs.some((c) => c.secao === 'Glossário' || /Glossário/.test(c.texto)));
  for (const c of cs) assert.ok(c.texto.length <= 900 || !/[.!?]/.test(c.texto.slice(0, 900)), String(c.texto.length));
  // a lone heading never becomes its own chunk
  assert.ok(cs.every((c) => !/^#{1,6} [^\n]+$/.test(c.texto)));
});

test('cosine, written-out sum and Matryoshka truncation', () => {
  assert.equal(cosseno([1, 0], [0, 1]), 0);
  assert.ok(Math.abs(cosseno([1, 2, 3], [2, 4, 6]) - 1) < 1e-12);
  const q = [0.6, 0.8, 0, 0, 0, 0, 0, 0];
  const d = [0.8, 0.6, 0, 0, 0, 0, 0, 0];
  const c = contaCosseno(q, d, 3);
  assert.equal(c.termos.length, 3);
  assert.ok(Math.abs(c.termos[0].p - 0.48) < 1e-12);
  assert.equal(c.restantes, 5);
  assert.ok(Math.abs(c.produto - 0.96) < 1e-12);
  assert.ok(Math.abs(c.cosseno - 0.96) < 1e-12);
  const t = truncar([3, 4, 12], 2);
  assert.deepEqual(t.map((x) => Number(x.toFixed(6))), [0.6, 0.8]);
});

test('search returns the k most similar, best first; rerank tracks the moves', () => {
  const vs = [[1, 0], [0.9, 0.1], [0, 1], [-1, 0]];
  const r = buscar([1, 0], vs, 2);
  assert.deepEqual(r.map((x) => x.id), [0, 1]);
  const rr = reordenar(r, [-2, 5]);
  assert.deepEqual(rr.map((x) => [x.id, x.antes, x.depois]), [[1, 1, 0], [0, 0, 1]]);
});

test('PCA to 3D separates two clusters on the first axis and is deterministic', () => {
  const rows = [[1, 0, 0, 0.1], [0.9, 0.1, 0, 0], [1, 0.05, 0.05, 0], [-1, 0, 0, 0], [-0.9, 0, 0.1, 0], [-1, -0.1, 0, 0.05]];
  const a = pca3(rows);
  const b = pca3(rows);
  assert.deepEqual(a, b);
  const x = a.pontos.map((p) => p[0]);
  assert.ok(Math.sign(x[0]) === Math.sign(x[1]) && Math.sign(x[1]) === Math.sign(x[2]));
  assert.ok(Math.sign(x[3]) === -Math.sign(x[0]));
  assert.ok(a.variancia[0] > 0.9);
  assert.ok(a.variancia[0] >= a.variancia[1] && a.variancia[1] >= a.variancia[2]);
});

test('the prompt shown in the lab is exactly the one the relay sends', () => {
  const trechos = ['A', 'B'];
  const relay = ragMessages('P?', trechos.map((texto, id) => ({ id, texto })));
  assert.equal(relay[1].content, montarPrompt('P?', trechos));
  assert.equal(relay[0].content, SISTEMA_RAG);
  assert.equal(rawMessages('P?')[1].content, 'P?');
  assert.deepEqual(LIMITES, { pergunta: LIMITS.QUESTION_MAX, trechos: LIMITS.CHUNKS_MAX, trecho: LIMITS.CHUNK_MAX, contexto: LIMITS.CONTEXT_MAX });
});

test('caberNoLimite keeps the request inside the relay limits', () => {
  const out = caberNoLimite(Array.from({ length: 12 }, () => 'x'.repeat(3000)));
  assert.ok(out.length <= LIMITES.trechos);
  assert.ok(out.every((t) => t.length <= LIMITES.trecho));
  assert.ok(out.join('').length <= LIMITES.contexto);
});

test('posicaoDaResposta finds the rank of the chunk with the answer', () => {
  const cs = dividir(docling, { estrategia: 'secoes', tamanho: 700, sobreposicao: 0 });
  const glossario = cs.findIndex((c) => contemMarca(c.texto, 'urinar e beber muito'));
  assert.ok(glossario > 0);
  assert.equal(posicaoDaResposta([0, glossario], cs, 'urinar e beber muito'), 2);
  assert.equal(posicaoDaResposta([0], cs, 'urinar e beber muito'), null);
  assert.equal(posicaoDaResposta([0], cs, null), null);
  assert.equal(estimarTokens('abcd'.repeat(10)), 10);
});

import { configsDoExemplo, chaveConfig, hashTextos, paraF16, deF16, empacotar, desempacotar } from '../src/lib/rag.ts';

test('half-float packing keeps vectors close enough for search', () => {
  for (const x of [0, 1, -1, 0.5, 0.0123, -0.2, 65504, 1e-6]) assert.ok(Math.abs(deF16(paraF16(x)) - x) <= Math.abs(x) * 1e-3 + 6e-8, String(x));
  const v = [Array.from({ length: 768 }, (_, i) => Math.sin(i) / 20)];
  const back = desempacotar(empacotar(v), 768);
  assert.ok(Math.abs(cosseno(v[0], back[0]) - 1) < 1e-6);
});

test('the example setups have unique keys; the hash changes with the chunks', () => {
  const cs = configsDoExemplo();
  assert.equal(cs.length, 120);
  assert.equal(new Set(cs.map((c) => chaveConfig(c.extracao, c.cfg))).size, 120);
  assert.notEqual(hashTextos(['a', 'b']), hashTextos(['ab']));
  assert.equal(hashTextos(['x']), hashTextos(['x']));
});
