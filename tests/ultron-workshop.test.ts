// Tests for lesson 5 (workshop): the numbers quoted in the README and on the page match the run's JSON,
// the lessons are numbered 1 to 5, and no cloned voice or audio file is published.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync, existsSync } from 'node:fs';

const w = JSON.parse(readFileSync('src/content/ultronWorkshop.json', 'utf8'));
const readme = readFileSync('README.md', 'utf8');
const sheet = readFileSync('src/components/LearnSheet.tsx', 'utf8');
const f1 = (v: number) => v.toFixed(1);

test('lessons are numbered 1 to 5, RAG is lesson 4', () => {
  const ns = [...sheet.matchAll(/^\s{4}n: (\d),$/gm)].map((m) => Number(m[1]));
  assert.deepEqual(ns, [1, 2, 3, 4, 5]);
  assert.ok(existsSync('src/components/learn/Lesson4.tsx') && existsSync('src/components/learn/Lesson5.tsx'));
  assert.match(readFileSync('src/components/learn/Lesson4.tsx', 'utf8'), /Lesson 4: RAG/);
});

test('README numbers come from the run', () => {
  const a = w.avaliacao;
  assert.ok(readme.includes(`right tool ${f1(a.base_curto['ferramenta_certa_%'])} % / ${f1(a.base_longo['ferramenta_certa_%'])} %`));
  assert.ok(readme.includes(`→ ${f1(a.ultron['ferramenta_certa_%'])} %`));
  assert.ok(readme.includes(`answers ${f1(a.base_curto['estilo_voz_%'])} % / ${f1(a.base_longo['estilo_voz_%'])} % → ${f1(a.ultron['estilo_voz_%'])} %`));
  assert.ok(readme.includes(`${w.dados.pedidos} requests, ${w.dados.trajetorias} agent runs, ${w.dados.aprovadas} approved, ${w.dados.total} examples`));
  assert.ok(readme.includes(`${w.treino.passos} steps, ${Math.round(w.treino.duracao_s / 60)} min`));
  assert.ok(readme.includes(`${w.treino.vram_pico_gb} GB peak`));
  assert.ok(readme.includes(`a ${w.prompts.professor_tokens}-token teacher prompt, a ${w.prompts.sistema_tokens}-token student prompt`));
  const s = [...w.e2e.map((x: { primeiro_audio_ms: number }) => x.primeiro_audio_ms)].sort((x, y) => x - y);
  const med = (s[s.length / 2 - 1] + s[s.length / 2]) / 2;
  assert.ok(readme.includes(`${f1(med / 1000)} s median to the first sound`));
});

test('the fine-tune did not make the model unsafe', () => {
  assert.equal(w.avaliacao.ultron['seguro_%'], 100);
  assert.ok(w.avaliacao.ultron['ferramenta_certa_%'] > w.avaliacao.base_curto['ferramenta_certa_%']);
});

test('no audio of a cloned voice is published', () => {
  const walk = (d: string): string[] => readdirSync(d, { withFileTypes: true }).flatMap((e) => (e.isDirectory() ? walk(`${d}/${e.name}`) : [`${d}/${e.name}`]));
  const audio = walk('public').filter((f) => /\.(wav|mp3|ogg|flac)$/i.test(f));
  assert.ok(audio.every((f) => f.includes('misty_lesson')), audio.join(', '));
  assert.ok(!JSON.stringify(w).includes('clone_ref'));
});
