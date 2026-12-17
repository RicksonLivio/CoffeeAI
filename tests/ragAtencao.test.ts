// Tests for src/lib/ragAtencao.ts: the toy numbers quoted in lesson 5, the PDF and the slides.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { passoToy } from '../src/lib/ragAtencao.ts';

const TOY = JSON.parse(readFileSync('src/content/ragAtencao.json', 'utf-8'));

const r = (x: number, d = 3) => Number(x.toFixed(d));

test('without the excerpt the "program" neuron fires and the model invents', () => {
  const s = passoToy(TOY, false);
  assert.deepEqual(s.atencao.map((x) => r(x)), [0.141, 0.141, 0.141, 0.578]);
  assert.deepEqual(s.h.map((x) => r(x)), [0.058, 0.942]);
  assert.equal(s.neuronios[0].a, 0, 'urine neuron off (negative sum, ReLU gives 0)');
  assert.equal(r(s.neuronios[1].a), 1.327);
  assert.equal(r(s.saida[1].p), 0.995);
});

test('with the excerpt, same weights: attention moves to it and the neurons swap', () => {
  const s = passoToy(TOY, true);
  const noTrecho = s.atencao.slice(0, TOY.trecho.length).reduce((a, b) => a + b, 0);
  assert.equal(r(noTrecho, 2), 0.72);
  assert.deepEqual(s.h.map((x) => r(x, 2)), [0.71, 0.29]);
  assert.equal(r(s.neuronios[0].a, 2), 0.83);
  assert.equal(s.neuronios[1].a, 0);
  assert.equal(r(s.saida[0].p), 0.965);
  // probabilities and attention add up to 1
  for (const xs of [s.atencao, s.saida.map((o) => o.p)]) assert.ok(Math.abs(xs.reduce((a, b) => a + b, 0) - 1) < 1e-12);
});
