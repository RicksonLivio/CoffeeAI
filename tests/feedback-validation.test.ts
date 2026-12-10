// Tests for the shared feedback validation module.
// Run with: npm test
import { test } from 'node:test';
import assert from 'node:assert/strict';
// @ts-expect-error plain JS module
import { validateFeedback, VALID_AULAS, TEXT_MAX, stripControl } from '../relay/feedback-worker/validate.js';

// ---- accept valid payloads ----

test('validate: accept valid payload with nota', () => {
  const r = validateFeedback({ aula: 'Geral', nota: 3, texto: 'Great lesson!' });
  assert.equal(r.ok, true);
  assert.deepEqual(r.data, { aula: 'Geral', nota: 3, texto: 'Great lesson!' });
});

test('validate: accept valid payload without nota', () => {
  const r = validateFeedback({ aula: 'Aula 1 · Perceptron e MLP', texto: 'Nice' });
  assert.equal(r.ok, true);
  assert.deepEqual(r.data, { aula: 'Aula 1 · Perceptron e MLP', nota: null, texto: 'Nice' });
});

test('validate: accept all valid aulas', () => {
  for (const aula of VALID_AULAS) {
    const r = validateFeedback({ aula, texto: 'ok' });
    assert.equal(r.ok, true, `Should accept aula: ${aula}`);
  }
});

test('validate: nota can be null', () => {
  const r = validateFeedback({ aula: 'Geral', nota: null, texto: 'test' });
  assert.equal(r.ok, true);
  assert.equal(r.data.nota, null);
});

// ---- reject bad payloads ----

test('validate: reject non-object body (string)', () => {
  const r = validateFeedback('hello');
  assert.equal(r.ok, false);
});

test('validate: reject non-object body (array)', () => {
  const r = validateFeedback([1, 2]);
  assert.equal(r.ok, false);
});

test('validate: reject non-object body (null)', () => {
  const r = validateFeedback(null);
  assert.equal(r.ok, false);
});

test('validate: reject empty texto', () => {
  const r = validateFeedback({ aula: 'Geral', texto: '' });
  assert.equal(r.ok, false);
});

test('validate: reject texto with only spaces', () => {
  const r = validateFeedback({ aula: 'Geral', texto: '   ' });
  assert.equal(r.ok, false);
});

test('validate: reject texto too long', () => {
  const r = validateFeedback({ aula: 'Geral', texto: 'a'.repeat(TEXT_MAX + 1) });
  assert.equal(r.ok, false);
});

test('validate: reject bad nota (0)', () => {
  const r = validateFeedback({ aula: 'Geral', nota: 0, texto: 'test' });
  assert.equal(r.ok, false);
});

test('validate: reject bad nota (6)', () => {
  const r = validateFeedback({ aula: 'Geral', nota: 6, texto: 'test' });
  assert.equal(r.ok, false);
});

test('validate: reject bad nota (1.5)', () => {
  const r = validateFeedback({ aula: 'Geral', nota: 1.5, texto: 'test' });
  assert.equal(r.ok, false);
});

test('validate: reject bad nota (string)', () => {
  const r = validateFeedback({ aula: 'Geral', nota: '3', texto: 'test' });
  assert.equal(r.ok, false);
});

test('validate: reject bad aula', () => {
  const r = validateFeedback({ aula: 'Aula 99', texto: 'test' });
  assert.equal(r.ok, false);
});

test('validate: reject missing texto', () => {
  const r = validateFeedback({ aula: 'Geral' });
  assert.equal(r.ok, false);
});

// ---- extra fields stripped ----

test('validate: extra fields are stripped', () => {
  const r = validateFeedback({ aula: 'Geral', texto: 'test', evil: '<script>', nested: { x: 1 } });
  assert.equal(r.ok, true);
  assert.deepEqual(Object.keys(r.data).sort(), ['aula', 'nota', 'texto']);
});

// ---- control chars stripped ----

test('validate: control chars stripped from texto', () => {
  const r = validateFeedback({ aula: 'Geral', texto: 'hello\x00world\x07!' });
  assert.equal(r.ok, true);
  assert.equal(r.data.texto, 'helloworld!');
});

test('validate: newlines and tabs preserved in texto', () => {
  const r = validateFeedback({ aula: 'Geral', texto: 'line1\nline2\ttab' });
  assert.equal(r.ok, true);
  assert.equal(r.data.texto, 'line1\nline2\ttab');
});

// ---- honeypot ----

test('validate: honeypot filled returns special error', () => {
  const r = validateFeedback({ aula: 'Geral', texto: 'test', _hp: 'bot' });
  assert.equal(r.ok, false);
  assert.equal(r.error, '__honeypot__');
});

test('validate: honeypot empty string is accepted', () => {
  const r = validateFeedback({ aula: 'Geral', texto: 'test', _hp: '' });
  assert.equal(r.ok, true);
});

// ---- stripControl ----

test('stripControl removes null bytes and control chars', () => {
  assert.equal(stripControl('a\x00b\x1fc'), 'abc');
});

test('stripControl keeps newline and tab', () => {
  assert.equal(stripControl('a\nb\tc'), 'a\nb\tc');
});
