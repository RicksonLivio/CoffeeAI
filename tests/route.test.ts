// Tests for the hash routing utility (src/lib/route.ts).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { parseHash, toHash } from '../src/lib/route.ts';

// ---- parseHash ----

test('parseHash: empty string defaults to portfolio', () => {
  const r = parseHash('');
  assert.equal(r.tab, 'portfolio');
  assert.deepEqual(r.lessons, []);
  assert.equal(r.feedback, false);
});

test('parseHash: #portfolio', () => {
  const r = parseHash('#portfolio');
  assert.equal(r.tab, 'portfolio');
});

test('parseHash: #learn', () => {
  const r = parseHash('#learn');
  assert.equal(r.tab, 'learn');
  assert.deepEqual(r.lessons, []);
  assert.equal(r.feedback, false);
});

test('parseHash: #learn/1', () => {
  const r = parseHash('#learn/1');
  assert.equal(r.tab, 'learn');
  assert.deepEqual(r.lessons, [1]);
  assert.equal(r.feedback, false);
});

test('parseHash: #learn/1,2,3', () => {
  const r = parseHash('#learn/1,2,3');
  assert.deepEqual(r.lessons, [1, 2, 3]);
});

test('parseHash: #learn/feedback', () => {
  const r = parseHash('#learn/feedback');
  assert.equal(r.tab, 'learn');
  assert.deepEqual(r.lessons, []);
  assert.equal(r.feedback, true);
});

test('parseHash: #learn/FEEDBACK (case-insensitive)', () => {
  const r = parseHash('#learn/FEEDBACK');
  assert.equal(r.feedback, true);
  assert.deepEqual(r.lessons, []);
});

test('parseHash: #learn/feedback does not create lesson numbers', () => {
  const r = parseHash('#learn/feedback');
  assert.deepEqual(r.lessons, []);
});

test('parseHash: #resume', () => {
  const r = parseHash('#resume');
  assert.equal(r.tab, 'resume');
});

test('parseHash: unknown hash defaults to portfolio', () => {
  const r = parseHash('#xyz');
  assert.equal(r.tab, 'portfolio');
});

test('parseHash: without # prefix', () => {
  const r = parseHash('learn/1');
  assert.equal(r.tab, 'learn');
  assert.deepEqual(r.lessons, [1]);
});

test('parseHash: #learn/0 ignores 0 (lessons are 1-based)', () => {
  const r = parseHash('#learn/0');
  assert.deepEqual(r.lessons, []);
});

test('parseHash: #learn/abc produces no lessons', () => {
  const r = parseHash('#learn/abc');
  assert.deepEqual(r.lessons, []);
  assert.equal(r.feedback, false);
});

// ---- toHash ----

test('toHash: portfolio', () => {
  assert.equal(toHash({ tab: 'portfolio', lessons: [], feedback: false }), 'portfolio');
});

test('toHash: learn with lessons', () => {
  assert.equal(toHash({ tab: 'learn', lessons: [1, 3], feedback: false }), 'learn/1,3');
});

test('toHash: learn without lessons', () => {
  assert.equal(toHash({ tab: 'learn', lessons: [], feedback: false }), 'learn');
});

test('toHash: learn/feedback', () => {
  assert.equal(toHash({ tab: 'learn', lessons: [], feedback: true }), 'learn/feedback');
});

test('toHash: resume', () => {
  assert.equal(toHash({ tab: 'resume', lessons: [], feedback: false }), 'resume');
});

// ---- round-trip ----

test('round-trip: parseHash → toHash → parseHash', () => {
  for (const h of ['portfolio', 'learn', 'learn/1', 'learn/1,2,3', 'learn/feedback', 'resume']) {
    const r = parseHash(h);
    const h2 = toHash(r);
    const r2 = parseHash(h2);
    assert.deepEqual(r, r2, `Round-trip failed for: ${h}`);
  }
});
