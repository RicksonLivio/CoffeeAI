// Tests for scripts/release/next-version.mjs (pure functions, no git needed).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { latestTag, bumpType, nextVersion, releaseNotes } from '../scripts/release/next-version.mjs';

const c = (subject: string, body = '', sha = 'abcdef1234567') => ({ subject, body, sha });

test('latestTag ignores non-SemVer tags and compares numerically', () => {
  assert.equal(latestTag(['before-lesson3-cnn', 'before-lesson3-backprop']), null);
  assert.equal(latestTag(['v1.2.0', 'v1.10.0', 'v1.9.3', 'before-lesson3-cnn']), 'v1.10.0');
  assert.equal(latestTag(['v2.0.0', 'v10.0.0']), 'v10.0.0');
});

test('bumpType: patch by default, minor for lessons or [minor], major for [major]', () => {
  assert.equal(bumpType([c('Feedback: remove Aula 3 and Aula 4')]), 'patch');
  assert.equal(bumpType([c('Fix typo'), c('Lesson 5: RAG')]), 'minor');
  assert.equal(bumpType([c('Aula 5: RAG no code')]), 'minor');
  assert.equal(bumpType([c('New section', 'details [minor]')]), 'minor');
  assert.equal(bumpType([c('Lesson 5: RAG'), c('Rewrite [major]')]), 'major');
});

test('bumpType: [skip release] on the newest commit or no commits means no release', () => {
  assert.equal(bumpType([]), null);
  assert.equal(bumpType([c('README typo [skip release]'), c('Lesson 5: RAG')]), null);
  assert.equal(bumpType([c('Fix'), c('old [skip release]')]), 'patch');
});

test('nextVersion', () => {
  assert.equal(nextVersion(null, 'patch', '1.0.0'), '1.0.0');
  assert.equal(nextVersion('v1.0.0', 'patch', '1.0.0'), '1.0.1');
  assert.equal(nextVersion('v1.0.3', 'minor', '1.0.0'), '1.1.0');
  assert.equal(nextVersion('v1.4.2', 'major', '1.0.0'), '2.0.0');
  assert.equal(nextVersion('v1.0.0', null, '1.0.0'), null);
});

test('releaseNotes lists commits and links the diff', () => {
  const notes = releaseNotes([c('Fix A', '', '1111111aaaa'), c('Fix B', '', '2222222bbbb')], 'v1.0.0', 'RicksonLivio/CoffeeAI');
  assert.match(notes, /^Changes since v1\.0\.0:/);
  assert.match(notes, /- Fix A \(1111111\)\n- Fix B \(2222222\)/);
  assert.match(notes, /compare\/v1\.0\.0\.\.\.1111111/);
  assert.match(releaseNotes([c('X')], null, 'r/r'), /^First tagged release/);
});
