// Tests for save.mjs logic: id format, file content, index ordering, malicious payloads.
// Uses a temp directory to simulate the feedback branch.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, readFile, mkdir, writeFile, rm } from 'node:fs/promises';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { execSync } from 'node:child_process';
// @ts-expect-error plain JS module
import { generateId, regenerateIndex } from '../scripts/feedback/lib.mjs';

test('generateId: format is YYYYMMDDHHMMSS_hexhexhexhex', () => {
  const id = generateId();
  assert.match(id, /^\d{14}_[0-9a-f]{8}$/);
});

test('generateId: two calls produce different ids', () => {
  const a = generateId();
  const b = generateId();
  assert.notEqual(a, b);
});

test('regenerateIndex: empty directory produces empty array', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'fb-test-'));
  try {
    const idx = await regenerateIndex(dir);
    assert.deepEqual(idx, []);
    const written = JSON.parse(await readFile(join(dir, 'index.json'), 'utf-8'));
    assert.deepEqual(written, []);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('regenerateIndex: sorts newest first', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'fb-test-'));
  try {
    const old = { id: 'a', criado_em: '2026-01-01T00:00:00.000Z', aula: 'Geral', nota: null, texto: 'old' };
    const nw = { id: 'b', criado_em: '2026-12-01T00:00:00.000Z', aula: 'Geral', nota: 3, texto: 'new' };
    await writeFile(join(dir, 'a.json'), JSON.stringify(old));
    await writeFile(join(dir, 'b.json'), JSON.stringify(nw));
    const idx = await regenerateIndex(dir);
    assert.equal(idx.length, 2);
    assert.equal(idx[0].id, 'b');
    assert.equal(idx[1].id, 'a');
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('regenerateIndex: skips malformed files', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'fb-test-'));
  try {
    await writeFile(join(dir, 'bad.json'), 'not json');
    await writeFile(join(dir, 'missing.json'), JSON.stringify({ id: 'x' })); // missing required fields
    const good = { id: 'g', criado_em: '2026-06-01T00:00:00.000Z', aula: 'Geral', nota: null, texto: 'ok' };
    await writeFile(join(dir, 'good.json'), JSON.stringify(good));
    const idx = await regenerateIndex(dir);
    assert.equal(idx.length, 1);
    assert.equal(idx[0].id, 'g');
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('regenerateIndex: ignores index.json and non-.json files', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'fb-test-'));
  try {
    await writeFile(join(dir, 'index.json'), '[]');
    await writeFile(join(dir, 'README.md'), '# test');
    const item = { id: 'x', criado_em: '2026-06-01T00:00:00.000Z', aula: 'Geral', nota: null, texto: 'ok' };
    await writeFile(join(dir, 'x.json'), JSON.stringify(item));
    const idx = await regenerateIndex(dir);
    assert.equal(idx.length, 1);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('save.mjs: saves a valid feedback and regenerates index', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'fb-save-'));
  const fbDir = join(dir, 'feedback');
  await mkdir(fbDir, { recursive: true });
  try {
    const payload = JSON.stringify({ aula: 'Aula 2 · MLP', nota: 5, texto: 'Awesome lesson!' });
    execSync(
      `node ${join(process.cwd(), 'scripts/feedback/save.mjs')}`,
      {
        env: { ...process.env, PAYLOAD: payload, FEEDBACK_DIR: dir },
        encoding: 'utf-8',
        stdio: ['pipe', 'pipe', 'pipe'],
      }
    );
    const index = JSON.parse(await readFile(join(fbDir, 'index.json'), 'utf-8'));
    assert.equal(index.length, 1);
    assert.equal(index[0].aula, 'Aula 2 · MLP');
    assert.equal(index[0].nota, 5);
    assert.equal(index[0].texto, 'Awesome lesson!');
    assert.match(index[0].id, /^\d{14}_[0-9a-f]{8}$/);
    assert.ok(index[0].criado_em);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});
test('save.mjs: workflow_dispatch inputs (nota as text) are normalized, bad text nota rejected', async () => {
  const save = join(process.cwd(), 'scripts/feedback/save.mjs');
  const run = (dir: string, p: object) => execSync(`node ${save}`, {
    env: { ...process.env, PAYLOAD: JSON.stringify(p), FEEDBACK_DIR: dir }, encoding: 'utf-8', stdio: ['pipe', 'pipe', 'pipe'],
  });
  const dir = await mkdtemp(join(tmpdir(), 'fb-save-'));
  try {
    run(dir, { aula: 'Geral', nota: '4', texto: 'manual "quoted" test' });
    run(dir, { aula: 'Geral', nota: '', texto: 'no score' });
    const index = JSON.parse(await readFile(join(dir, 'feedback', 'index.json'), 'utf-8'));
    assert.deepEqual(index.map((e: { nota: number | null }) => e.nota).sort(), [4, null].sort());
    assert.ok(index.some((e: { texto: string }) => e.texto === 'manual "quoted" test'));
    assert.throws(() => run(dir, { aula: 'Geral', nota: '9', texto: 'x' }));
    assert.throws(() => run(dir, { aula: 'Geral', nota: '4.5', texto: 'x' }));
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});


test('save.mjs: rejects invalid payload', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'fb-save-'));
  await mkdir(join(dir, 'feedback'), { recursive: true });
  try {
    assert.throws(() => {
      execSync(
        `node ${join(process.cwd(), 'scripts/feedback/save.mjs')}`,
        {
          env: { ...process.env, PAYLOAD: JSON.stringify({ aula: 'bad', texto: '' }), FEEDBACK_DIR: dir },
          encoding: 'utf-8',
          stdio: ['pipe', 'pipe', 'pipe'],
        }
      );
    });
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('save.mjs: path traversal in fields does not escape feedback dir', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'fb-save-'));
  await mkdir(join(dir, 'feedback'), { recursive: true });
  try {
    const payload = JSON.stringify({ aula: 'Geral', texto: '../../../etc/passwd', nota: null });
    execSync(
      `node ${join(process.cwd(), 'scripts/feedback/save.mjs')}`,
      {
        env: { ...process.env, PAYLOAD: payload, FEEDBACK_DIR: dir },
        encoding: 'utf-8',
        stdio: ['pipe', 'pipe', 'pipe'],
      }
    );
    const index = JSON.parse(await readFile(join(dir, 'feedback', 'index.json'), 'utf-8'));
    assert.equal(index.length, 1);
    // The texto is stored as-is (it's just text, not a path), and the filename is the generated id.
    assert.equal(index[0].texto, '../../../etc/passwd');
    assert.match(index[0].id, /^\d{14}_[0-9a-f]{8}$/);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('save.mjs: huge texto within limit is accepted', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'fb-save-'));
  await mkdir(join(dir, 'feedback'), { recursive: true });
  try {
    const payload = JSON.stringify({ aula: 'Geral', texto: 'x'.repeat(2000) });
    execSync(
      `node ${join(process.cwd(), 'scripts/feedback/save.mjs')}`,
      {
        env: { ...process.env, PAYLOAD: payload, FEEDBACK_DIR: dir },
        encoding: 'utf-8',
        stdio: ['pipe', 'pipe', 'pipe'],
      }
    );
    const index = JSON.parse(await readFile(join(dir, 'feedback', 'index.json'), 'utf-8'));
    assert.equal(index[0].texto.length, 2000);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('save.mjs: non-object JSON payload is rejected', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'fb-save-'));
  await mkdir(join(dir, 'feedback'), { recursive: true });
  try {
    assert.throws(() => {
      execSync(
        `node ${join(process.cwd(), 'scripts/feedback/save.mjs')}`,
        {
          env: { ...process.env, PAYLOAD: '"just a string"', FEEDBACK_DIR: dir },
          encoding: 'utf-8',
          stdio: ['pipe', 'pipe', 'pipe'],
        }
      );
    });
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});
