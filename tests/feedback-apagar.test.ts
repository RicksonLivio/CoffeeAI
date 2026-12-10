// Tests for apagar.mjs: deletion logic against a temporary local bare repo.
// No network required.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, writeFile, readFile, mkdir, rm } from 'node:fs/promises';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { execSync } from 'node:child_process';

function git(cmd: string, cwd: string) {
  return execSync(`git ${cmd}`, { cwd, encoding: 'utf-8', stdio: ['pipe', 'pipe', 'pipe'] }).trim();
}

/** Create a bare repo with a 'feedback' branch containing two feedback entries. */
async function setupBareRepo() {
  const base = await mkdtemp(join(tmpdir(), 'fb-bare-'));
  const bareDir = join(base, 'bare.git');
  const workDir = join(base, 'work');

  // Create the bare repo.
  git(`init --bare "${bareDir}"`, base);

  // Clone it, create the feedback branch with two entries, and push.
  git(`clone "${bareDir}" "${workDir}"`, base);
  git('checkout --orphan feedback', workDir);

  await mkdir(join(workDir, 'feedback'), { recursive: true });
  const entry1 = { id: '20260101000000_aabbccdd', criado_em: '2026-01-01T00:00:00.000Z', aula: 'Geral', nota: 3, texto: 'First' };
  const entry2 = { id: '20260601000000_11223344', criado_em: '2026-06-01T00:00:00.000Z', aula: 'Aula 1 · Perceptron e MLP', nota: null, texto: 'Second' };
  await writeFile(join(workDir, 'feedback', `${entry1.id}.json`), JSON.stringify(entry1));
  await writeFile(join(workDir, 'feedback', `${entry2.id}.json`), JSON.stringify(entry2));
  await writeFile(join(workDir, 'feedback', 'index.json'), JSON.stringify([entry2, entry1]));
  await writeFile(join(workDir, 'README.md'), '# Feedback');

  git('config user.name "Test"', workDir);
  git('config user.email "test@test.com"', workDir);
  git('add -A', workDir);
  git('commit -m "Initial feedback"', workDir);
  git('push origin feedback', workDir);

  // Clean up working copy.
  await rm(workDir, { recursive: true, force: true });

  return { base, bareDir, entry1, entry2 };
}

/** Create a fake repo with origin pointing to the bare repo, to run apagar against. */
async function setupFakeOrigin(base: string, bareDir: string) {
  const fakeDir = join(base, 'fake');
  await mkdir(fakeDir);
  git('init', fakeDir);
  git('config user.name "Test"', fakeDir);
  git('config user.email "test@test.com"', fakeDir);
  git(`remote add origin "${bareDir}"`, fakeDir);
  // Create a dummy commit so git doesn't complain about the empty repo.
  await writeFile(join(fakeDir, '.gitkeep'), '');
  git('add .', fakeDir);
  git('commit -m "init"', fakeDir);
  return fakeDir;
}

test('apagar --listar: lists feedback entries', async () => {
  const { base, bareDir } = await setupBareRepo();
  try {
    const fakeDir = await setupFakeOrigin(base, bareDir);
    const output = execSync(
      `node ${join(process.cwd(), 'scripts/feedback/apagar.mjs')} --listar`,
      { cwd: fakeDir, encoding: 'utf-8', stdio: ['pipe', 'pipe', 'pipe'] }
    );
    assert.ok(output.includes('20260101000000_aabbccdd'));
    assert.ok(output.includes('20260601000000_11223344'));
    assert.ok(output.includes('Total: 2'));
  } finally {
    await rm(base, { recursive: true, force: true });
  }
});

test('apagar --id: deletes a specific entry', async () => {
  const { base, bareDir, entry2 } = await setupBareRepo();
  try {
    const fakeDir = await setupFakeOrigin(base, bareDir);
    execSync(
      `node ${join(process.cwd(), 'scripts/feedback/apagar.mjs')} --id ${entry2.id}`,
      { cwd: fakeDir, encoding: 'utf-8', stdio: ['pipe', 'pipe', 'pipe'] }
    );

    // Verify: clone the feedback branch and check only entry1 remains.
    const checkDir = join(base, 'check');
    git(`clone --single-branch --branch feedback "${bareDir}" "${checkDir}"`, base);
    const index = JSON.parse(await readFile(join(checkDir, 'feedback', 'index.json'), 'utf-8'));
    assert.equal(index.length, 1);
    assert.equal(index[0].id, '20260101000000_aabbccdd');
  } finally {
    await rm(base, { recursive: true, force: true });
  }
});

test('apagar --todos --sim: deletes all entries', async () => {
  const { base, bareDir } = await setupBareRepo();
  try {
    const fakeDir = await setupFakeOrigin(base, bareDir);
    execSync(
      `node ${join(process.cwd(), 'scripts/feedback/apagar.mjs')} --todos --sim`,
      { cwd: fakeDir, encoding: 'utf-8', stdio: ['pipe', 'pipe', 'pipe'] }
    );

    const checkDir = join(base, 'check');
    git(`clone --single-branch --branch feedback "${bareDir}" "${checkDir}"`, base);
    const index = JSON.parse(await readFile(join(checkDir, 'feedback', 'index.json'), 'utf-8'));
    assert.deepEqual(index, []);
  } finally {
    await rm(base, { recursive: true, force: true });
  }
});

test('apagar --todos --limpar-historico --sim: replaces branch with orphan commit', async () => {
  const { base, bareDir } = await setupBareRepo();
  try {
    const fakeDir = await setupFakeOrigin(base, bareDir);
    execSync(
      `node ${join(process.cwd(), 'scripts/feedback/apagar.mjs')} --todos --limpar-historico --sim`,
      { cwd: fakeDir, encoding: 'utf-8', stdio: ['pipe', 'pipe', 'pipe'] }
    );

    // After limpar-historico, the feedback branch should have exactly 1 commit.
    const checkDir = join(base, 'check');
    git(`clone --single-branch --branch feedback "${bareDir}" "${checkDir}"`, base);
    const log = git('log --oneline', checkDir);
    assert.equal(log.split('\n').length, 1);
    const index = JSON.parse(await readFile(join(checkDir, 'feedback', 'index.json'), 'utf-8'));
    assert.deepEqual(index, []);
  } finally {
    await rm(base, { recursive: true, force: true });
  }
});
