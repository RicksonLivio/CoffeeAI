#!/usr/bin/env node
// Delete feedback entries from the 'feedback' branch.
// Works in a temporary clone (never touches the user's current working tree/branch).
//
// Usage:
//   node scripts/feedback/apagar.mjs --listar
//   node scripts/feedback/apagar.mjs --id <id> [--id <id2>]
//   node scripts/feedback/apagar.mjs --todos [--limpar-historico] [--sim]
//
// --limpar-historico: replace the branch with a single orphan commit (force-push
//   ONLY to refs/heads/feedback). Requires explicit confirmation unless --sim.
//   Note: GitHub may keep unreachable objects for a while after force-push.
// --sim: skip confirmation prompts (for scripting).
import { mkdtemp, readdir, readFile, rm } from 'node:fs/promises';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { execSync } from 'node:child_process';
import { createInterface } from 'node:readline';
import { regenerateIndex } from './lib.mjs';

function git(cmd, cwd) {
  return execSync(`git ${cmd}`, { cwd, encoding: 'utf-8', stdio: ['pipe', 'pipe', 'pipe'] }).trim();
}

function gitSafe(cmd, cwd) {
  try { return git(cmd, cwd); } catch { return null; }
}

async function confirm(msg) {
  const rl = createInterface({ input: process.stdin, output: process.stdout });
  return new Promise((resolve) => {
    rl.question(`${msg} (s/N) `, (answer) => {
      rl.close();
      resolve(answer.toLowerCase() === 's' || answer.toLowerCase() === 'y');
    });
  });
}

// Parse args.
const args = process.argv.slice(2);
const listar = args.includes('--listar');
const todos = args.includes('--todos');
const limparHistorico = args.includes('--limpar-historico');
const sim = args.includes('--sim');
const ids = [];
for (let i = 0; i < args.length; i++) {
  if (args[i] === '--id' && args[i + 1]) {
    ids.push(args[++i]);
  }
}

if (!listar && !todos && ids.length === 0) {
  console.error('Usage: node scripts/feedback/apagar.mjs --listar | --id <id> [--id ...] | --todos [--limpar-historico] [--sim]');
  process.exit(1);
}

// Get the remote URL from the current repo (CWD).
let remoteUrl;
try {
  remoteUrl = git('remote get-url origin', process.cwd());
} catch {
  console.error('Could not get remote URL. Are you in the CoffeeAI repo?');
  process.exit(1);
}

// Clone the feedback branch into a temp directory.
const tmpDir = await mkdtemp(join(tmpdir(), 'coffeeai-feedback-'));
const cloneDir = join(tmpDir, 'repo');

const cloneResult = gitSafe(`clone --single-branch --branch feedback "${remoteUrl}" "${cloneDir}"`, tmpDir);
const feedbackDir = join(cloneDir, 'feedback');

// Check if the clone succeeded and feedback/ exists.
let files;
try {
  files = (await readdir(feedbackDir)).filter((f) => f.endsWith('.json') && f !== 'index.json');
} catch {
  console.log('Nenhum feedback encontrado (branch feedback não existe ou está vazia).');
  await rm(tmpDir, { recursive: true, force: true });
  process.exit(0);
}

// --listar
if (listar) {
  if (files.length === 0) {
    console.log('Nenhum feedback.');
  } else {
    for (const f of files.sort()) {
      try {
        const item = JSON.parse(await readFile(join(feedbackDir, f), 'utf-8'));
        const preview = item.texto ? item.texto.slice(0, 60).replace(/\n/g, ' ') : '';
        console.log(`${item.id}  ${item.criado_em}  [${item.aula}]  ${preview}${item.texto?.length > 60 ? '…' : ''}`);
      } catch {
        console.log(`${f}  (malformed)`);
      }
    }
    console.log(`\nTotal: ${files.length}`);
  }
  await rm(tmpDir, { recursive: true, force: true });
  process.exit(0);
}

// Determine which files to delete.
let toDelete;
if (todos) {
  toDelete = files;
} else {
  toDelete = files.filter((f) => ids.some((id) => f === `${id}.json`));
  const found = toDelete.map((f) => f.replace('.json', ''));
  const missing = ids.filter((id) => !found.includes(id));
  if (missing.length) {
    console.error(`IDs não encontrados: ${missing.join(', ')}`);
    await rm(tmpDir, { recursive: true, force: true });
    process.exit(1);
  }
}

if (toDelete.length === 0) {
  console.log('Nada para apagar.');
  await rm(tmpDir, { recursive: true, force: true });
  process.exit(0);
}

console.log(`Apagando ${toDelete.length} feedback(s)...`);

// Configure git identity in the clone.
gitSafe('config user.name "CoffeeAI feedback admin"', cloneDir);
gitSafe('config user.email "noreply@coffeeai"', cloneDir);

if (limparHistorico) {
  if (!sim) {
    const ok = await confirm(
      `⚠ --limpar-historico vai substituir a branch feedback por um commit único (force-push).\n` +
      `  Isso remove o texto do histórico do git, mas o GitHub pode manter objetos inacessíveis por um tempo.\n` +
      `  Continuar?`
    );
    if (!ok) {
      console.log('Cancelado.');
      await rm(tmpDir, { recursive: true, force: true });
      process.exit(0);
    }
  }

  // Delete the selected files.
  for (const f of toDelete) {
    await rm(join(feedbackDir, f), { force: true });
  }
  await regenerateIndex(feedbackDir);

  // Create an orphan commit and force-push.
  git('checkout --orphan _clean', cloneDir);
  git('add -A', cloneDir);
  git('commit -m "Clean feedback branch"', cloneDir);
  git('branch -D feedback', cloneDir);
  git('branch -m feedback', cloneDir);
  git('push --force origin refs/heads/feedback', cloneDir);
  console.log('Branch feedback substituída por um commit único.');
} else {
  // Normal delete + push.
  for (const f of toDelete) {
    await rm(join(feedbackDir, f), { force: true });
  }
  await regenerateIndex(feedbackDir);

  git('add -A', cloneDir);
  const status = gitSafe('status --porcelain', cloneDir);
  if (!status) {
    console.log('Nenhuma mudança (os arquivos já não existiam).');
  } else {
    git('commit -m "Remove feedback"', cloneDir);
    git('push origin feedback', cloneDir);
    console.log('Feedback(s) removido(s) e push feito.');
  }
}

await rm(tmpDir, { recursive: true, force: true });
