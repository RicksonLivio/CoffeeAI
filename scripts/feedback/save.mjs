#!/usr/bin/env node
// Save a feedback entry. Called by the GitHub Actions workflow.
// Reads the payload from the PAYLOAD env var (JSON string),
// re-validates it, generates a server-side ID, writes the file,
// and regenerates the index.
//
// SECURITY: the payload is passed via env, never interpolated in shell.
// No field from the payload is used as a file name or path component.
import { mkdir, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { validateFeedback } from '../../relay/feedback-worker/validate.js';
import { generateId, regenerateIndex } from './lib.mjs';

const FEEDBACK_DIR = process.env.FEEDBACK_DIR;
if (!FEEDBACK_DIR) {
  console.error('FEEDBACK_DIR environment variable is required.');
  process.exit(1);
}

const raw = process.env.PAYLOAD;
if (!raw) {
  console.error('PAYLOAD environment variable is required.');
  process.exit(1);
}

let payload;
try {
  payload = JSON.parse(raw);
} catch {
  console.error('PAYLOAD is not valid JSON.');
  process.exit(1);
}

// workflow_dispatch inputs are always strings: '' means no score, '1'..'5' a score.
if (payload && typeof payload === 'object' && !Array.isArray(payload) && typeof payload.nota === 'string') {
  const n = payload.nota.trim();
  payload.nota = n === '' ? null : /^[1-5]$/.test(n) ? Number(n) : n;
}

// Re-validate with the same module used by the worker.
const result = validateFeedback(payload);
if (!result.ok) {
  console.error('Validation failed:', result.error);
  process.exit(1);
}

const id = generateId();
const entry = {
  id,
  criado_em: new Date().toISOString(),
  aula: result.data.aula,
  nota: result.data.nota,
  texto: result.data.texto,
};

await mkdir(join(FEEDBACK_DIR, 'feedback'), { recursive: true });

// Write the individual file (ID-based name, never from payload).
const filePath = join(FEEDBACK_DIR, 'feedback', `${id}.json`);
await writeFile(filePath, JSON.stringify(entry, null, 2) + '\n', 'utf-8');

// Regenerate the index.
const index = await regenerateIndex(join(FEEDBACK_DIR, 'feedback'));

console.log(`Saved feedback ${id} (${index.length} total).`);
