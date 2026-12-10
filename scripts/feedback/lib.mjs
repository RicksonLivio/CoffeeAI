// Shared utilities for the feedback system (save + delete scripts).
// Pure ES module, no dependencies beyond Node built-ins.
import { readdir, readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';

/**
 * Generate a unique feedback ID: UTC timestamp + random hex.
 * @returns {string}
 */
export function generateId() {
  const ts = new Date().toISOString().replace(/[-:T]/g, '').replace(/\.\d+Z$/, '');
  const hex = Array.from(crypto.getRandomValues(new Uint8Array(4)))
    .map((b) => b.toString(16).padStart(2, '0'))
    .join('');
  return `${ts}_${hex}`;
}

/**
 * Regenerate feedback/index.json from individual feedback/*.json files.
 * Reads all .json files in the directory (except index.json), parses them,
 * validates shape, sorts newest first, and writes index.json.
 * @param {string} feedbackDir - Absolute path to the feedback/ directory.
 * @returns {Promise<object[]>} The index array.
 */
export async function regenerateIndex(feedbackDir) {
  const files = await readdir(feedbackDir);
  const items = [];

  for (const f of files) {
    if (f === 'index.json' || !f.endsWith('.json')) continue;
    try {
      const raw = await readFile(join(feedbackDir, f), 'utf-8');
      const item = JSON.parse(raw);
      // Validate shape: must have id, criado_em, aula, texto.
      if (
        item &&
        typeof item === 'object' &&
        typeof item.id === 'string' &&
        typeof item.criado_em === 'string' &&
        typeof item.aula === 'string' &&
        typeof item.texto === 'string'
      ) {
        items.push(item);
      }
    } catch {
      // Skip malformed files.
    }
  }

  // Sort newest first by criado_em.
  items.sort((a, b) => (b.criado_em > a.criado_em ? 1 : b.criado_em < a.criado_em ? -1 : 0));

  await writeFile(join(feedbackDir, 'index.json'), JSON.stringify(items, null, 2) + '\n', 'utf-8');
  return items;
}
