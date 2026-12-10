// Shared validation for the feedback system.
// Used by: Cloudflare Worker (relay), save.mjs (GitHub Actions), and tests.
// Pure ES module, no dependencies, plain JS so both Node and Workers can import it.

const VALID_AULAS = [
  'Aula 0 · Introdução à IA',
  'Aula 1 · Perceptron e MLP',
  'Aula 2 · CNN',
  'Aula 3 · Séries temporais',
  'Aula 4 · RNN',
  'Geral',
];

const TEXT_MIN = 1;
const TEXT_MAX = 2000;

/** Strip control characters (keep newline and tab). */
function stripControl(s) {
  return s.replace(/[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]/g, '');
}

/**
 * Validate and sanitize a feedback payload.
 * @param {unknown} body - The raw parsed JSON body.
 * @returns {{ ok: true, data: { aula: string, nota: number|null, texto: string } } | { ok: false, error: string }}
 */
export function validateFeedback(body) {
  if (body === null || typeof body !== 'object' || Array.isArray(body)) {
    return { ok: false, error: 'Body must be a JSON object.' };
  }

  const { aula, nota, texto, _hp } = body;

  // Honeypot: if filled, silently accept (200) but flag as spam.
  if (_hp !== undefined && _hp !== null && _hp !== '') {
    return { ok: false, error: '__honeypot__' };
  }

  // aula
  if (typeof aula !== 'string' || !VALID_AULAS.includes(aula)) {
    return { ok: false, error: `Invalid aula. Must be one of: ${VALID_AULAS.join(', ')}` };
  }

  // nota (optional: null, undefined, or integer 1–5)
  let cleanNota = null;
  if (nota !== undefined && nota !== null) {
    if (typeof nota !== 'number' || !Number.isInteger(nota) || nota < 1 || nota > 5) {
      return { ok: false, error: 'nota must be an integer 1–5 or null.' };
    }
    cleanNota = nota;
  }

  // texto
  if (typeof texto !== 'string') {
    return { ok: false, error: 'texto is required and must be a string.' };
  }
  const cleanTexto = stripControl(texto).trim();
  if (cleanTexto.length < TEXT_MIN) {
    return { ok: false, error: 'texto must be at least 1 character.' };
  }
  if (cleanTexto.length > TEXT_MAX) {
    return { ok: false, error: `texto must be at most ${TEXT_MAX} characters.` };
  }

  // Return only the allowed fields (strip extras).
  return { ok: true, data: { aula, nota: cleanNota, texto: cleanTexto } };
}

export { VALID_AULAS, TEXT_MAX, stripControl };
