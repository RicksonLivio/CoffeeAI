// Validation for the RAG lesson relay (Aula 5). Pure ES module, no dependencies,
// shared by the Worker (relay/rag-worker/worker.js) and the tests.

export const LIMITS = {
  SESSION_MIN: 8,
  SESSION_MAX: 64,
  QUESTION_MAX: 500,
  CHUNKS_MAX: 8,
  CHUNK_MAX: 2500,
  CONTEXT_MAX: 12000,
  BODY_MAX: 32768,
};

const SESSION_RE = /^[A-Za-z0-9_-]+$/;

/** Strip control characters (keep newline and tab). */
export function stripControl(s) {
  return s.replace(/[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]/g, '');
}

/**
 * Validate a /compare request body.
 * { sessao, pergunta, trechos: [{ id, texto }], modo: 'ambos' | 'rag' | 'cru' }
 * Returns { ok: true, data } or { ok: false, error }.
 */
export function validateCompare(body) {
  if (!body || typeof body !== 'object' || Array.isArray(body)) return { ok: false, error: 'Body must be a JSON object' };

  const { sessao, pergunta, trechos = [], modo = 'ambos' } = body;

  if (typeof sessao !== 'string' || sessao.length < LIMITS.SESSION_MIN || sessao.length > LIMITS.SESSION_MAX || !SESSION_RE.test(sessao)) {
    return { ok: false, error: 'Invalid sessao' };
  }
  if (!['ambos', 'rag', 'cru'].includes(modo)) return { ok: false, error: 'Invalid modo' };

  if (typeof pergunta !== 'string') return { ok: false, error: 'pergunta must be a string' };
  const q = stripControl(pergunta).trim();
  if (!q) return { ok: false, error: 'pergunta is empty' };
  if (q.length > LIMITS.QUESTION_MAX) return { ok: false, error: `pergunta exceeds ${LIMITS.QUESTION_MAX} characters` };

  if (!Array.isArray(trechos)) return { ok: false, error: 'trechos must be an array' };
  if (trechos.length > LIMITS.CHUNKS_MAX) return { ok: false, error: `At most ${LIMITS.CHUNKS_MAX} trechos` };
  if (modo !== 'cru' && trechos.length === 0) return { ok: false, error: 'trechos is empty' };

  const clean = [];
  let total = 0;
  for (const t of trechos) {
    if (!t || typeof t !== 'object' || typeof t.texto !== 'string') return { ok: false, error: 'Each trecho needs a texto string' };
    const texto = stripControl(t.texto).trim();
    if (!texto) return { ok: false, error: 'Empty trecho' };
    if (texto.length > LIMITS.CHUNK_MAX) return { ok: false, error: `A trecho exceeds ${LIMITS.CHUNK_MAX} characters` };
    total += texto.length;
    const id = Number.isInteger(t.id) && t.id >= 0 && t.id < 100000 ? t.id : clean.length;
    clean.push({ id, texto });
  }
  if (total > LIMITS.CONTEXT_MAX) return { ok: false, error: `trechos exceed ${LIMITS.CONTEXT_MAX} characters in total` };

  return { ok: true, data: { sessao, pergunta: q, trechos: clean, modo } };
}

/** Messages for the raw call: the question alone, no document. */
export function rawMessages(pergunta) {
  return [
    { role: 'system', content: 'Você é um assistente. Responda em português do Brasil, de forma objetiva, em até 5 frases.' },
    { role: 'user', content: pergunta },
  ];
}

/** Messages for the RAG call: the retrieved excerpts, numbered, then the question. */
export function ragMessages(pergunta, trechos) {
  const ctx = trechos.map((t, i) => `[${i + 1}] ${t.texto}`).join('\n\n');
  return [
    {
      role: 'system',
      content:
        'Você é um assistente que responde com base em trechos de um documento. Responda em português do Brasil, ' +
        'de forma objetiva, em até 5 frases. Use somente as informações dos trechos e cite o número do trecho entre ' +
        'colchetes, por exemplo [2]. Se os trechos não trouxerem a resposta, diga que o documento não traz essa informação.',
    },
    { role: 'user', content: `Trechos do documento:\n\n${ctx}\n\nPergunta: ${pergunta}` },
  ];
}
