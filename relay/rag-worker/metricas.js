// Anonymous usage metrics for CoffeeAI. Pure ES module, shared by the Worker and the tests.
//
// What is kept: totals per day and hour (America/Sao_Paulo) of a fixed list of events, each with a
// fixed list of allowed properties and values. Unknown events are dropped; unknown properties or
// values are dropped or replaced by "outro". Never kept: IP, user agent, question text, file names,
// free text of any kind. Unique visitors are counted with a random id the browser makes again every
// day; the ids themselves are deleted after two days, only the count stays.

const SIM_NAO = ['sim', 'nao'];
const POS = ['1', '2', '3', '4', '5', '6', '7', '8', '9', '10', 'fora', 'na'];

/** event -> { prop: allowed values (array) or RegExp } */
export const EVENTOS = {
  visita: {
    rota: /^(portfolio|resume|learn|learn\/feedback|learn\/[1-9](,[1-9])*)$/,
    lang: ['pt', 'en'],
    tela: ['celular', 'tablet', 'computador'],
    origem: ['direto', 'interno', 'google', 'linkedin', 'github', 'whatsapp', 'outro'],
  },
  aula: { n: ['1', '2', '3', '4', '5', '6', '7', '8', '9'] },
  idioma: { para: ['pt', 'en'] },
  download: { arquivo: ['curriculo', 'diploma', 'artigo', 'python', 'outro'] },
  lab: {},
  bloco: {
    nome: ['doc', 'extracao', 'chunking', 'embedding', 'banco', 'busca', 'rerank', 'prompt', 'llm', 'pergunta'],
    certo: SIM_NAO,
  },
  montar_tudo: {},
  modelos: { qual: ['embedding', 'reranker'], resultado: ['ok', 'erro'], dispositivo: ['webgpu', 'wasm', 'na'] },
  arquivo_enviado: { tipo: ['md', 'txt'] },
  pergunta: {
    modo: ['rag', 'cru', 'ambos'],
    origem: ['sugestao', 'digitada'],
    sugestao: ['0', '1', '2', '3', '4', '5', '6', '7', 'na'],
    extracao: ['simples', 'docling', 'arquivo'],
    estrategia: ['fixo', 'frases', 'secoes'],
    tamanho: ['300', '500', '700', '900', '1200', '1500'],
    contexto: SIM_NAO,
    k: ['1', '2', '3', '4', '5', '6', '7', '8'],
    dims: ['768', '256'],
    rerank: SIM_NAO,
    posicao: POS,
    resultado: ['ok', 'erro'],
  },
  // Recorded by the Worker itself after each LLM call (not accepted from the browser).
  llm: {
    modo: ['rag', 'cru', 'ambos'],
    provedor: ['Groq', 'DeepSeek', 'nenhum'],
    status: ['ok', 'cache', 'limite', 'erro'],
  },
};

/** Events the browser may send (llm is server-side only). */
export const DO_NAVEGADOR = Object.keys(EVENTOS).filter((e) => e !== 'llm');

export const LIMITES_M = { BODY_MAX: 6000, EVENTOS_MAX: 25, POR_IP_MIN: 120 };

const VID = /^[a-f0-9]{16,40}$/;

/** Keep only allowed props and values; returns a canonical key "a=x;b=y" (sorted) or null. */
export function canonico(evento, props, permitidos = DO_NAVEGADOR) {
  if (!permitidos.includes(evento)) return null;
  const esquema = EVENTOS[evento];
  const partes = [];
  for (const prop of Object.keys(esquema).sort()) {
    const raw = props && typeof props === 'object' ? props[prop] : undefined;
    if (raw === undefined || raw === null || raw === '') continue;
    const v = String(raw).slice(0, 40);
    const regra = esquema[prop];
    const ok = regra instanceof RegExp ? regra.test(v) : regra.includes(v);
    partes.push(`${prop}=${ok ? v : 'outro'}`);
  }
  return partes.join(';');
}

/** Validate a beacon body: { v: visitorId, e: [{ n, p }] }. Returns { ok, vid, eventos:[{evento,chave}] }. */
export function validarLote(body) {
  if (!body || typeof body !== 'object' || Array.isArray(body)) return { ok: false };
  const vid = typeof body.v === 'string' && VID.test(body.v) ? body.v : null;
  if (!vid || !Array.isArray(body.e)) return { ok: false };
  const eventos = [];
  for (const ev of body.e.slice(0, LIMITES_M.EVENTOS_MAX)) {
    if (!ev || typeof ev.n !== 'string') continue;
    const chave = canonico(ev.n, ev.p);
    if (chave !== null) eventos.push({ evento: ev.n, chave });
  }
  return { ok: true, vid, eventos };
}

/** Day (YYYY-MM-DD) and hour (0-23) in São Paulo time. */
export function diaHora(ms = Date.now()) {
  const f = new Intl.DateTimeFormat('en-CA', { timeZone: 'America/Sao_Paulo', year: 'numeric', month: '2-digit', day: '2-digit', hour: '2-digit', hourCycle: 'h23' });
  const p = Object.fromEntries(f.formatToParts(new Date(ms)).map((x) => [x.type, x.value]));
  return { dia: `${p.year}-${p.month}-${p.day}`, hora: Number(p.hour) };
}

/** Turn a canonical key back into an object. */
export function propsDe(chave) {
  if (!chave) return {};
  return Object.fromEntries(chave.split(';').map((kv) => kv.split('=')));
}

/**
 * The store, on top of a SQL handle with Cloudflare's `exec(sql, ...params)` API
 * (returns a cursor with toArray()). Tests use node:sqlite behind the same API.
 */
export class Placar {
  constructor(sql) {
    this.sql = sql;
    sql.exec(`CREATE TABLE IF NOT EXISTS contagem (dia TEXT, hora INTEGER, evento TEXT, chave TEXT, n INTEGER, PRIMARY KEY (dia, hora, evento, chave))`);
    sql.exec(`CREATE TABLE IF NOT EXISTS visitante (dia TEXT, vid TEXT, PRIMARY KEY (dia, vid))`);
    sql.exec(`CREATE TABLE IF NOT EXISTS soma (dia TEXT, campo TEXT, total REAL, n INTEGER, PRIMARY KEY (dia, campo))`);
  }

  contar(dia, hora, evento, chave, n = 1) {
    this.sql.exec(
      `INSERT INTO contagem (dia, hora, evento, chave, n) VALUES (?, ?, ?, ?, ?)
       ON CONFLICT (dia, hora, evento, chave) DO UPDATE SET n = n + excluded.n`,
      dia, hora, evento, chave, n,
    );
  }

  somar(dia, campo, valor) {
    if (!Number.isFinite(valor)) return;
    this.sql.exec(
      `INSERT INTO soma (dia, campo, total, n) VALUES (?, ?, ?, 1)
       ON CONFLICT (dia, campo) DO UPDATE SET total = total + excluded.total, n = n + 1`,
      dia, campo, valor,
    );
  }

  /** Count the visitor once per day (first hour seen), then forget ids older than two days. */
  visitante(dia, hora, vid) {
    const novo = this.sql.exec(`INSERT OR IGNORE INTO visitante (dia, vid) VALUES (?, ?) RETURNING vid`, dia, vid).toArray().length > 0;
    if (novo) {
      this.contar(dia, hora, 'visitante', '');
      const limite = new Date(Date.parse(`${dia}T12:00:00Z`) - 2 * 86400000).toISOString().slice(0, 10);
      this.sql.exec(`DELETE FROM visitante WHERE dia < ?`, limite);
    }
    return novo;
  }

  registrarLote(lote, ms = Date.now()) {
    const { dia, hora } = diaHora(ms);
    this.visitante(dia, hora, lote.vid);
    for (const { evento, chave } of lote.eventos) this.contar(dia, hora, evento, chave);
  }

  /** Everything kept for one day. */
  dia(dia) {
    const linhas = this.sql.exec(`SELECT hora, evento, chave, n FROM contagem WHERE dia = ? ORDER BY hora, evento, chave`, dia).toArray()
      .map((r) => ({ hora: Number(r.hora), evento: r.evento, props: propsDe(r.chave), n: Number(r.n) }));
    const somas = Object.fromEntries(this.sql.exec(`SELECT campo, total, n FROM soma WHERE dia = ?`, dia).toArray()
      .map((r) => [r.campo, { total: Number(r.total), n: Number(r.n) }]));
    return { dia, linhas, somas };
  }
}

/** A readable summary of one day (used by the export script and by the GET endpoint). */
export function resumir({ dia, linhas, somas }) {
  const total = (ev, f = () => true) => linhas.filter((l) => l.evento === ev && f(l.props)).reduce((s, l) => s + l.n, 0);
  const porProp = (ev) => {
    const out = {};
    for (const l of linhas.filter((x) => x.evento === ev)) {
      for (const [k, v] of Object.entries(l.props)) {
        out[k] ??= {};
        out[k][v] = (out[k][v] || 0) + l.n;
      }
    }
    return out;
  };
  const porHora = {};
  for (const l of linhas) {
    if (!['visitante', 'visita', 'pergunta'].includes(l.evento)) continue;
    porHora[l.hora] ??= { visitantes: 0, visitas: 0, perguntas: 0 };
    porHora[l.hora][l.evento === 'visitante' ? 'visitantes' : l.evento === 'visita' ? 'visitas' : 'perguntas'] += l.n;
  }
  const media = (c) => (somas[c] && somas[c].n ? Math.round(somas[c].total / somas[c].n) : null);
  return {
    dia,
    visitantes: total('visitante'),
    visitas: total('visita'),
    aulas_abertas: porProp('aula').n || {},
    laboratorio_aberto: total('lab'),
    perguntas: total('pergunta'),
    perguntas_detalhe: porProp('pergunta'),
    llm: porProp('llm'),
    llm_media: { ms: media('ms'), tokens_entrada: media('tokens_entrada'), tokens_saida: media('tokens_saida') },
    blocos: porProp('bloco'),
    modelos: porProp('modelos'),
    visitas_detalhe: porProp('visita'),
    downloads: porProp('download').arquivo || {},
    por_hora: porHora,
  };
}
