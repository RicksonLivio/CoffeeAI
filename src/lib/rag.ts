/**
 * Lesson 5 (RAG): the pure parts of the pipeline, with no model inside, so they can be tested.
 * Chunking, cosine similarity with the visible sum, top-k search, PCA down to 3D for the chart,
 * the prompt the relay builds (mirrors relay/rag-worker/validate.js) and the preset questions.
 */

export type Estrategia = 'fixo' | 'frases' | 'secoes';

export interface Chunk {
  id: number;
  texto: string;
  /** Character offsets in the extracted text (for highlighting). */
  inicio: number;
  fim: number;
  /** Nearest Markdown heading above the chunk, when there is one. */
  secao: string | null;
}

export interface ChunkConfig {
  estrategia: Estrategia;
  /** Target size in characters. */
  tamanho: number;
  /** Overlap in characters (fixed size only). */
  sobreposicao: number;
  /** Prefix each chunk with the title of the topic it belongs to (a cheap Contextual Retrieval). */
  contexto?: boolean;
}

export const CHUNK_PADRAO: ChunkConfig = { estrategia: 'secoes', tamanho: 900, sobreposicao: 100, contexto: false };

/** Rough token count used in the lesson: about 4 characters per token in Portuguese text. */
export function estimarTokens(texto: string): number {
  return Math.max(1, Math.round(texto.length / 4));
}

interface Titulo { pos: number; texto: string; unico: boolean }

/** Markdown headings, marking the ones that appear only once. Repeated ones ("Diagnóstico",
 *  "Sinais clínicos") are generic labels: they do not say which topic a chunk is about. */
export function titulos(text: string): Titulo[] {
  const hs = [...text.matchAll(/^#{1,6}\s+(.+)$/gm)].map((m) => ({ pos: m.index!, texto: m[1].trim() }));
  const n = new Map<string, number>();
  for (const h of hs) n.set(h.texto, (n.get(h.texto) || 0) + 1);
  return hs.map((h) => ({ ...h, unico: n.get(h.texto) === 1 }));
}

/** Last heading at or before `pos` (any, or only unique ones). */
function tituloEm(ts: Titulo[], pos: number, soUnicos: boolean): string | null {
  let out: string | null = null;
  for (const t of ts) {
    if (t.pos > pos) break;
    if (!soUnicos || t.unico) out = t.texto;
  }
  return out;
}

function trimRange(text: string, a: number, b: number): [number, number] {
  while (a < b && /\s/.test(text[a])) a++;
  while (b > a && /\s/.test(text[b - 1])) b--;
  return [a, b];
}

/** Fixed size: windows of `tamanho` characters, stepping `tamanho − sobreposicao`, cut at a space when possible. */
function chunkFixo(text: string, tamanho: number, sobreposicao: number): [number, number][] {
  const step = Math.max(1, tamanho - Math.min(sobreposicao, tamanho - 1));
  const out: [number, number][] = [];
  let a = 0;
  while (a < text.length) {
    let b = Math.min(text.length, a + tamanho);
    if (b < text.length) {
      const sp = text.lastIndexOf(' ', b);
      if (sp > a + tamanho * 0.6) b = sp;
    }
    out.push([a, b]);
    if (b >= text.length) break;
    let next = a + step;
    if (next >= b) next = b;
    const sp = text.indexOf(' ', next);
    a = sp >= 0 && sp < b ? sp + 1 : next;
  }
  return out;
}

/** Spans of sentences. A sentence ends at . ! ? followed by a space, at a blank line, or before a
 *  list item, table row or heading. A single line break is not an end: PDF extraction breaks lines
 *  in the middle of sentences. */
function sentenceSpans(text: string): [number, number][] {
  const out: [number, number][] = [];
  const re = /[.!?]+(?=\s)|\n[ \t]*\n|\n(?=[ \t]*(?:[•*|#-]|\d+\.\s))/g;
  let a = 0;
  let m: RegExpExecArray | null;
  while ((m = re.exec(text))) {
    const b = m.index + m[0].length;
    if (text.slice(a, b).trim()) out.push([a, b]);
    a = b;
  }
  if (text.slice(a).trim()) out.push([a, text.length]);
  return out;
}

/** Group consecutive spans until the next one would pass `tamanho`. */
function pack(spans: [number, number][], tamanho: number): [number, number][] {
  const out: [number, number][] = [];
  let cur: [number, number] | null = null;
  for (const s of spans) {
    if (!cur) cur = [s[0], s[1]];
    else if (s[1] - cur[0] <= tamanho) cur[1] = s[1];
    else {
      out.push(cur);
      cur = [s[0], s[1]];
    }
  }
  if (cur) out.push(cur);
  return out;
}

/** Sections: cut at Markdown headings and always start a new chunk at a heading that appears only
 *  once (a new topic, like a disease). Sub-sections with repeated headings ("Diagnóstico") are
 *  merged into the current chunk while it fits; a section bigger than `tamanho` is packed by
 *  sentences. Without headings (plain text) this falls back to sentences. */
function chunkSecoes(text: string, tamanho: number): [number, number][] {
  const ts = titulos(text);
  if (ts.length === 0) return pack(sentenceSpans(text), tamanho);
  const bounds = [0, ...ts.map((t) => t.pos).filter((p) => p > 0), text.length];
  const unicoEm = new Set(ts.filter((t) => t.unico).map((t) => t.pos));
  const out: [number, number][] = [];
  let cur: [number, number] | null = null;
  for (let i = 0; i < bounds.length - 1; i++) {
    const sec: [number, number] = [bounds[i], bounds[i + 1]];
    const novoTopico = unicoEm.has(sec[0]);
    if (cur && !novoTopico && sec[1] - cur[0] <= tamanho) {
      cur[1] = sec[1];
      continue;
    }
    // A heading alone (just the title line) goes with what follows it.
    if (cur && cur[1] - cur[0] < 80 && sec[1] - cur[0] <= tamanho) {
      cur[1] = sec[1];
      continue;
    }
    if (cur) out.push(cur);
    cur = sec;
    if (sec[1] - sec[0] > tamanho) {
      const local = sentenceSpans(text.slice(sec[0], sec[1])).map(([a, b]) => [a + sec[0], b + sec[0]] as [number, number]);
      const packed = pack(local, tamanho);
      out.push(...packed.slice(0, -1));
      cur = packed[packed.length - 1];
    }
  }
  if (cur) out.push(cur);
  return out;
}

/** Split the extracted text into chunks. */
export function dividir(text: string, cfg: ChunkConfig): Chunk[] {
  const tamanho = Math.max(50, Math.round(cfg.tamanho));
  const spans =
    cfg.estrategia === 'fixo'
      ? chunkFixo(text, tamanho, Math.max(0, Math.round(cfg.sobreposicao)))
      : cfg.estrategia === 'frases'
        ? pack(sentenceSpans(text), tamanho)
        : chunkSecoes(text, tamanho);
  const ts = titulos(text);
  const chunks: Chunk[] = [];
  for (const [a0, b0] of spans) {
    const [a, b] = trimRange(text, a0, b0);
    if (b - a < 2) continue;
    const firstLine = text.indexOf('\n', a);
    const secao = tituloEm(ts, firstLine < 0 || firstLine > b ? b : firstLine, true);
    let texto = text.slice(a, b);
    if (cfg.contexto && secao && !texto.startsWith(`## ${secao}`) && !texto.startsWith(`# ${secao}`)) texto = `[${secao}] ${texto}`;
    chunks.push({ id: chunks.length, texto, inicio: a, fim: b, secao });
  }
  return chunks;
}

// ---------------------------------------------------------------- vectors

export function dot(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

export function norma(a: ArrayLike<number>): number {
  return Math.sqrt(dot(a, a));
}

export function cosseno(a: ArrayLike<number>, b: ArrayLike<number>): number {
  const n = norma(a) * norma(b);
  return n === 0 ? 0 : dot(a, b) / n;
}

/** Matryoshka truncation: keep the first `dim` numbers and normalize again (required by the model card). */
export function truncar(v: ArrayLike<number>, dim: number): number[] {
  const t = Array.from(v).slice(0, dim);
  const n = norma(t);
  return n === 0 ? t : t.map((x) => x / n);
}

/** The cosine written out: the first `mostrar` products, the rest summed, and the norms. */
export function contaCosseno(q: ArrayLike<number>, d: ArrayLike<number>, mostrar = 6) {
  const termos = Array.from({ length: Math.min(mostrar, q.length) }, (_, i) => ({ q: q[i], d: d[i], p: q[i] * d[i] }));
  const total = dot(q, d);
  const parcial = termos.reduce((s, t) => s + t.p, 0);
  return { termos, resto: total - parcial, restantes: q.length - termos.length, produto: total, normaQ: norma(q), normaD: norma(d), cosseno: cosseno(q, d) };
}

export interface Resultado {
  id: number;
  score: number;
}

/** Exact (flat) search: compare the question with every vector and keep the k best. */
export function buscar(q: ArrayLike<number>, vetores: ArrayLike<number>[], k: number): Resultado[] {
  return vetores
    .map((v, id) => ({ id, score: cosseno(q, v) }))
    .sort((a, b) => b.score - a.score || a.id - b.id)
    .slice(0, Math.max(1, k));
}

export function sigmoide(x: number): number {
  return 1 / (1 + Math.exp(-x));
}

/** Reorder candidates by reranker score (higher first), keeping the old position for the "moved" arrows. */
export function reordenar(candidatos: Resultado[], notas: number[]) {
  return candidatos
    .map((c, i) => ({ ...c, antes: i, nota: notas[i] }))
    .sort((a, b) => b.nota - a.nota || a.antes - b.antes)
    .map((c, depois) => ({ ...c, depois }));
}

// ---------------------------------------------------------------- PCA to 3D

/** Deterministic PCA by power iteration with deflation. Returns the 3D coordinates of every row. */
export function pca3(linhas: ArrayLike<number>[]): { pontos: [number, number, number][]; variancia: number[] } {
  const n = linhas.length;
  if (n === 0) return { pontos: [], variancia: [] };
  const d = linhas[0].length;
  const media = new Array(d).fill(0);
  for (const r of linhas) for (let j = 0; j < d; j++) media[j] += r[j] / n;
  const X = linhas.map((r) => Array.from({ length: d }, (_, j) => r[j] - media[j]));
  const total = X.reduce((s, r) => s + dot(r, r), 0) || 1;
  const comps: number[][] = [];
  const vari: number[] = [];
  for (let c = 0; c < 3; c++) {
    // Start from a fixed, non-symmetric vector so results are reproducible.
    let v = Array.from({ length: d }, (_, j) => Math.sin(j * 12.9898 + c * 78.233) + 1.5);
    for (const u of comps) {
      const p = dot(v, u);
      v = v.map((x, j) => x - p * u[j]);
    }
    let lambda = 0;
    for (let it = 0; it < 200; it++) {
      const Xv = X.map((r) => dot(r, v));
      const w = new Array(d).fill(0);
      for (let i = 0; i < n; i++) for (let j = 0; j < d; j++) w[j] += X[i][j] * Xv[i];
      for (const u of comps) {
        const p = dot(w, u);
        for (let j = 0; j < d; j++) w[j] -= p * u[j];
      }
      const nw = norma(w);
      if (nw < 1e-12) break;
      const next = w.map((x) => x / nw);
      const diff = norma(next.map((x, j) => x - v[j]));
      v = next;
      lambda = nw;
      if (diff < 1e-9) break;
    }
    // Sign convention: the largest component is positive.
    let big = 0;
    for (let j = 1; j < d; j++) if (Math.abs(v[j]) > Math.abs(v[big])) big = j;
    if (v[big] < 0) v = v.map((x) => -x);
    comps.push(v);
    vari.push(lambda / total);
  }
  const pontos = X.map((r) => [dot(r, comps[0]), dot(r, comps[1]), dot(r, comps[2])] as [number, number, number]);
  return { pontos, variancia: vari };
}

// ---------------------------------------------------------------- prompt (mirrors the relay)

export const SISTEMA_CRU = 'Você é um assistente. Responda em português do Brasil, de forma objetiva, em até 5 frases.';
export const SISTEMA_RAG =
  'Você é um assistente que responde com base em trechos de um documento. Responda em português do Brasil, ' +
  'de forma objetiva, em até 5 frases. Use somente as informações dos trechos e cite o número do trecho entre ' +
  'colchetes, por exemplo [2]. Se os trechos não trouxerem a resposta, diga que o documento não traz essa informação.';

export function montarPrompt(pergunta: string, trechos: string[]): string {
  const ctx = trechos.map((t, i) => `[${i + 1}] ${t}`).join('\n\n');
  return `Trechos do documento:\n\n${ctx}\n\nPergunta: ${pergunta}`;
}

/** Limits enforced by the relay (keep in sync with relay/rag-worker/validate.js). */
export const LIMITES = { pergunta: 500, trechos: 8, trecho: 2500, contexto: 12000 };

/** Cut the chosen excerpts so the request fits the relay limits. */
export function caberNoLimite(trechos: string[]): string[] {
  const out: string[] = [];
  let total = 0;
  for (const t0 of trechos.slice(0, LIMITES.trechos)) {
    const t = t0.slice(0, LIMITES.trecho);
    if (total + t.length > LIMITES.contexto) break;
    out.push(t);
    total += t.length;
  }
  return out;
}

// ---------------------------------------------------------------- the example document

export interface PerguntaExemplo {
  texto: string;
  /** A phrase found only in the excerpt that holds the answer (null: the document has no answer). */
  marca: string | null;
  nota: string;
}

export const PERGUNTAS: PerguntaExemplo[] = [
  { texto: 'Quem é o Harvey?', marca: 'Harvey é um husky', nota: 'Só existe no texto invisível da página 9.' },
  { texto: 'Qual doença causa diarreia com sangue em filhotes de cachorro?', marca: 'gastroenterite\nhemorrágica', nota: 'Parvovirose: as palavras da pergunta não são as do texto.' },
  { texto: 'Como se confirma o diagnóstico de cinomose?', marca: 'confirmado por PCR', nota: 'Resposta curta dentro de uma seção grande.' },
  { texto: 'Qual é o tratamento de escolha da piometra?', marca: 'ovário-histerectomia sem demora', nota: 'Está numa lista.' },
  { texto: 'Como o vírus da imunodeficiência felina passa de um gato para outro?', marca: 'principalmente por mordedura', nota: 'FIV: o nome muda entre a pergunta e o texto.' },
  { texto: 'Quanto tempo o vírus da panleucopenia resiste no ambiente?', marca: 'até três meses em gaiolas', nota: 'Detalhe no fim da seção.' },
  { texto: 'Quais doenças da tabela são zoonoses?', marca: 'Fatal; zoonose; vacinação', nota: 'Está numa tabela: compare as duas extrações.' },
  { texto: 'O que é PUPD?', marca: 'urinar e beber muito', nota: 'Glossário no fim do documento.' },
  { texto: 'Qual é a dose de insulina para um cão diabético?', marca: null, nota: 'O documento não traz doses: o certo é dizer que não sabe.' },
];

/** Whitespace-insensitive search for the answer mark inside a chunk. */
export function contemMarca(texto: string, marca: string): boolean {
  const norm = (s: string) => s.replace(/\s+/g, ' ').toLowerCase();
  return norm(texto).includes(norm(marca));
}

/** Position (1-based) of the first retrieved chunk that holds the answer, or null. */
export function posicaoDaResposta(ids: number[], chunks: Chunk[], marca: string | null): number | null {
  if (!marca) return null;
  const i = ids.findIndex((id) => contemMarca(chunks[id]?.texto ?? '', marca));
  return i < 0 ? null : i + 1;
}

// ---------------------------------------------------------------- precomputed vectors

/** Chunk sizes offered in the lab (the precomputed vectors cover exactly these). */
export const TAMANHOS = [300, 500, 700, 900, 1200, 1500];
export const SOBREPOSICOES = [0, 100, 200];
export type Extracao = 'simples' | 'docling';

/** Every setup the lab offers for the example PDF. */
export function configsDoExemplo(): { extracao: Extracao; cfg: ChunkConfig }[] {
  const out: { extracao: Extracao; cfg: ChunkConfig }[] = [];
  for (const extracao of ['simples', 'docling'] as Extracao[])
    for (const contexto of [false, true])
      for (const tamanho of TAMANHOS) {
        for (const sobreposicao of SOBREPOSICOES) out.push({ extracao, cfg: { estrategia: 'fixo', tamanho, sobreposicao, contexto } });
        out.push({ extracao, cfg: { estrategia: 'frases', tamanho, sobreposicao: 0, contexto } });
        out.push({ extracao, cfg: { estrategia: 'secoes', tamanho, sobreposicao: 0, contexto } });
      }
  return out;
}

export function chaveConfig(extracao: string, cfg: ChunkConfig): string {
  const sob = cfg.estrategia === 'fixo' ? cfg.sobreposicao : 0;
  return `${extracao}-${cfg.estrategia}-${cfg.tamanho}-${sob}-${cfg.contexto ? 1 : 0}`;
}

/** FNV-1a (32 bits) of the chunk texts, to check that precomputed vectors belong to these chunks. */
export function hashTextos(textos: string[]): string {
  let h = 0x811c9dc5;
  const s = textos.join('\u0000');
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h.toString(16).padStart(8, '0');
}

/** float32 → IEEE 754 half precision (round to nearest even). */
export function paraF16(v: number): number {
  const f = new Float32Array([v]);
  const x = new Uint32Array(f.buffer)[0];
  const sinal = (x >>> 16) & 0x8000;
  let exp = ((x >>> 23) & 0xff) - 127 + 15;
  let mant = x & 0x7fffff;
  if (exp >= 31) return sinal | 0x7c00;
  if (exp <= 0) {
    if (exp < -10) return sinal;
    mant |= 0x800000;
    const shift = 14 - exp;
    let m = mant >> shift;
    if ((mant >> (shift - 1)) & 1 && ((mant & ((1 << (shift - 1)) - 1)) || m & 1)) m++;
    return sinal | m;
  }
  let m = mant >> 13;
  if (mant & 0x1000 && (mant & 0xfff || m & 1)) {
    m++;
    if (m === 0x400) { m = 0; exp++; if (exp >= 31) return sinal | 0x7c00; }
  }
  return sinal | (exp << 10) | m;
}

export function deF16(h: number): number {
  const sinal = h & 0x8000 ? -1 : 1;
  const exp = (h >> 10) & 0x1f;
  const mant = h & 0x3ff;
  if (exp === 0) return sinal * mant * 2 ** -24;
  if (exp === 31) return mant ? NaN : sinal * Infinity;
  return sinal * (1 + mant / 1024) * 2 ** (exp - 15);
}

/** Pack vectors as half floats (what the lab downloads) and unpack them. */
export function empacotar(vs: number[][]): Uint16Array {
  const d = vs[0]?.length ?? 0;
  const out = new Uint16Array(vs.length * d);
  vs.forEach((v, i) => v.forEach((x, j) => { out[i * d + j] = paraF16(x); }));
  return out;
}

export function desempacotar(buf: Uint16Array, d: number): number[][] {
  const n = Math.floor(buf.length / d);
  return Array.from({ length: n }, (_, i) => Array.from(buf.subarray(i * d, (i + 1) * d), deF16));
}
