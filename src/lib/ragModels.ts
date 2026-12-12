/**
 * Lesson 5: the page-side handle to the model worker (src/lib/ragModels.worker.ts) and to the LLM relay.
 * One worker per tab; requests are matched to answers by id. Download progress is broadcast to listeners.
 */

export const EMB_INFO = {
  id: 'onnx-community/embeddinggemma-2-ONNX',
  nome: 'EmbeddingGemma 2 (Google)',
  mb: 175,
  dims: 768,
  prefixoPergunta: 'task: search result | query: ',
  prefixoDocumento: 'title: none | text: ',
};
export const RR_INFO = { id: 'SugoLabs/mmarco-mMiniLMv2-L12-H384-v1', nome: 'mMiniLMv2 mMARCO (cross-encoder)', mb: 118 };

export type Qual = 'embedding' | 'reranker';
export interface Progresso { modelo: Qual; carregado: number; total: number }

let worker: Worker | null = null;
let seq = 0;
const pendentes = new Map<number, { ok: (v: any) => void; erro: (e: Error) => void; andamento?: (f: number, t: number) => void }>();
const ouvintes = new Set<(p: Progresso) => void>();
const arquivos: Record<Qual, Map<string, [number, number]>> = { embedding: new Map(), reranker: new Map() };

function w(): Worker {
  if (worker) return worker;
  worker = new Worker(new URL('./ragModels.worker.ts', import.meta.url), { type: 'module' });
  worker.onmessage = (ev) => {
    const m = ev.data;
    if (m.tipo === 'progresso') {
      arquivos[m.modelo as Qual].set(m.arquivo, [m.carregado, m.total]);
      let c = 0;
      let t = 0;
      for (const [a, b] of arquivos[m.modelo as Qual].values()) { c += a; t += b; }
      ouvintes.forEach((f) => f({ modelo: m.modelo, carregado: c, total: t }));
      return;
    }
    const p = pendentes.get(m.id);
    if (!p) return;
    if (m.tipo === 'andamento') { p.andamento?.(m.feitos, m.total); return; }
    pendentes.delete(m.id);
    if (m.tipo === 'erro') p.erro(new Error(m.mensagem));
    else p.ok(m);
  };
  return worker;
}

function pedir<T>(msg: Record<string, unknown>, andamento?: (f: number, t: number) => void): Promise<T> {
  const id = ++seq;
  return new Promise<T>((ok, erro) => {
    pendentes.set(id, { ok, erro, andamento });
    w().postMessage({ ...msg, id });
  });
}

export function ouvirProgresso(f: (p: Progresso) => void): () => void {
  ouvintes.add(f);
  return () => { ouvintes.delete(f); };
}

const prontos: Partial<Record<Qual, Promise<string>>> = {};
/** Load a model (downloads it the first time). Resolves to the device used: 'webgpu' or 'wasm'. */
export function carregarModelo(modelo: Qual): Promise<string> {
  if (!prontos[modelo]) {
    prontos[modelo] = pedir<{ dispositivo: string }>({ tipo: 'carregar', modelo }).then((r) => r.dispositivo).catch((e) => {
      delete prontos[modelo];
      throw e;
    });
  }
  return prontos[modelo]!;
}

export async function embedDocumentos(textos: string[], andamento?: (f: number, t: number) => void): Promise<number[][]> {
  const r = await pedir<{ vetores: number[][] }>({ tipo: 'embed', textos: textos.map((t) => EMB_INFO.prefixoDocumento + t) }, andamento);
  return r.vetores;
}

export async function embedPergunta(pergunta: string): Promise<number[]> {
  const r = await pedir<{ vetores: number[][] }>({ tipo: 'embed', textos: [EMB_INFO.prefixoPergunta + pergunta] });
  return r.vetores[0];
}

export async function rerank(pergunta: string, textos: string[]): Promise<number[]> {
  const r = await pedir<{ notas: number[] }>({ tipo: 'rerank', pergunta, textos });
  return r.notas;
}

// ---------------------------------------------------------------- LLM relay

export const RAG_ENDPOINT: string = import.meta.env.VITE_RAG_ENDPOINT || 'https://coffeeai-rag.ricksonlivio.workers.dev';

export interface Resposta { texto: string; tokens_entrada: number | null; tokens_saida: number | null; ms: number }
export interface Comparacao { provedor: string; modelo: string; cru?: Resposta; rag?: Resposta; cache: boolean }

/** An anonymous id per browser tab, used only for the per-person rate limit. */
export function sessaoId(): string {
  const K = 'coffeeai-rag-sessao';
  let s = sessionStorage.getItem(K);
  if (!s) {
    s = (crypto.randomUUID?.() ?? `${Date.now()}-${Math.random()}`).replace(/[^A-Za-z0-9_-]/g, '').slice(0, 40);
    sessionStorage.setItem(K, s);
  }
  return s;
}

export async function comparar(pergunta: string, trechos: string[], modo: 'ambos' | 'rag' | 'cru' = 'ambos'): Promise<Comparacao> {
  const res = await fetch(RAG_ENDPOINT, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ sessao: sessaoId(), pergunta, trechos: trechos.map((texto, id) => ({ id, texto })), modo }),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `Erro ${res.status}`);
  return data as Comparacao;
}
