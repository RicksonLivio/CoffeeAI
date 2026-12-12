/// <reference lib="webworker" />
/**
 * Lesson 5: the two models of the RAG lab run here, in a Web Worker, so the page stays responsive.
 * Embeddings: EmbeddingGemma 2 (text part only, 4-bit, ~175 MB). Reranker: mMiniLMv2 cross-encoder
 * trained on mMARCO (8-bit, ~118 MB), loaded only when the reranking block is used.
 * transformers.js keeps the downloaded files in the browser cache, so the second visit is instant.
 */
import {
  AutoConfig, AutoModel, AutoModelForSequenceClassification, AutoTokenizer, env,
  type PreTrainedModel, type PreTrainedTokenizer,
} from '@huggingface/transformers';

env.allowLocalModels = false;

// Every model is pinned to a commit, so what runs in class is what was tested.
export const EMB_ID = 'onnx-community/embeddinggemma-2-ONNX';
const EMB_REV = 'daa72c51243991dfcaf9f9137d2c573d8f7790c0';
// The official 4-bit graph uses GatherBlockQuantized, which the WebAssembly build of onnxruntime-web
// lacks. This copy replaces only that node with standard ONNX ops: the weights file, tokenizer and
// config are byte-identical to the official commit above (same SHA-256), and the vectors match exactly.
const EMB_WASM_ID = 'sjenit/embeddinggemma-2-ONNX-wasm';
const EMB_WASM_REV = 'ab555affbccc7008117901588dbdc6baf19a7fa1';
export const RR_ID = 'SugoLabs/mmarco-mMiniLMv2-L12-H384-v1';
const RR_REV = '6772eee1ea62dc82e1fcaaf3ed90c269fdcb1fcf';

type Qual = 'embedding' | 'reranker';
type Carregado = { model: PreTrainedModel; tok: PreTrainedTokenizer; dispositivo: string };

const carregados: Partial<Record<Qual, Promise<Carregado>>> = {};
const post = (m: unknown) => (self as unknown as DedicatedWorkerGlobalScope).postMessage(m);

function progresso(qual: Qual) {
  return (p: { status: string; file?: string; loaded?: number; total?: number }) => {
    if (p.status === 'progress' && p.file && p.total) post({ tipo: 'progresso', modelo: qual, arquivo: p.file, carregado: p.loaded ?? 0, total: p.total });
  };
}

async function abrir(qual: Qual, dispositivo: 'webgpu' | 'wasm'): Promise<Carregado> {
  const progress_callback = progresso(qual);
  if (qual === 'embedding') {
    const [id, revision] = dispositivo === 'webgpu' ? [EMB_ID, EMB_REV] : [EMB_WASM_ID, EMB_WASM_REV];
    const config = await AutoConfig.from_pretrained(id, { revision });
    // Text only: without these encoders the download drops from ~460 MB to ~175 MB.
    (config as unknown as Record<string, unknown>).vision_config = null;
    (config as unknown as Record<string, unknown>).audio_config = null;
    const model = await AutoModel.from_pretrained(id, { config, dtype: 'q4', device: dispositivo, revision, progress_callback });
    const tok = await AutoTokenizer.from_pretrained(id, { revision, progress_callback });
    return { model, tok, dispositivo };
  }
  const model = await AutoModelForSequenceClassification.from_pretrained(RR_ID, { dtype: 'q8', device: dispositivo, revision: RR_REV, progress_callback });
  const tok = await AutoTokenizer.from_pretrained(RR_ID, { revision: RR_REV, progress_callback });
  return { model, tok, dispositivo };
}

/** WebGPU only when the browser really hands out an adapter (navigator.gpu can exist without one). */
let gpu: Promise<boolean> | null = null;
function temGpu(): Promise<boolean> {
  if (!gpu) {
    const nav = navigator as Navigator & { gpu?: { requestAdapter(): Promise<unknown> } };
    gpu = nav.gpu ? nav.gpu.requestAdapter().then((a) => !!a, () => false) : Promise.resolve(false);
  }
  return gpu;
}

function carregar(qual: Qual): Promise<Carregado> {
  if (!carregados[qual]) {
    carregados[qual] = temGpu().then((g) => (g ? abrir(qual, 'webgpu').catch(() => abrir(qual, 'wasm')) : abrir(qual, 'wasm'))).catch((e) => {
      delete carregados[qual];
      throw e;
    });
  }
  return carregados[qual]!;
}

type Pedido =
  | { tipo: 'carregar'; id: number; modelo: Qual }
  | { tipo: 'embed'; id: number; textos: string[] }
  | { tipo: 'rerank'; id: number; pergunta: string; textos: string[] };

self.onmessage = async (ev: MessageEvent<Pedido>) => {
  const m = ev.data;
  try {
    if (m.tipo === 'carregar') {
      const c = await carregar(m.modelo);
      post({ tipo: 'ok', id: m.id, dispositivo: c.dispositivo });
    } else if (m.tipo === 'embed') {
      const { model, tok } = await carregar('embedding');
      const out: number[][] = [];
      const LOTE = 8;
      for (let i = 0; i < m.textos.length; i += LOTE) {
        const inputs = await tok(m.textos.slice(i, i + LOTE), { padding: true, truncation: true, max_length: 2048 });
        const res = (await model(inputs)) as { sentence_embedding: { tolist(): number[][] } };
        out.push(...res.sentence_embedding.tolist());
        post({ tipo: 'andamento', id: m.id, feitos: Math.min(m.textos.length, i + LOTE), total: m.textos.length });
      }
      post({ tipo: 'ok', id: m.id, vetores: out });
    } else if (m.tipo === 'rerank') {
      const { model, tok } = await carregar('reranker');
      const inputs = await tok(new Array(m.textos.length).fill(m.pergunta), { text_pair: m.textos, padding: true, truncation: true, max_length: 512 });
      const { logits } = (await model(inputs)) as { logits: { tolist(): number[][] } };
      post({ tipo: 'ok', id: m.id, notas: logits.tolist().map((l) => l[0]) });
    }
  } catch (e) {
    post({ tipo: 'erro', id: m.id, mensagem: e instanceof Error ? e.message : String(e) });
  }
};
