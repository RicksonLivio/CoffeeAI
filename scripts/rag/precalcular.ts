// Lesson 5: precomputes the chunk vectors of the example PDF for every setup the lab offers, so the
// lab does not spend minutes embedding on computers without WebGPU. Same model and revision as the
// browser (EmbeddingGemma 2, 4-bit), stored as half floats in public/rag/vetores/.
// Run from the repo root: npm run rag:precalcular
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { AutoConfig, AutoModel, AutoTokenizer } from '@huggingface/transformers';
import { configsDoExemplo, chaveConfig, dividir, empacotar, hashTextos } from '../../src/lib/rag.ts';

const ID = 'onnx-community/embeddinggemma-2-ONNX';
const REV = 'daa72c51243991dfcaf9f9137d2c573d8f7790c0';
const PREFIXO = 'title: none | text: ';
const DIR = 'public/rag/vetores';
const textos = { simples: readFileSync('public/rag/extracao_simples.txt', 'utf-8'), docling: readFileSync('public/rag/extracao_docling.md', 'utf-8') };

const config: any = await AutoConfig.from_pretrained(ID, { revision: REV });
config.vision_config = config.audio_config = null;
const model: any = await AutoModel.from_pretrained(ID, { config, dtype: 'q4', revision: REV } as any);
const tok: any = await AutoTokenizer.from_pretrained(ID, { revision: REV });

const cache = new Map<string, number[]>();
async function embed(ts: string[]): Promise<number[][]> {
  const falta = [...new Set(ts.filter((t) => !cache.has(t)))];
  for (let i = 0; i < falta.length; i += 8) {
    const lote = falta.slice(i, i + 8);
    const x = await tok(lote.map((t) => PREFIXO + t), { padding: true, truncation: true, max_length: 2048 });
    const { sentence_embedding } = await model(x);
    sentence_embedding.tolist().forEach((v: number[], j: number) => cache.set(lote[j], v));
  }
  return ts.map((t) => cache.get(t)!);
}

mkdirSync(DIR, { recursive: true });
const indice: Record<string, { n: number; hash: string }> = {};
const t0 = Date.now();
const cfgs = configsDoExemplo();
for (const [i, { extracao, cfg }] of cfgs.entries()) {
  const chunks = dividir(textos[extracao], cfg);
  const ts = chunks.map((c) => c.texto);
  const vs = await embed(ts);
  const chave = chaveConfig(extracao, cfg);
  const buf = empacotar(vs);
  writeFileSync(`${DIR}/${chave}.bin`, Buffer.from(buf.buffer, buf.byteOffset, buf.byteLength));
  indice[chave] = { n: vs.length, hash: hashTextos(ts) };
  console.log(`${i + 1}/${cfgs.length} ${chave} ${vs.length} trechos · ${cache.size} textos únicos · ${Math.round((Date.now() - t0) / 1000)} s`);
}
writeFileSync(`${DIR}/indice.json`, JSON.stringify({ modelo: ID, revisao: REV, prefixo: PREFIXO, dims: 768, formato: 'float16 little-endian', configs: indice }));
console.log('ok');
