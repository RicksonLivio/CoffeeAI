// Lesson 5: vectors of the preset questions (query prefix), so they work even where the browser
// cannot run the embedding model. Run from the repo root: npm run rag:perguntas
import { writeFileSync } from 'node:fs';
import { AutoConfig, AutoModel, AutoTokenizer } from '@huggingface/transformers';
import { PERGUNTAS, empacotar } from '../../src/lib/rag.ts';

const ID = 'onnx-community/embeddinggemma-2-ONNX';
const REV = 'daa72c51243991dfcaf9f9137d2c573d8f7790c0';
const config: any = await AutoConfig.from_pretrained(ID, { revision: REV });
config.vision_config = config.audio_config = null;
const model: any = await AutoModel.from_pretrained(ID, { config, dtype: 'q4', revision: REV } as any);
const tok: any = await AutoTokenizer.from_pretrained(ID, { revision: REV });
const x = await tok(PERGUNTAS.map((p) => 'task: search result | query: ' + p.texto), { padding: true, truncation: true });
const { sentence_embedding } = await model(x);
const buf = empacotar(sentence_embedding.tolist());
writeFileSync('public/rag/vetores/perguntas.bin', Buffer.from(buf.buffer, buf.byteOffset, buf.byteLength));
writeFileSync('public/rag/vetores/perguntas.json', JSON.stringify(PERGUNTAS.map((p) => p.texto)));
console.log('ok', PERGUNTAS.length);
