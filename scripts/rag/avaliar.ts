// Lesson 5: where does the answer land for each preset question, per chunking setup, with and without reranking.
// Run from the repo root: npm run rag:avaliar (downloads EmbeddingGemma 2 and the reranker once).
import { readFileSync, writeFileSync } from 'node:fs';
import { AutoConfig, AutoModel, AutoTokenizer, AutoModelForSequenceClassification } from '@huggingface/transformers';
import { dividir, buscar, PERGUNTAS, posicaoDaResposta, reordenar, truncar } from '../../src/lib/rag.ts';
const R='public/rag/';
const docs={simples:readFileSync(R+'extracao_simples.txt','utf-8'), docling:readFileSync(R+'extracao_docling.md','utf-8')};
const id='onnx-community/embeddinggemma-2-ONNX';
const config:any=await AutoConfig.from_pretrained(id); config.vision_config=config.audio_config=null;
const model:any=await AutoModel.from_pretrained(id,{config,dtype:'q4'} as any);
const tok:any=await AutoTokenizer.from_pretrained(id);
const rm:any=await AutoModelForSequenceClassification.from_pretrained('SugoLabs/mmarco-mMiniLMv2-L12-H384-v1',{dtype:'q8'} as any);
const rt:any=await AutoTokenizer.from_pretrained('SugoLabs/mmarco-mMiniLMv2-L12-H384-v1');
async function emb(texts:string[]){const out:number[][]=[];for(let i=0;i<texts.length;i+=8){const x=await tok(texts.slice(i,i+8),{padding:true,truncation:true});const {sentence_embedding}=await model(x);out.push(...sentence_embedding.tolist());}return out;}
const qv=await emb(PERGUNTAS.map(p=>'task: search result | query: '+p.texto));
const linhas:any[]=[];
const cfgs=[['simples','fixo',300,0],['simples','fixo',700,100],['simples','frases',700,0],['simples','fixo',1500,200],['docling','fixo',700,100],['docling','secoes',900,0],['docling','secoes',900,0,'ctx'],['docling','secoes',400,0]] as const;
for (const [d,e,t,o,ctx] of cfgs){
  const t0=Date.now();
  const cs=dividir(docs[d],{estrategia:e as any,tamanho:t,sobreposicao:o,contexto:ctx==='ctx'});
  const vs=await emb(cs.map(c=>'title: none | text: '+c.texto));
  const ms=Date.now()-t0;
  const row:string[]=[]; const rrow:string[]=[]; const r256:string[]=[];
  for (let i=0;i<PERGUNTAS.length;i++){
    const p=PERGUNTAS[i]; const top=buscar(qv[i],vs,10);
    const pos=posicaoDaResposta(top.map(x=>x.id),cs,p.marca); row.push(p.marca?(pos??'-')+'':'n/a');
    const t256=buscar(truncar(qv[i],256),vs.map(v=>truncar(v,256)),10); const p2=posicaoDaResposta(t256.map(x=>x.id),cs,p.marca); r256.push(p.marca?(p2??'-')+'':'n/a');
    const x=await rt(new Array(top.length).fill(p.texto),{text_pair:top.map(c=>cs[c.id].texto),padding:true,truncation:true});
    const {logits}=await rm(x); const rr=reordenar(top,logits.tolist().map((l:number[])=>l[0]));
    const pr=posicaoDaResposta(rr.map(x=>x.id),cs,p.marca); rrow.push(p.marca?(pr??'-')+'':'n/a');
  }
  linhas.push({extracao:d,estrategia:e,tamanho:t,sobreposicao:o,contexto:ctx==='ctx',trechos:cs.length,busca:row,d256:r256,rerank:rrow});
  console.log(`${d.padEnd(8)} ${e.padEnd(7)} ${String(t).padStart(4)}/${String(o).padEnd(3)} ${ctx??'   '} n=${String(cs.length).padStart(3)} ${String(ms).padStart(6)}ms | busca ${row.join(' ')} | 256d ${r256.join(' ')} | rerank ${rrow.join(' ')}`);
}
writeFileSync('src/content/ragAvaliacao.json', JSON.stringify({modelo:id, reranker:'SugoLabs/mmarco-mMiniLMv2-L12-H384-v1', perguntas:PERGUNTAS.map(p=>p.texto), linhas}, null, 1));
