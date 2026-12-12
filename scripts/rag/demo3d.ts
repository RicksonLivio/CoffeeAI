// Lesson 5: computes src/content/ragDemo.json (the gato/cachorro sentences of the 3D chart) with EmbeddingGemma 2.
// Run from the repo root: npm run rag:demo3d (downloads the model once, ~175 MB).
import { writeFileSync } from 'node:fs';
import { AutoConfig, AutoModel, AutoTokenizer } from '@huggingface/transformers';
import { pca3, cosseno } from '../../src/lib/rag.ts';
const id='onnx-community/embeddinggemma-2-ONNX';
const config:any=await AutoConfig.from_pretrained(id); config.vision_config=config.audio_config=null;
const model:any=await AutoModel.from_pretrained(id,{config,dtype:'q4'} as any);
const tok:any=await AutoTokenizer.from_pretrained(id);
const frases=[
 ['gato','O gato dorme enrolado no sofá.'],
 ['gato','A gata ronrona quando recebe carinho.'],
 ['gato','O felino arranha o poste de brinquedo.'],
 ['cachorro','O cachorro late para o carteiro.'],
 ['cachorro','O cão abana o rabo quando o dono chega.'],
 ['cachorro','O filhote de labrador busca a bolinha.'],
 ['saude','A vacina protege cães e gatos contra a raiva.'],
 ['saude','O veterinário examinou o animal com febre.'],
 ['outro','O carro precisa trocar o óleo do motor.'],
 ['outro','A bolsa de valores fechou em alta hoje.'],
];
const x=await tok(frases.map(f=>'task: sentence similarity | query: '+f[1]),{padding:true,truncation:true});
const {sentence_embedding}=await model(x); const v:number[][]=sentence_embedding.tolist();
const {pontos,variancia}=pca3(v);
const s=Math.max(...pontos.flat().map(Math.abs));
const cos=v.map(a=>v.map(b=>Number(cosseno(a,b).toFixed(3))));
const out={modelo:id, prefixo:'task: sentence similarity | query: ', dims:v[0].length, variancia:variancia.map(x=>Number(x.toFixed(3))), frases:frases.map(([g,t],i)=>({grupo:g,texto:t,p:pontos[i].map(c=>Number((c/s).toFixed(4))),primeiros:v[i].slice(0,6).map(c=>Number(c.toFixed(4)))})), cos};
writeFileSync('src/content/ragDemo.json', JSON.stringify(out,null,1));
console.log(out.variancia, cos[0].join(' '), '\n', cos[3].join(' '));
