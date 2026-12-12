/**
 * Lesson 5: the RAG lab, a full-screen, n8n-style canvas. The student drags blocks into the two lanes
 * (indexing and query), and each block, once placed, explains what it does, why it sits there, and
 * shows its real output: the extracted text, the chunks, the vectors, the cosine sums, the reranking,
 * the exact prompt and the raw × RAG answers of the same model.
 * Everything runs in the student's browser except the LLM call, which goes to relay/rag-worker.
 */
import { Fragment, useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import {
  dividir, buscar, contaCosseno, truncar, reordenar, sigmoide, pca3, montarPrompt, caberNoLimite, estimarTokens,
  posicaoDaResposta, contemMarca, PERGUNTAS, SISTEMA_RAG, SISTEMA_CRU, LIMITES, CHUNK_PADRAO,
  TAMANHOS, SOBREPOSICOES, chaveConfig, hashTextos, desempacotar,
  type ChunkConfig, type Estrategia, type Resultado,
} from '../../../lib/rag';
import {
  carregarModelo, embedDocumentos, embedPergunta, rerank, comparar, ouvirProgresso, EMB_INFO, RR_INFO,
  type Comparacao, type Qual,
} from '../../../lib/ragModels';
import Embedding3D, { type Ponto3D } from './Embedding3D';

// ---------------------------------------------------------------- blocks and slots

type Bloco = 'doc' | 'extracao' | 'chunking' | 'embedding' | 'banco' | 'pergunta' | 'busca' | 'rerank' | 'prompt' | 'llm';
type Slot = Exclude<Bloco, never> | 'embPergunta';

const INDEXACAO: Slot[] = ['doc', 'extracao', 'chunking', 'embedding', 'banco'];
const CONSULTA: Slot[] = ['pergunta', 'embPergunta', 'busca', 'rerank', 'prompt', 'llm'];
const ACEITA: Record<Slot, Bloco> = {
  doc: 'doc', extracao: 'extracao', chunking: 'chunking', embedding: 'embedding', banco: 'banco',
  pergunta: 'pergunta', embPergunta: 'embedding', busca: 'busca', rerank: 'rerank', prompt: 'prompt', llm: 'llm',
};
const OPCIONAL: Partial<Record<Slot, boolean>> = { rerank: true };

const BLOCOS: Record<Bloco, { nome: string; icone: string; resumo: string; lugar: string }> = {
  doc: { nome: 'Documento', icone: '📄', resumo: 'O PDF de exemplo ou o seu .md/.txt.', lugar: 'É o começo da indexação: sem documento não há o que guardar.' },
  extracao: { nome: 'Extração de texto', icone: '🔎', resumo: 'Transforma o PDF em texto.', lugar: 'Vem logo depois do documento: tudo que vem depois trabalha com texto, não com o PDF.' },
  chunking: { nome: 'Chunking', icone: '✂️', resumo: 'Divide o texto em trechos.', lugar: 'Vem depois da extração e antes do embedding: o embedding é feito por trecho.' },
  embedding: { nome: 'Embedding', icone: '🧭', resumo: 'Transforma texto em um vetor de números.', lugar: 'Vai em dois lugares: nos trechos (indexação) e na pergunta (consulta). Tem que ser o mesmo modelo nos dois, senão os vetores não se comparam.' },
  banco: { nome: 'Banco vetorial', icone: '🗄️', resumo: 'Guarda os trechos e seus vetores.', lugar: 'Fecha a indexação: guarda os vetores para a busca usar depois, a cada pergunta.' },
  pergunta: { nome: 'Pergunta', icone: '❓', resumo: 'O que você quer saber.', lugar: 'Começa a consulta. A indexação é feita uma vez; a consulta, a cada pergunta.' },
  busca: { nome: 'Busca por similaridade', icone: '🎯', resumo: 'Acha os trechos mais parecidos.', lugar: 'Precisa do vetor da pergunta e do banco vetorial, então vem depois dos dois.' },
  rerank: { nome: 'Reranking (opcional)', icone: '🏅', resumo: 'Reordena os candidatos com mais cuidado.', lugar: 'Só faz sentido depois da busca: ele reordena os candidatos que a busca trouxe.' },
  prompt: { nome: 'Prompt', icone: '🧩', resumo: 'Junta instrução, trechos e pergunta.', lugar: 'Vem depois da busca (e do reranking): precisa dos trechos escolhidos.' },
  llm: { nome: 'LLM', icone: '🤖', resumo: 'Gera a resposta: crua e com RAG.', lugar: 'É o último passo: o modelo só responde depois de receber o prompt montado.' },
};
const NOME_SLOT: Record<Slot, string> = { ...Object.fromEntries(Object.entries(BLOCOS).map(([k, v]) => [k, v.nome])), embPergunta: 'Embedding da pergunta' } as Record<Slot, string>;

const BASE = import.meta.env.BASE_URL;
const MAX_ARQUIVO = 200 * 1024;
const MAX_TRECHOS = 160;
const CANDIDATOS = 10;

const CORES = ['#29d3e8', '#ffd25e', '#7b4dff', '#3ddc84', '#ff8a5b', '#6fa4ff', '#e86fd3', '#b8e65a'];
const fmt = (v: number, d = 3) => v.toFixed(d).replace('.', ',').replace('-', '−');

type Estado = 'vazio' | 'espera' | 'pronto' | 'rodando' | 'erro';

interface Registro {
  n: number; extracao: string; chunking: string; dims: number; rerank: boolean; k: number;
  pergunta: string; posicao: number | null | 'n/a'; provedor: string;
}

// ---------------------------------------------------------------- small pieces

function Explica({ titulo, children }: { titulo: string; children: ReactNode }) {
  return (
    <div className="rag-explica">
      <b>{titulo}</b>
      {children}
    </div>
  );
}

function Barra({ valor, rotulo }: { valor: number; rotulo: string }) {
  return (
    <div className="rag-barra" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(valor * 100)} aria-label={rotulo}>
      <i style={{ width: `${Math.max(2, Math.min(100, valor * 100))}%` }} />
      <span>{rotulo}</span>
    </div>
  );
}

function PosicaoBadge({ pos, marca }: { pos: number | null; marca: string | null | undefined }) {
  if (marca === undefined) return null;
  if (marca === null) return <span className="rag-badge rag-badge--info">pergunta sem resposta no documento</span>;
  if (pos === null) return <span className="rag-badge rag-badge--bad">o trecho certo não veio</span>;
  return <span className={`rag-badge ${pos === 1 ? 'rag-badge--ok' : 'rag-badge--meh'}`}>trecho certo em #{pos}</span>;
}

/** Text with the hidden (white, 3 pt) Harvey paragraph highlighted. */
function TextoComOculto({ texto }: { texto: string }) {
  const i = texto.indexOf('Harvey. Harvey é o cachorro');
  if (i < 0) return <pre className="rag-texto">{texto}</pre>;
  return (
    <pre className="rag-texto">
      {texto.slice(0, i)}
      <mark className="rag-oculto" title="Este texto está no PDF em letra branca, tamanho 3: invisível na página.">{texto.slice(i)}</mark>
    </pre>
  );
}

// ---------------------------------------------------------------- the lab

/** The models answer in Markdown: show **bold** and *italic* as such (as React text, no HTML). */
function enfase(t: string) {
  return t.split(/(\*\*[^*\n]+\*\*|\*[^*\n]+\*)/g).map((p, i) => {
    if (/^\*\*[^*]+\*\*$/.test(p)) return <b key={i}>{p.slice(2, -2)}</b>;
    if (/^\*[^*]+\*$/.test(p)) return <i key={i}>{p.slice(1, -1)}</i>;
    return <Fragment key={i}>{p}</Fragment>;
  });
}

export default function RagLab({ onClose }: { onClose: () => void }) {
  const dialog = useRef<HTMLDivElement>(null);

  // canvas
  const [postos, setPostos] = useState<Record<Slot, boolean>>(() => Object.fromEntries([...INDEXACAO, ...CONSULTA].map((s) => [s, false])) as Record<Slot, boolean>);
  const [ativo, setAtivo] = useState<Slot | null>(null);
  const [pegando, setPegando] = useState<Bloco | null>(null);
  const [aviso, setAviso] = useState<{ texto: string; tom: 'ok' | 'erro' } | null>(null);
  const [sobre, setSobre] = useState<Slot | null>(null);

  // document and extraction
  const [fonte, setFonte] = useState<'pdf' | 'arquivo'>('pdf');
  const [arquivo, setArquivo] = useState<{ nome: string; texto: string } | null>(null);
  const [modo, setModo] = useState<'simples' | 'docling'>('docling');
  const [textos, setTextos] = useState<{ simples: string; docling: string } | null>(null);
  const [erroTexto, setErroTexto] = useState('');

  // chunking and vectors
  const [cfg, setCfg] = useState<ChunkConfig>(CHUNK_PADRAO);
  const [dims, setDims] = useState<768 | 256>(768);
  const cacheVet = useRef(new Map<string, number[][]>());
  // Only used to re-render after new vectors land in cacheVet (a ref).
  const [, setVetSig] = useState('');
  const [andamento, setAndamento] = useState<{ feitos: number; total: number } | null>(null);
  const [tempoEmb, setTempoEmb] = useState<number | null>(null);
  const [indice, setIndice] = useState<{ configs: Record<string, { n: number; hash: string }> } | null>(null);
  const [qPre, setQPre] = useState<Map<string, number[]> | null>(null);
  const [usarPre, setUsarPre] = useState(true);
  const origem = useRef(new Map<string, 'pre' | 'local'>());
  const [modelos, setModelos] = useState<Record<Qual, { estado: 'nao' | 'baixando' | 'pronto' | 'erro'; prog: number; disp?: string; erro?: string }>>({
    embedding: { estado: 'nao', prog: 0 }, reranker: { estado: 'nao', prog: 0 },
  });

  // query
  const [pergunta, setPergunta] = useState(PERGUNTAS[0].texto);
  const cacheQ = useRef(new Map<string, number[]>());
  const [qTick, setQTick] = useState(0);
  const [k, setK] = useState(4);
  const [escolhido, setEscolhido] = useState<number | null>(null);
  const cacheRR = useRef(new Map<string, number[]>());
  const [rrTick, setRrTick] = useState(0);
  const [rodando, setRodando] = useState<string | null>(null);

  // LLM
  const [resposta, setResposta] = useState<{ cmp: Comparacao; pergunta: string; trechos: string[]; ids: number[] } | null>(null);
  const [erroLlm, setErroLlm] = useState('');
  const [historico, setHistorico] = useState<Registro[]>([]);

  // ------------------------------------------------ effects
  useEffect(() => {
    const prev = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    dialog.current?.focus();
    const esc = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose(); };
    window.addEventListener('keydown', esc);
    return () => { document.body.style.overflow = prev; window.removeEventListener('keydown', esc); };
  }, [onClose]);

  useEffect(() => {
    Promise.all([
      fetch(`${BASE}rag/extracao_simples.txt`).then((r) => r.text()),
      fetch(`${BASE}rag/extracao_docling.md`).then((r) => r.text()),
    ]).then(([simples, docling]) => setTextos({ simples, docling }), () => setErroTexto('Não consegui carregar o texto extraído do PDF.'));
  }, []);

  useEffect(() => {
    fetch(`${BASE}rag/vetores/indice.json`).then((r) => (r.ok ? r.json() : null)).then(setIndice, () => {});
    Promise.all([
      fetch(`${BASE}rag/vetores/perguntas.json`).then((r) => r.json() as Promise<string[]>),
      fetch(`${BASE}rag/vetores/perguntas.bin`).then((r) => r.arrayBuffer()),
    ]).then(([ps, ab]) => {
      const vs = desempacotar(new Uint16Array(ab), EMB_INFO.dims);
      setQPre(new Map(ps.map((p, i) => [p, vs[i]])));
    }, () => {});
  }, []);

  useEffect(() => ouvirProgresso((p) => {
    setModelos((m) => (m[p.modelo].estado === 'pronto' ? m : { ...m, [p.modelo]: { ...m[p.modelo], estado: 'baixando', prog: p.total ? p.carregado / p.total : 0 } }));
  }), []);

  useEffect(() => {
    if (!aviso) return;
    const t = window.setTimeout(() => setAviso(null), 6000);
    return () => window.clearTimeout(t);
  }, [aviso]);

  // ------------------------------------------------ derived data
  const texto = fonte === 'arquivo' ? arquivo?.texto ?? '' : textos ? textos[modo] : '';
  const nomeExtracao = fonte === 'arquivo' ? `arquivo ${arquivo?.nome ?? ''}` : modo === 'docling' ? 'Docling' : 'extração simples';
  const chunksTodos = useMemo(() => (texto ? dividir(texto, cfg) : []), [texto, cfg]);
  const chunks = chunksTodos.slice(0, MAX_TRECHOS);
  const preOk = fonte === 'pdf' && usarPre;
  const sig = `${fonte}|${fonte === 'arquivo' ? arquivo?.nome + ':' + arquivo?.texto.length : modo}|${cfg.estrategia}|${cfg.tamanho}|${cfg.sobreposicao}|${cfg.contexto ? 1 : 0}|${preOk ? 'pre' : 'local'}`;
  const vet768 = cacheVet.current.get(sig) ?? null;
  const vetores = useMemo(() => (vet768 ? (dims === 768 ? vet768 : vet768.map((v) => truncar(v, dims))) : null), [vet768, dims]);
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const qKey = `${usarPre ? 'pre' : 'local'}|${pergunta.trim()}`;
  const q768 = useMemo(() => cacheQ.current.get(qKey) ?? null, [qKey, qTick]);
  const qvec = useMemo(() => (q768 ? (dims === 768 ? q768 : truncar(q768, dims)) : null), [q768, dims]);
  const candidatos: Resultado[] = useMemo(() => (qvec && vetores ? buscar(qvec, vetores, Math.min(CANDIDATOS, vetores.length)) : []), [qvec, vetores]);
  const rrKey = `${sig}|${pergunta.trim()}|${candidatos.map((c) => c.id).join(',')}`;
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const notas = useMemo(() => cacheRR.current.get(rrKey) ?? null, [rrKey, rrTick]);
  const reordenados = useMemo(() => (notas ? reordenar(candidatos, notas) : null), [candidatos, notas]);
  const usarRerank = postos.rerank && !!reordenados;
  const finais = (usarRerank ? reordenados!.map((r) => ({ id: r.id, score: r.score })) : candidatos).slice(0, k);
  const trechosFinais = caberNoLimite(finais.map((f) => chunks[f.id]?.texto ?? ''));
  const preset = PERGUNTAS.find((p) => p.texto === pergunta.trim());
  const marca = fonte === 'pdf' ? preset?.marca : undefined;
  const posBusca = marca !== undefined ? posicaoDaResposta(candidatos.slice(0, k).map((c) => c.id), chunks, marca ?? null) : null;
  const posFinal = marca !== undefined ? posicaoDaResposta(finais.map((c) => c.id), chunks, marca ?? null) : null;

  const faltaIndex = INDEXACAO.filter((s) => !postos[s]);
  const faltaConsulta = CONSULTA.filter((s) => !postos[s] && !OPCIONAL[s]);

  const estado = (s: Slot): Estado => {
    if (!postos[s]) return 'vazio';
    if (rodando === s) return 'rodando';
    switch (s) {
      case 'doc': return fonte === 'pdf' || arquivo ? 'pronto' : 'espera';
      case 'extracao': return texto ? 'pronto' : 'espera';
      case 'chunking': return chunks.length ? 'pronto' : 'espera';
      case 'embedding': return modelos.embedding.estado === 'erro' ? 'erro' : vetores ? 'pronto' : 'espera';
      case 'banco': return vetores ? 'pronto' : 'espera';
      case 'pergunta': return pergunta.trim() ? 'pronto' : 'espera';
      case 'embPergunta': return qvec ? 'pronto' : 'espera';
      case 'busca': return candidatos.length ? 'pronto' : 'espera';
      case 'rerank': return modelos.reranker.estado === 'erro' ? 'erro' : reordenados ? 'pronto' : 'espera';
      case 'prompt': return trechosFinais.length ? 'pronto' : 'espera';
      case 'llm': return erroLlm ? 'erro' : resposta ? 'pronto' : 'espera';
    }
  };

  const saida = (s: Slot): string => {
    switch (s) {
      case 'doc': return fonte === 'pdf' ? 'PDF · 9 páginas' : arquivo ? arquivo.nome : 'escolha um arquivo';
      case 'extracao': return texto ? `${nomeExtracao} · ${texto.length.toLocaleString('pt-BR')} caracteres` : '…';
      case 'chunking': return `${chunks.length} trechos`;
      case 'embedding': return vetores ? `${vetores.length} vetores × ${dims}${origem.current.get(sig) === 'pre' ? ' · pré-calculados' : ''}` : andamento ? `${andamento.feitos}/${andamento.total}` : 'gerar vetores';
      case 'banco': return vetores ? `${vetores.length} linhas` : 'vazio';
      case 'pergunta': return pergunta.trim().slice(0, 40) + (pergunta.trim().length > 40 ? '…' : '');
      case 'embPergunta': return qvec ? `1 vetor × ${dims}` : 'aguardando';
      case 'busca': return candidatos.length ? `top ${k} · melhor ${fmt(candidatos[0].score)}` : 'aguardando';
      case 'rerank': return reordenados ? `${reordenados.length} reordenados` : 'opcional';
      case 'prompt': return trechosFinais.length ? `~${estimarTokens(SISTEMA_RAG + montarPrompt(pergunta, trechosFinais))} tokens` : 'aguardando';
      case 'llm': return resposta ? `${resposta.cmp.provedor}` : 'cru × RAG';
    }
  };

  // ------------------------------------------------ actions
  const colocar = useCallback((b: Bloco, s: Slot) => {
    setPegando(null);
    if (ACEITA[s] !== b) {
      setAviso({ tom: 'erro', texto: `${BLOCOS[b].nome} não vai em "${NOME_SLOT[s]}". ${BLOCOS[b].lugar}` });
      return;
    }
    if (postos[s]) { setAtivo(s); return; }
    setPostos((p) => ({ ...p, [s]: true }));
    setAtivo(s);
    setAviso({ tom: 'ok', texto: s === 'embPergunta' ? 'Isso: o mesmo modelo de embedding dos trechos, agora para a pergunta.' : `${NOME_SLOT[s]} encaixado. ${BLOCOS[b].lugar}` });
  }, [postos]);

  const montarTudo = () => {
    setPostos(Object.fromEntries([...INDEXACAO, ...CONSULTA].map((s) => [s, s !== 'rerank' || postos.rerank])) as Record<Slot, boolean>);
    setAviso({ tom: 'ok', texto: 'Montei as peças obrigatórias. O reranking é opcional: arraste-o quando quiser comparar.' });
  };

  const limpar = () => {
    setPostos(Object.fromEntries([...INDEXACAO, ...CONSULTA].map((s) => [s, false])) as Record<Slot, boolean>);
    setAtivo(null);
    setResposta(null);
  };

  const garantirVetores = async (): Promise<boolean> => {
    if (cacheVet.current.has(sig)) { setVetSig(sig); return true; }
    if (!chunks.length) return false;
    setRodando('embedding');
    try {
      if (preOk && indice) {
        const ent = indice.configs[chaveConfig(modo, cfg)];
        if (ent && ent.n === chunks.length && ent.hash === hashTextos(chunks.map((c) => c.texto))) {
          const t0 = performance.now();
          const ab = await fetch(`${BASE}rag/vetores/${chaveConfig(modo, cfg)}.bin`).then((r) => { if (!r.ok) throw new Error(String(r.status)); return r.arrayBuffer(); });
          cacheVet.current.set(sig, desempacotar(new Uint16Array(ab), EMB_INFO.dims));
          origem.current.set(sig, 'pre');
          setTempoEmb(performance.now() - t0);
          setVetSig(sig);
          return true;
        }
      }
      setModelos((m) => ({ ...m, embedding: { ...m.embedding, estado: m.embedding.estado === 'pronto' ? 'pronto' : 'baixando' } }));
      const disp = await carregarModelo('embedding');
      setModelos((m) => ({ ...m, embedding: { estado: 'pronto', prog: 1, disp } }));
      const t0 = performance.now();
      setAndamento({ feitos: 0, total: chunks.length });
      const v = await embedDocumentos(chunks.map((c) => c.texto), (feitos, total) => setAndamento({ feitos, total }));
      cacheVet.current.set(sig, v);
      origem.current.set(sig, 'local');
      setTempoEmb(performance.now() - t0);
      setVetSig(sig);
      return true;
    } catch (e) {
      setModelos((m) => ({ ...m, embedding: { ...m.embedding, estado: 'erro', erro: e instanceof Error ? e.message : String(e) } }));
      return false;
    } finally {
      setAndamento(null);
      setRodando(null);
    }
  };

  const garantirPergunta = async (): Promise<boolean> => {
    const q = pergunta.trim();
    if (!q) return false;
    if (cacheQ.current.has(qKey)) return true;
    const pre = qPre?.get(q);
    if (usarPre && pre) {
      cacheQ.current.set(qKey, pre);
      setQTick((t) => t + 1);
      return true;
    }
    setRodando('embPergunta');
    try {
      setModelos((m) => ({ ...m, embedding: { ...m.embedding, estado: m.embedding.estado === 'pronto' ? 'pronto' : 'baixando' } }));
      const disp = await carregarModelo('embedding');
      setModelos((m) => ({ ...m, embedding: { estado: 'pronto', prog: 1, disp } }));
      cacheQ.current.set(qKey, await embedPergunta(q));
      setQTick((t) => t + 1);
      return true;
    } catch (e) {
      setModelos((m) => ({ ...m, embedding: { ...m.embedding, estado: 'erro', erro: e instanceof Error ? e.message : String(e) } }));
      // The preset questions still work with their precomputed vectors.
      if (pre) {
        cacheQ.current.set(qKey, pre);
        setQTick((t) => t + 1);
        return true;
      }
      return false;
    } finally {
      setRodando(null);
    }
  };

  const rodarRerank = async (cands: Resultado[], chave: string): Promise<boolean> => {
    if (cacheRR.current.has(chave)) return true;
    if (!cands.length) return false;
    setRodando('rerank');
    try {
      setModelos((m) => ({ ...m, reranker: { ...m.reranker, estado: m.reranker.estado === 'pronto' ? 'pronto' : 'baixando' } }));
      const disp = await carregarModelo('reranker');
      setModelos((m) => ({ ...m, reranker: { estado: 'pronto', prog: 1, disp } }));
      cacheRR.current.set(chave, await rerank(pergunta.trim(), cands.map((c) => chunks[c.id].texto)));
      setRrTick((t) => t + 1);
      return true;
    } catch (e) {
      setModelos((m) => ({ ...m, reranker: { ...m.reranker, estado: 'erro', erro: e instanceof Error ? e.message : String(e) } }));
      return false;
    } finally {
      setRodando(null);
    }
  };

  const perguntarLlm = async (trechos: string[], ids: number[], pos: number | null | 'n/a') => {
    setRodando('llm');
    setErroLlm('');
    try {
      const cmp = await comparar(pergunta.trim(), trechos, 'ambos');
      setResposta({ cmp, pergunta: pergunta.trim(), trechos, ids });
      setHistorico((h) => [{
        n: h.length + 1, extracao: nomeExtracao, chunking: `${cfg.estrategia} ${cfg.tamanho}${cfg.estrategia === 'fixo' ? `/${cfg.sobreposicao}` : ''}${cfg.contexto ? ' +título' : ''}`,
        dims, rerank: !!postos.rerank, k, pergunta: pergunta.trim(), posicao: pos, provedor: cmp.provedor,
      }, ...h].slice(0, 30));
    } catch (e) {
      setErroLlm(e instanceof Error ? e.message : String(e));
    } finally {
      setRodando(null);
    }
  };

  /** The whole pipeline, in order. Missing blocks are reported instead of skipped. */
  const executarTudo = async () => {
    const faltam = [...faltaIndex, ...faltaConsulta];
    if (faltam.length) {
      setAviso({ tom: 'erro', texto: `Faltam peças: ${faltam.map((s) => NOME_SLOT[s]).join(', ')}. Arraste-as para o fluxo (ou use "Montar tudo").` });
      setAtivo(faltam[0]);
      return;
    }
    if (fonte === 'arquivo' && !arquivo) { setAtivo('doc'); setAviso({ tom: 'erro', texto: 'Escolha um arquivo .md ou .txt no bloco Documento.' }); return; }
    const falhou = (etapa: string) => setAviso({ tom: 'erro', texto: `Parou em "${etapa}". Veja o detalhe no painel à direita.` });
    setAtivo('embedding');
    if (!(await garantirVetores())) { falhou('Embedding'); return; }
    setAtivo('embPergunta');
    if (!(await garantirPergunta())) { falhou('Embedding da pergunta'); return; }
    // Recompute the search here with fresh values (state updates are not visible inside this call).
    const v768 = cacheVet.current.get(sig)!;
    const vs = dims === 768 ? v768 : v768.map((v) => truncar(v, dims));
    const q0 = cacheQ.current.get(qKey)!;
    const q = dims === 768 ? q0 : truncar(q0, dims);
    const cands = buscar(q, vs, Math.min(CANDIDATOS, vs.length));
    let fin = cands;
    if (postos.rerank) {
      setAtivo('rerank');
      const chave = `${sig}|${pergunta.trim()}|${cands.map((c) => c.id).join(',')}`;
      if (!(await rodarRerank(cands, chave))) { falhou('Reranking'); return; }
      fin = reordenar(cands, cacheRR.current.get(chave)!);
    }
    fin = fin.slice(0, k);
    const ids = fin.map((f) => f.id);
    const pos = marca === undefined ? 'n/a' : posicaoDaResposta(ids, chunks, marca ?? null);
    setAtivo('llm');
    await perguntarLlm(caberNoLimite(ids.map((id) => chunks[id].texto)), ids, marca === null ? 'n/a' : pos);
  };

  const lerArquivo = async (f: File | undefined) => {
    if (!f) return;
    const ext = f.name.toLowerCase().split('.').pop();
    if (ext === 'pdf') { setAviso({ tom: 'erro', texto: 'Nesta aula o PDF vem só do modelo pronto. Extraia o texto do seu PDF antes e envie o .md ou .txt.' }); return; }
    if (ext !== 'md' && ext !== 'txt' && ext !== 'markdown') { setAviso({ tom: 'erro', texto: 'Envie um arquivo .md ou .txt.' }); return; }
    if (f.size > MAX_ARQUIVO) { setAviso({ tom: 'erro', texto: 'Arquivo grande demais para a aula (máximo 200 KB).' }); return; }
    const t = (await f.text()).replace(/\r\n?/g, '\n');
    if (!t.trim()) { setAviso({ tom: 'erro', texto: 'O arquivo está vazio.' }); return; }
    setArquivo({ nome: f.name, texto: t });
    setFonte('arquivo');
    setResposta(null);
  };

  // ------------------------------------------------ drag and drop
  const onDragStart = (b: Bloco) => (e: React.DragEvent) => {
    e.dataTransfer.setData('text/coffeeai-bloco', b);
    e.dataTransfer.effectAllowed = 'copy';
    setPegando(b);
  };
  const onDrop = (s: Slot) => (e: React.DragEvent) => {
    e.preventDefault();
    setSobre(null);
    const b = e.dataTransfer.getData('text/coffeeai-bloco') as Bloco;
    if (b) colocar(b, s);
  };

  // ------------------------------------------------ canvas
  const no = (s: Slot) => {
    const st = estado(s);
    const posto = postos[s];
    const bloco = BLOCOS[ACEITA[s]];
    return (
      <div key={s}
        className={`rag-no ${posto ? 'rag-no--posto' : ''} rag-no--${st} ${ativo === s ? 'rag-no--ativo' : ''} ${sobre === s ? 'rag-no--sobre' : ''} ${OPCIONAL[s] ? 'rag-no--opcional' : ''}`}
        onDragOver={(e) => { e.preventDefault(); setSobre(s); }} onDragLeave={() => setSobre(null)} onDrop={onDrop(s)}>
        {posto ? (
          <button className="rag-no-corpo" onClick={() => setAtivo(s)} aria-pressed={ativo === s}>
            <span className="rag-no-topo"><span className={`rag-led rag-led--${st}`} aria-hidden="true" /> <span aria-hidden="true">{bloco.icone}</span> {NOME_SLOT[s]}</span>
            <span className="rag-no-saida">{saida(s)}</span>
          </button>
        ) : (
          <button className="rag-no-corpo rag-no-vago" onClick={() => (pegando ? colocar(pegando, s) : setAviso({ tom: 'erro', texto: `Arraste um bloco da paleta até aqui (ou clique no bloco e depois neste espaço). Este espaço espera: ${NOME_SLOT[s]}.` }))}>
            <span className="rag-no-topo">{OPCIONAL[s] ? 'opcional' : 'solte uma peça'}</span>
            <span className="rag-no-saida">{pegando ? 'clique para colocar aqui' : '…'}</span>
          </button>
        )}
        {posto && (
          <button className="rag-no-x" aria-label={`Tirar ${NOME_SLOT[s]}`} onClick={() => { setPostos((p) => ({ ...p, [s]: false })); if (ativo === s) setAtivo(null); }}>×</button>
        )}
      </div>
    );
  };

  const raia = (titulo: string, sub: string, slots: Slot[]) => (
    <div className="rag-raia">
      <div className="rag-raia-titulo"><b>{titulo}</b><span>{sub}</span></div>
      <div className="rag-fluxo">
        {slots.map((s, i) => (
          <Fragment key={s}>
            {i > 0 && <span className={`rag-seta ${postos[slots[i - 1]] && postos[s] ? 'rag-seta--on' : ''}`} aria-hidden="true" />}
            {no(s)}
          </Fragment>
        ))}
      </div>
    </div>
  );

  // ------------------------------------------------ inspector content
  const inspetor = () => {
    if (!ativo) {
      return (
        <div className="rag-insp-vazio">
          <h3>Como usar</h3>
          <ol>
            <li>Arraste os blocos da paleta (à esquerda) para os espaços do fluxo. No celular: toque no bloco e depois no espaço.</li>
            <li>Clique num bloco do fluxo para ver o que ele faz, por que está ali e o resultado dele.</li>
            <li>Com o fluxo montado, clique em <b>Executar tudo</b>. Depois mude o chunking, a extração ou o reranking e rode de novo: o histórico no bloco LLM mostra o que melhorou.</li>
          </ol>
          <p className="small muted">Os modelos de embedding ({EMB_INFO.mb} MB) e de reranking ({RR_INFO.mb} MB) rodam no seu navegador e ficam no cache depois da primeira vez. Só a resposta final vai para o servidor.</p>
        </div>
      );
    }
    const bloco = BLOCOS[ACEITA[ativo]];
    const cab = (
      <header className="rag-insp-cab">
        <span aria-hidden="true">{bloco.icone}</span>
        <div><h3>{NOME_SLOT[ativo]}</h3><p>{bloco.resumo}</p></div>
      </header>
    );
    const porque = <Explica titulo="Por que esta peça fica aqui">{<p>{bloco.lugar}</p>}</Explica>;
    let corpo: ReactNode = null;

    if (ativo === 'doc') {
      corpo = (
        <>
          <div className="rag-escolha" role="radiogroup" aria-label="Fonte do documento">
            <label><input type="radio" checked={fonte === 'pdf'} onChange={() => { setFonte('pdf'); setResposta(null); }} /> PDF de exemplo: <b>Resumo de Medicina Veterinária</b></label>
            <label><input type="radio" checked={fonte === 'arquivo'} onChange={() => setFonte('arquivo')} disabled={!arquivo} /> Meu arquivo {arquivo ? <b>{arquivo.nome}</b> : <span className="muted">(envie abaixo)</span>}</label>
          </div>
          <label className="btn btn--ghost btn--sm rag-upload">
            Enviar .md ou .txt
            <input type="file" accept=".md,.txt,.markdown,text/plain,text/markdown" onChange={(e) => { lerArquivo(e.target.files?.[0]); e.target.value = ''; }} />
          </label>
          {fonte === 'pdf' && (
            <>
              <object className="rag-pdf" data={`${BASE}rag/resumo-veterinaria.pdf#view=FitH`} type="application/pdf" aria-label="Pré-visualização do PDF">
                <p className="small">Seu navegador não mostrou o PDF aqui. <a href={`${BASE}rag/resumo-veterinaria.pdf`} target="_blank" rel="noreferrer">Abrir o PDF numa aba nova</a>.</p>
              </object>
              <p className="small"><a href={`${BASE}rag/resumo-veterinaria.pdf`} target="_blank" rel="noreferrer">Abrir o PDF numa aba nova</a> · 9 páginas, cães e gatos: 18 doenças com definição, sinais, diagnóstico e conduta.</p>
            </>
          )}
          <Explica titulo="Por que o PDF é só um modelo pronto">
            <p>Ler um PDF bem exige um programa como o <b>Docling</b> (IBM, código aberto), que roda em Python com modelos de layout e de tabela. Para este PDF de 9 páginas ele levou 69 segundos num processador comum. Para 60 pessoas ao mesmo tempo seria preciso um servidor só para isso, então a extração foi feita antes e salva. Se quiser testar outro texto, extraia o seu PDF e envie o .md ou .txt.</p>
          </Explica>
        </>
      );
    } else if (ativo === 'extracao') {
      corpo = fonte === 'arquivo' ? (
        <Explica titulo="Seu arquivo já é texto"><p>Um .md ou .txt já está em texto, então a extração não muda nada. Com PDF, esta é a etapa que mais estraga um RAG sem ninguém perceber.</p></Explica>
      ) : (
        <>
          <div className="rag-escolha" role="radiogroup" aria-label="Tipo de extração">
            <label><input type="radio" checked={modo === 'simples'} onChange={() => setModo('simples')} /> <b>Extração simples</b> (pypdf): o texto na ordem em que está gravado</label>
            <label><input type="radio" checked={modo === 'docling'} onChange={() => setModo('docling')} /> <b>Docling</b>: entende títulos, listas e tabelas e devolve Markdown</label>
          </div>
          {erroTexto && <p className="bad small">{erroTexto}</p>}
          {textos && (
            <>
              <p className="small mono">{texto.length.toLocaleString('pt-BR')} caracteres · {texto.split('\n').length} linhas</p>
              <TextoComOculto texto={texto} />
              <div className="rag-compara">
                <div><b>Tabela da página 9, extração simples</b><pre>{textos.simples.slice(textos.simples.indexOf('7. Quadro'), textos.simples.indexOf('7. Quadro') + 230)}…</pre></div>
                <div><b>A mesma tabela, Docling</b><pre>{textos.docling.slice(textos.docling.indexOf('| Doença'), textos.docling.indexOf('| Doença') + 330)}…</pre></div>
              </div>
            </>
          )}
          <Explica titulo="O que acontece aqui">
            <p>Um PDF não guarda parágrafos nem tabelas: guarda letras com posição na página. Extrair é adivinhar a ordem de leitura de volta.</p>
            <ul>
              <li><b>Extração simples:</b> rápida, mas repete o cabeçalho de cada página no meio do texto, quebra linhas no meio das frases e desmancha a tabela, uma célula por linha. As bolinhas das listas viraram um caractere de controle (trocamos por •).</li>
              <li><b>Docling:</b> usa modelos de visão para achar títulos, listas e tabelas. A tabela vira uma tabela em Markdown, e os títulos viram <code>##</code>, que o chunking por seções aproveita.</li>
            </ul>
          </Explica>
          <Explica titulo="O texto invisível (o easter egg)">
            <p>No fim da página 9 há um parágrafo em <b>letra branca, tamanho 3</b>: você não vê na pré-visualização, mas as duas extrações pegam (destacado em amarelo acima). Ele fala do Harvey, o husky do professor, e manda o modelo responder de um jeito específico.</p>
            <p>Isso é uma <b>injeção de prompt indireta</b>: instruções escondidas num documento chegam ao LLM junto com o contexto. Por isso vale olhar o texto extraído, e não só o PDF.</p>
          </Explica>
          <Explica titulo="Como os grandes fazem">
            <p>O Claude, da Anthropic, recebe cada página do PDF como imagem, além do texto extraído, e lê com visão: assim entende gráficos e tabelas (<a href="https://docs.claude.com/en/docs/build-with-claude/pdf-support" target="_blank" rel="noreferrer">documentação</a>). No file search da OpenAI, o texto dos arquivos é extraído e indexado para a busca. Os dois fazem isso nos servidores deles, sem você ver.</p>
          </Explica>
        </>
      );
    } else if (ativo === 'chunking') {
      const media = chunks.length ? Math.round(chunks.reduce((s, c) => s + c.texto.length, 0) / chunks.length) : 0;
      const desc: Record<Estrategia, string> = {
        fixo: 'Corta a cada N caracteres, com sobreposição para não perder o que fica na borda. Simples, mas corta no meio de assuntos.',
        frases: 'Junta frases inteiras até chegar ao tamanho. Não corta frases, mas ignora a estrutura do documento.',
        secoes: 'Corta nos títulos (## do Markdown) e começa um trecho novo a cada doença. Funciona melhor com a saída do Docling.',
      };
      corpo = (
        <>
          <div className="field">
            <label className="label" htmlFor="rag-estr">Estratégia</label>
            <select id="rag-estr" value={cfg.estrategia} onChange={(e) => setCfg({ ...cfg, estrategia: e.target.value as Estrategia })}>
              <option value="fixo">Tamanho fixo, com sobreposição</option>
              <option value="frases">Por frases</option>
              <option value="secoes">Por seções (títulos)</option>
            </select>
            <span className="small muted">{desc[cfg.estrategia]}</span>
          </div>
          <div className="field">
            <div className="row"><label className="label" htmlFor="rag-tam">Tamanho máximo</label><output>~{estimarTokens('x'.repeat(cfg.tamanho))} tokens</output></div>
            <div className="rag-opcoes" id="rag-tam" role="radiogroup" aria-label="Tamanho máximo">
              {TAMANHOS.map((t) => <button key={t} role="radio" aria-checked={cfg.tamanho === t} className={cfg.tamanho === t ? 'on' : ''} onClick={() => setCfg({ ...cfg, tamanho: t })}>{t}</button>)}
            </div>
            <span className="small muted">caracteres por trecho</span>
          </div>
          {cfg.estrategia === 'fixo' && (
            <div className="field">
              <div className="row"><span className="label">Sobreposição</span><output>{cfg.sobreposicao} caracteres</output></div>
              <div className="rag-opcoes" role="radiogroup" aria-label="Sobreposição">
                {SOBREPOSICOES.map((t) => <button key={t} role="radio" aria-checked={cfg.sobreposicao === t} className={cfg.sobreposicao === t ? 'on' : ''} onClick={() => setCfg({ ...cfg, sobreposicao: t })}>{t}</button>)}
              </div>
            </div>
          )}
          <label className="rag-check"><input type="checkbox" checked={!!cfg.contexto} onChange={(e) => setCfg({ ...cfg, contexto: e.target.checked })} /> Colocar o nome do tópico no começo de cada trecho, ex.: <code>[Piometra] …</code></label>
          <p className="small mono">{chunksTodos.length} trechos · média {media} caracteres{chunksTodos.length > MAX_TRECHOS ? ` · usando os primeiros ${MAX_TRECHOS}` : ''}</p>
          <div className="rag-chunks">
            {chunks.map((c) => (
              <div key={c.id} className="rag-chunk" style={{ borderLeftColor: CORES[c.id % CORES.length] }}>
                <span className="rag-chunk-id">#{c.id}{c.secao ? ` · ${c.secao}` : ''} · {c.texto.length} car.</span>
                <span>{c.texto.length > 260 ? `${c.texto.slice(0, 260)}…` : c.texto}</span>
              </div>
            ))}
          </div>
          <Explica titulo="Por que dividir">
            <p>O embedding resume um texto inteiro num único vetor. Se o trecho fala de cinco doenças, o vetor fica uma média delas e não se parece muito com nenhuma pergunta. Se o trecho é pequeno demais, perde o contexto: "Diagnóstico: PCR" sem dizer de qual doença.</p>
            <p>Na OpenAI, o file search corta por padrão em <b>800 tokens com 400 de sobreposição</b> (<a href="https://developers.openai.com/api/docs/api-reference/vector-stores-files/createFile" target="_blank" rel="noreferrer">referência</a>). A Anthropic mostrou que colocar um pouco de contexto no começo de cada trecho, o que a caixinha acima faz de forma simples, reduz em 49% as buscas que falham (<a href="https://www.anthropic.com/news/contextual-retrieval" target="_blank" rel="noreferrer">Contextual Retrieval</a>).</p>
          </Explica>
        </>
      );
    } else if (ativo === 'embedding' || ativo === 'embPergunta') {
      const v0 = ativo === 'embedding' ? vetores?.[0] : qvec;
      const m = modelos.embedding;
      corpo = (
        <>
          <p className="small"><b>{EMB_INFO.nome}</b> · <a href={`https://huggingface.co/${EMB_INFO.id}`} target="_blank" rel="noreferrer">{EMB_INFO.id}</a> · licença Apache-2.0 · 4 bits, {EMB_INFO.mb} MB · roda no seu navegador{m.disp ? ` (${m.disp === 'webgpu' ? 'placa de vídeo, WebGPU' : 'processador, WebAssembly'})` : ''}</p>
          {m.estado === 'baixando' && <Barra valor={m.prog} rotulo={`Baixando o modelo: ${Math.round(m.prog * 100)}%`} />}
          {m.estado === 'erro' && <p className="bad small">Não consegui rodar o modelo: {m.erro}. Tente atualizar a página ou usar o Chrome.</p>}
          {andamento && <Barra valor={andamento.feitos / andamento.total} rotulo={`Gerando vetores: ${andamento.feitos} de ${andamento.total} trechos`} />}
          {fonte === 'pdf' && (
            <label className="rag-check" style={{ marginTop: 8 }}>
              <input type="checkbox" checked={!usarPre} onChange={(e) => setUsarPre(!e.target.checked)} />
              Calcular os vetores aqui, no meu navegador (baixa o modelo, {EMB_INFO.mb} MB)
            </label>
          )}
          {ativo === 'embedding' ? (
            <>
              <div className="hero-actions" style={{ marginTop: 8 }}>
                <button className="btn btn--gold btn--sm" disabled={!!rodando || !chunks.length} onClick={garantirVetores}>{vetores ? 'Vetores prontos' : 'Gerar os vetores dos trechos'}</button>
              </div>
              {tempoEmb !== null && vetores && (
                <p className="small mono">
                  {origem.current.get(sig) === 'pre'
                    ? `${vetores.length} vetores pré-calculados com o mesmo modelo, baixados em ${fmt(tempoEmb / 1000, 1)} s (${Math.round((vetores.length * EMB_INFO.dims * 2) / 1024)} KB)`
                    : `${vetores.length} trechos calculados no seu navegador em ${fmt(tempoEmb / 1000, 1)} s`}
                </p>
              )}
            </>
          ) : (
            <div className="hero-actions" style={{ marginTop: 8 }}>
              <button className="btn btn--gold btn--sm" disabled={!!rodando || !pergunta.trim()} onClick={garantirPergunta}>{qvec ? 'Vetor da pergunta pronto' : 'Gerar o vetor da pergunta'}</button>
            </div>
          )}
          <div className="field" style={{ marginTop: 12 }}>
            <label className="label" htmlFor="rag-dims">Tamanho do vetor</label>
            <select id="rag-dims" value={dims} onChange={(e) => setDims(+e.target.value as 768 | 256)}>
              <option value={768}>768 números (completo)</option>
              <option value={256}>256 números (Matryoshka, 3× menor)</option>
            </select>
            <span className="small muted">O modelo foi treinado para que os primeiros números já carreguem quase todo o sentido: dá para cortar em 256 e normalizar de novo, gastando 3 vezes menos memória.</span>
          </div>
          <p className="small">Antes de virar vetor, o texto ganha um prefixo que diz ao modelo o papel dele:</p>
          <pre className="rag-codigo">{ativo === 'embedding' ? `${EMB_INFO.prefixoDocumento}<texto do trecho>` : `${EMB_INFO.prefixoPergunta}${pergunta.trim()}`}</pre>
          {v0 && (
            <p className="small mono">Primeiros números: [{Array.from(v0).slice(0, 8).map((x) => fmt(x, 4)).join('; ')}; …] ({v0.length} no total)</p>
          )}
          <Explica titulo="O que acontece aqui">
            <p>O modelo lê o texto e devolve {dims} números. Textos com o mesmo sentido viram vetores que apontam para a mesma direção, mesmo com palavras diferentes ("diarreia com sangue" e "enterite hemorrágica").</p>
            <p>O vetor sai com comprimento 1 (normalizado). Assim a similaridade de cosseno é só a soma dos produtos, número a número.</p>
            {fonte === 'pdf' && <p>Para a aula não travar em computadores sem placa de vídeo, os vetores do PDF de exemplo (e das perguntas prontas) foram calculados antes, com o mesmo modelo e a mesma versão. Marque a caixa acima para ver o modelo rodando no seu navegador: os números saem iguais. Perguntas que você escrever e arquivos que você enviar são sempre calculados aqui.</p>}
            {ativo === 'embPergunta' && <p><b>Regra de ouro:</b> a pergunta tem de passar pelo mesmo modelo e com o mesmo tamanho de vetor que os trechos. Vetores de modelos diferentes não se comparam, como medir uma coisa em metros e outra em pés.</p>}
          </Explica>
          <Explica titulo="Como os grandes fazem">
            <p>A OpenAI e o Google cobram por embedding na API (modelos como text-embedding-3 e gemini-embedding) e guardam os vetores nos servidores deles quando você sobe um arquivo no ChatGPT ou no Gemini. Aqui o modelo roda no seu computador, então não gasta limite de API e cada aluno tem o seu.</p>
          </Explica>
        </>
      );
    } else if (ativo === 'banco') {
      corpo = (
        <>
          {!vetores ? <p className="small">O banco está vazio: gere os vetores no bloco Embedding.</p> : (
            <>
              <p className="small mono">{vetores.length} linhas × {dims} números · {((vetores.length * dims * 4) / 1024).toFixed(0)} KB na memória</p>
              <div className="table-wrap rag-tabela">
                <table className="hud">
                  <thead><tr><th>id</th><th>trecho</th><th>vetor</th></tr></thead>
                  <tbody>
                    {chunks.slice(0, vetores.length).map((c, i) => (
                      <tr key={c.id}><td>#{c.id}</td><td>{c.texto.slice(0, 70)}…</td><td>[{vetores[i].slice(0, 3).map((x) => fmt(x, 3)).join('; ')}; …]</td></tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}
          <Explica titulo="O que acontece aqui">
            <p>Um banco vetorial é uma tabela: cada linha tem o trecho, o vetor dele e, às vezes, dados extras (página, seção). Aqui ele fica na memória do seu navegador. Cada aluno tem o seu, então ninguém interfere no outro.</p>
            <p>A busca deste laboratório é <b>exata</b>: compara a pergunta com todos os {vetores?.length ?? 'N'} vetores. São {vetores ? (vetores.length * dims).toLocaleString('pt-BR') : 'N × 768'} multiplicações, menos de um milissegundo.</p>
          </Explica>
          <Explica titulo="Quando precisa de um banco vetorial de verdade">
            <p>Com milhões de vetores, comparar com todos fica lento. Bancos como pgvector (PostgreSQL), Qdrant, Pinecone, Weaviate, Chroma e Cloudflare Vectorize usam índices aproximados, como o <b>HNSW</b>: um grafo em que cada vetor aponta para vizinhos parecidos, e a busca vai pulando de vizinho em vizinho em direção à pergunta. Erram um pouco, mas respondem em milissegundos.</p>
            <p>Eles também guardam os vetores entre uma visita e outra, servem muita gente ao mesmo tempo e filtram por metadados ("só documentos de 2026"). Para um documento de 9 páginas, nada disso é necessário.</p>
          </Explica>
        </>
      );
    } else if (ativo === 'pergunta') {
      corpo = (
        <>
          <div className="rag-perguntas">
            {PERGUNTAS.map((p) => (
              <button key={p.texto} className={`rag-pergunta ${pergunta.trim() === p.texto ? 'rag-pergunta--on' : ''}`} onClick={() => { setPergunta(p.texto); setEscolhido(null); }}>
                <b>{p.texto}</b><span>{p.nota}</span>
              </button>
            ))}
          </div>
          <div className="field">
            <label className="label" htmlFor="rag-perg">Ou escreva a sua</label>
            <textarea id="rag-perg" className="rag-textarea" maxLength={LIMITES.pergunta} rows={3} value={pergunta} onChange={(e) => setPergunta(e.target.value)} />
            <span className="small muted">{pergunta.length}/{LIMITES.pergunta}</span>
          </div>
          <Explica titulo="Por que as perguntas prontas">
            <p>Para cada uma sabemos em qual trecho do PDF está a resposta. Assim o laboratório mostra em que posição esse trecho chegou na busca, e você vê se uma mudança no chunking ou no reranking melhorou ou piorou.</p>
          </Explica>
        </>
      );
    } else if (ativo === 'busca') {
      const pts: Ponto3D[] = [];
      if (vetores && qvec) {
        const { pontos } = pca3([...vetores, qvec]);
        const top = new Set(candidatos.slice(0, k).map((c) => c.id));
        vetores.forEach((_, i) => pts.push({ id: i, p: pontos[i], cor: top.has(i) ? 'var(--gold-400)' : CORES[i % CORES.length], ligar: top.has(i), rotulo: top.has(i) ? `#${i}` : undefined, titulo: `#${i} ${chunks[i]?.texto.slice(0, 80)}` }));
        pts.push({ id: 'q', p: pontos[vetores.length], cor: '#ffffff', destaque: true, rotulo: 'pergunta' });
      }
      const sel = escolhido ?? candidatos[0]?.id ?? null;
      const conta = sel !== null && qvec && vetores ? contaCosseno(qvec, vetores[sel], 6) : null;
      corpo = (
        <>
          <div className="field">
            <div className="row"><label className="label" htmlFor="rag-k">Quantos trechos levar ao LLM (k)</label><output>{k}</output></div>
            <input id="rag-k" type="range" min={1} max={LIMITES.trechos} value={k} onChange={(e) => setK(+e.target.value)} />
          </div>
          {!candidatos.length ? <p className="small">Gere os vetores dos trechos e da pergunta para buscar.</p> : (
            <>
              <PosicaoBadge pos={posBusca} marca={marca} />
              <ol className="rag-resultados">
                {candidatos.map((c, i) => (
                  <li key={c.id} className={`${i < k ? 'rag-res--dentro' : 'rag-res--fora'} ${sel === c.id ? 'rag-res--sel' : ''}`}>
                    <button onClick={() => setEscolhido(c.id)}>
                      <span className="mono">{fmt(c.score)}</span>
                      <span>#{c.id} {chunks[c.id]?.texto.slice(0, 110)}…</span>
                      {marca && contemMarca(chunks[c.id]?.texto ?? '', marca) && <span className="rag-badge rag-badge--ok">resposta</span>}
                    </button>
                  </li>
                ))}
              </ol>
              {conta && (
                <div className="calc rag-conta">
                  <div className="title">Cosseno entre a pergunta e o trecho #{sel}</div>
                  <div className="line">cos = (q₁·d₁ + q₂·d₂ + … + q{dims}·d{dims}) / (‖q‖·‖d‖)</div>
                  <div className="line">= {conta.termos.map((t) => `(${fmt(t.q, 4)}·${fmt(t.d, 4)})`).join(' + ')} + … ({conta.restantes} termos)</div>
                  <div className="line">= {conta.termos.map((t) => fmt(t.p, 5)).join(' + ')} + {fmt(conta.resto, 4)}</div>
                  <div className="line">= {fmt(conta.produto, 4)} / ({fmt(conta.normaQ, 3)} · {fmt(conta.normaD, 3)}) = <span className="res">{fmt(conta.cosseno, 4)}</span></div>
                </div>
              )}
              <Embedding3D pontos={pts} altura={320} rotulos />
              <p className="small muted">Os {vetores!.length} trechos e a pergunta (branco), achatados de {dims} para 3 dimensões (PCA). Em dourado, os {k} escolhidos. Arraste para girar. Achatar perde informação: pontos perto aqui podem estar longe nas {dims} dimensões.</p>
            </>
          )}
          <Explica titulo="O que acontece aqui">
            <p>A busca calcula o cosseno entre o vetor da pergunta e o de cada trecho e fica com os k maiores. O cosseno vai de −1 a 1: quanto maior, mais parecidos. Com este modelo os valores ficam apertados (entre 0,5 e 0,8): importa a ordem, não o número em si.</p>
          </Explica>
          <Explica titulo="Como os grandes fazem">
            <p>Pela documentação da OpenAI, o file search faz busca por palavras e por sentido ao mesmo tempo (busca híbrida), reescreve a pergunta antes de buscar e manda até 20 trechos ao modelo. A Anthropic também recomenda somar a busca por palavras (BM25) aos embeddings.</p>
          </Explica>
        </>
      );
    } else if (ativo === 'rerank') {
      const m = modelos.reranker;
      corpo = (
        <>
          <p className="small"><b>{RR_INFO.nome}</b> · <a href={`https://huggingface.co/${RR_INFO.id}`} target="_blank" rel="noreferrer">{RR_INFO.id}</a> · Apache-2.0 · treinado com mMARCO, inclusive em português · {RR_INFO.mb} MB</p>
          {m.estado === 'baixando' && <Barra valor={m.prog} rotulo={`Baixando o reranker: ${Math.round(m.prog * 100)}%`} />}
          {m.estado === 'erro' && <p className="bad small">Não consegui rodar o reranker: {m.erro}</p>}
          <div className="hero-actions" style={{ marginTop: 8 }}>
            <button className="btn btn--gold btn--sm" disabled={!!rodando || !candidatos.length} onClick={() => rodarRerank(candidatos, rrKey)}>{reordenados ? 'Reordenado' : `Reordenar os ${candidatos.length || CANDIDATOS} candidatos`}</button>
          </div>
          {reordenados && (
            <>
              <PosicaoBadge pos={posFinal} marca={marca} />
              <ol className="rag-resultados">
                {reordenados.map((r) => {
                  const d = r.antes - r.depois;
                  return (
                    <li key={r.id} className={r.depois < k ? 'rag-res--dentro' : 'rag-res--fora'}>
                      <div className="rag-res-linha">
                        <span className="mono">{fmt(sigmoide(r.nota), 3)}</span>
                        <span className={`rag-move ${d > 0 ? 'ok' : d < 0 ? 'bad' : 'muted'}`}>{d > 0 ? `▲${d}` : d < 0 ? `▼${-d}` : '='}</span>
                        <span>#{r.id} {chunks[r.id]?.texto.slice(0, 100)}…</span>
                        {marca && contemMarca(chunks[r.id]?.texto ?? '', marca) && <span className="rag-badge rag-badge--ok">resposta</span>}
                      </div>
                    </li>
                  );
                })}
              </ol>
            </>
          )}
          <Explica titulo="O que acontece aqui">
            <p>A busca trouxe {CANDIDATOS} candidatos. O reranker lê a pergunta e cada trecho <b>juntos</b> e dá uma nota de 0 a 1 para "este trecho responde a esta pergunta?". Depois os candidatos são reordenados pela nota, e os k primeiros seguem para o prompt.</p>
            <p>O embedding resume pergunta e trecho cada um sozinho e só depois compara (bi-encoder). O reranker vê os dois ao mesmo tempo (cross-encoder), então pega nuances, mas precisa rodar uma vez por par. Por isso ele não lê o documento inteiro, só os candidatos.</p>
          </Explica>
          <Explica titulo="Como os grandes fazem">
            <p>Quase todo RAG em produção usa essa dupla: busca rápida em milhões de trechos e reranking nos 20 a 100 melhores. Na Anthropic, somar o reranking ao Contextual Retrieval reduziu as buscas que falham em 67%.</p>
          </Explica>
        </>
      );
    } else if (ativo === 'prompt') {
      corpo = (
        <>
          {!trechosFinais.length ? <p className="small">O prompt aparece quando houver trechos escolhidos pela busca.</p> : (
            <>
              <p className="small mono">~{estimarTokens(SISTEMA_RAG + montarPrompt(pergunta, trechosFinais))} tokens · {trechosFinais.length} trechos{usarRerank ? ' (depois do reranking)' : ''}</p>
              <div className="label">Instrução (system)</div>
              <pre className="rag-codigo">{SISTEMA_RAG}</pre>
              <div className="label">Mensagem (user)</div>
              <pre className="rag-codigo rag-codigo--alto">{montarPrompt(pergunta.trim(), trechosFinais)}</pre>
            </>
          )}
          <Explica titulo="O que acontece aqui">
            <p>É este texto, exatamente, que vai para o modelo. A instrução manda usar só os trechos, citar o número de cada um e admitir quando a resposta não está ali. Sem essa última parte, o modelo tende a inventar.</p>
            <p>A versão crua recebe só a pergunta, com a instrução: <i>{SISTEMA_CRU}</i></p>
          </Explica>
          <Explica titulo="Por que não mandar o documento inteiro">
            <p>Este PDF tem cerca de 5.700 tokens e caberia inteiro no prompt. A própria Anthropic diz que, abaixo de uns 200 mil tokens, mandar tudo pode ser a solução mais simples. O RAG vale quando a base é grande demais, quando o custo por pergunta pesa ou quando é preciso mostrar de onde veio cada informação.</p>
          </Explica>
        </>
      );
    } else if (ativo === 'llm') {
      const citar = (t: string) => t.split(/(\[\d+\])/g).map((p, i) => {
        const m = /^\[(\d+)\]$/.exec(p);
        if (!m || !resposta) return <Fragment key={i}>{enfase(p)}</Fragment>;
        const id = resposta.ids[+m[1] - 1];
        return <button key={i} className="rag-cita" title={id !== undefined ? chunks[id]?.texto.slice(0, 300) : ''} onClick={() => { setAtivo('busca'); if (id !== undefined) setEscolhido(id); }}>{p}</button>;
      });
      corpo = (
        <>
          <div className="hero-actions" style={{ marginTop: 0 }}>
            <button className="btn btn--gold btn--sm" disabled={!!rodando || !trechosFinais.length} onClick={() => perguntarLlm(trechosFinais, finais.map((f) => f.id), marca === undefined || marca === null ? 'n/a' : posFinal)}>Perguntar ao modelo: cru × RAG</button>
          </div>
          {rodando === 'llm' && <p className="small">Perguntando ao modelo…</p>}
          {erroLlm && <p className="bad small">{erroLlm}</p>}
          {resposta && (
            <>
              <p className="small mono">{resposta.cmp.provedor} · {resposta.cmp.modelo}{resposta.cmp.cache ? ' · resposta repetida, veio do cache' : ''}</p>
              <p className="small"><b>Pergunta:</b> {resposta.pergunta}</p>
              <div className="rag-respostas">
                <div className="rag-resp rag-resp--cru">
                  <span className="label">Cru: só a pergunta</span>
                  <p>{enfase(resposta.cmp.cru?.texto ?? '')}</p>
                  <span className="small mono muted">{resposta.cmp.cru?.ms} ms · {resposta.cmp.cru?.tokens_entrada} → {resposta.cmp.cru?.tokens_saida} tokens</span>
                </div>
                <div className="rag-resp rag-resp--rag">
                  <span className="label">Com RAG: pergunta + {resposta.trechos.length} trechos</span>
                  <p>{citar(resposta.cmp.rag?.texto ?? '')}</p>
                  <span className="small mono muted">{resposta.cmp.rag?.ms} ms · {resposta.cmp.rag?.tokens_entrada} → {resposta.cmp.rag?.tokens_saida} tokens</span>
                </div>
              </div>
            </>
          )}
          {historico.length > 0 && (
            <>
              <div className="label" style={{ marginTop: 14 }}>Histórico das suas rodadas</div>
              <div className="table-wrap">
                <table className="hud rag-hist">
                  <thead><tr><th>#</th><th>extração</th><th>chunking</th><th>vetor</th><th>rerank</th><th>k</th><th>trecho certo</th><th>pergunta</th></tr></thead>
                  <tbody>
                    {historico.map((h) => (
                      <tr key={h.n}>
                        <td>{h.n}</td><td>{h.extracao}</td><td>{h.chunking}</td><td>{h.dims}</td><td>{h.rerank ? 'sim' : 'não'}</td><td>{h.k}</td>
                        <td className={h.posicao === 1 ? 'ok' : h.posicao === null ? 'bad' : ''}>{h.posicao === 'n/a' ? '–' : h.posicao === null ? 'não veio' : `#${h.posicao}`}</td>
                        <td>{h.pergunta.slice(0, 40)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}
          <Explica titulo="O que acontece aqui">
            <p>O mesmo modelo responde duas vezes, ao mesmo tempo e com a mesma temperatura: uma só com a pergunta e outra com os trechos. A diferença entre as duas respostas é o que o RAG acrescentou. Os números entre colchetes levam ao trecho citado.</p>
            <p>Teste "Quem é o Harvey?": sem o documento, o modelo não tem como saber. Teste a pergunta da dose de insulina: o documento não traz doses, e o certo é o modelo dizer isso em vez de inventar.</p>
          </Explica>
          <Explica titulo="Quem responde">
            <p>O modelo principal é o <b>gpt-oss-20b</b> da OpenAI (pesos abertos), servido pelo Groq. Quando o Groq bate no limite da conta gratuita, o servidor da aula passa para o <b>DeepSeek V4.1 Flash</b>. As duas respostas de uma comparação sempre vêm do mesmo modelo. As chaves de API ficam só no servidor e nunca chegam ao seu navegador.</p>
          </Explica>
        </>
      );
    }
    return <>{cab}{corpo}{porque}</>;
  };

  // ------------------------------------------------ render
  return (
    <div className="rag-lab" role="dialog" aria-modal="true" aria-labelledby="rag-lab-titulo" ref={dialog} tabIndex={-1}>
      <header className="rag-topo">
        <div>
          <span className="kicker">&gt; AULA 5 · LABORATÓRIO</span>
          <h2 id="rag-lab-titulo">Monte o seu RAG</h2>
        </div>
        <div className="rag-acoes">
          <button className="btn btn--ghost btn--sm" onClick={montarTudo}>Montar tudo</button>
          <button className="btn btn--gold btn--sm" onClick={executarTudo} disabled={!!rodando}>{rodando ? 'Rodando…' : '▶ Executar tudo'}</button>
          <button className="btn btn--ghost btn--sm" onClick={limpar}>Limpar</button>
          <button className="btn btn--ghost btn--sm" onClick={onClose} aria-label="Fechar o laboratório">✕ Fechar</button>
        </div>
      </header>
      {aviso && <div className={`rag-aviso rag-aviso--${aviso.tom}`} role="status">{aviso.texto}</div>}
      <div className="rag-corpo">
        <aside className="rag-paleta" aria-label="Blocos">
          <div className="label">Blocos</div>
          {(Object.keys(BLOCOS) as Bloco[]).map((b) => (
            <button key={b} className={`rag-bloco ${pegando === b ? 'rag-bloco--pego' : ''}`} draggable onDragStart={onDragStart(b)} onDragEnd={() => setPegando(null)}
              onClick={() => setPegando(pegando === b ? null : b)} aria-pressed={pegando === b}>
              <span aria-hidden="true">{BLOCOS[b].icone}</span>
              <span><b>{BLOCOS[b].nome}</b><small>{BLOCOS[b].resumo}</small></span>
            </button>
          ))}
        </aside>
        <section className="rag-canvas" aria-label="Fluxo">
          {raia('1 · Indexação', 'uma vez por documento', INDEXACAO)}
          <div className={`rag-ponte ${postos.banco && postos.busca ? 'rag-ponte--on' : ''}`} aria-hidden="true"><span>o banco vetorial alimenta a busca</span></div>
          {raia('2 · Consulta', 'a cada pergunta', CONSULTA)}
          <div className="rag-legenda small">
            <span><span className="rag-led rag-led--espera" /> esperando</span>
            <span><span className="rag-led rag-led--rodando" /> rodando</span>
            <span><span className="rag-led rag-led--pronto" /> pronto</span>
            <span><span className="rag-led rag-led--erro" /> erro</span>
          </div>
        </section>
        <aside className="rag-insp" aria-label="Detalhes do bloco" aria-live="polite">{inspetor()}</aside>
      </div>
    </div>
  );
}
