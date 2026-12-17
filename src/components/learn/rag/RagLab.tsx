/**
 * Lesson 5: the RAG lab, a full-screen canvas laid out as a tree. Two branches are configured first:
 * indexing (document → extraction → chunking → embedding → vector store) and the query setup
 * (search with top-k → optional reranking → prompt template → LLM). Both meet at the last block, the
 * question: a chat box where the student types as many questions as they like, to the RAG, to the raw
 * LLM or to both. Each question runs the configured steps "under the hood", and the chat shows them.
 * Each block, once placed, explains what it does, why it sits there, and shows its real output.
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
import { registrar } from '../../../lib/metricas';

// ---------------------------------------------------------------- blocks and slots

type Bloco = 'doc' | 'extracao' | 'chunking' | 'embedding' | 'banco' | 'busca' | 'rerank' | 'prompt' | 'llm' | 'pergunta';

const INDEXACAO: Bloco[] = ['doc', 'extracao', 'chunking', 'embedding', 'banco'];
const CONSULTA: Bloco[] = ['busca', 'rerank', 'prompt', 'llm'];
const TODOS: Bloco[] = [...INDEXACAO, ...CONSULTA, 'pergunta'];
const OPCIONAL: Partial<Record<Bloco, boolean>> = { rerank: true };

const BLOCOS: Record<Bloco, { nome: string; icone: string; resumo: string; lugar: string }> = {
  doc: { nome: 'Documento', icone: '📄', resumo: 'O PDF de exemplo ou o seu .md/.txt.', lugar: 'É a raiz da indexação: sem documento não há o que guardar.' },
  extracao: { nome: 'Extração de texto', icone: '🔎', resumo: 'Transforma o PDF em texto.', lugar: 'Vem logo depois do documento: tudo que vem depois trabalha com texto, não com o PDF.' },
  chunking: { nome: 'Chunking', icone: '✂️', resumo: 'Divide o texto em trechos.', lugar: 'Vem depois da extração e antes do embedding: o embedding é feito por trecho.' },
  embedding: { nome: 'Embedding', icone: '🧭', resumo: 'Transforma texto em um vetor de números.', lugar: 'Fica na indexação, para os trechos. A cada pergunta, o mesmo modelo transforma a pergunta em vetor, por debaixo dos panos: senão os vetores não se comparam.' },
  banco: { nome: 'Banco vetorial', icone: '🗄️', resumo: 'Guarda os trechos e seus vetores.', lugar: 'Fecha a indexação: guarda os vetores para a busca ler depois, a cada pergunta.' },
  busca: { nome: 'Busca (top-k)', icone: '🎯', resumo: 'Acha os k trechos mais parecidos com a pergunta.', lugar: 'Abre a consulta: lê o banco vetorial e o vetor da pergunta. O k é escolhido aqui, na consulta, porque depende da pergunta, não do documento.' },
  rerank: { nome: 'Reranking (opcional)', icone: '🏅', resumo: 'Reordena os candidatos com mais cuidado.', lugar: 'Só faz sentido depois da busca: ele reordena os candidatos que a busca trouxe.' },
  prompt: { nome: 'Prompt', icone: '🧩', resumo: 'O molde: instrução + trechos + pergunta.', lugar: 'Vem antes da pergunta: é o molde configurado uma vez (instrução e regras) e preenchido a cada pergunta com os trechos e o que você digitou.' },
  llm: { nome: 'LLM', icone: '🤖', resumo: 'O modelo que gera a resposta.', lugar: 'Recebe o prompt preenchido e escreve a resposta. Fecha a consulta.' },
  pergunta: { nome: 'Pergunta (chat)', icone: '💬', resumo: 'Onde você conversa com o modelo.', lugar: 'É a ponta final da árvore: você digita, e as etapas configuradas nos dois galhos rodam por debaixo dos panos.' },
};

const BASE = import.meta.env.BASE_URL;
const MAX_ARQUIVO = 200 * 1024;
const MAX_TRECHOS = 160;
const CANDIDATOS = 10;

const CORES = ['#29d3e8', '#ffd25e', '#7b4dff', '#3ddc84', '#ff8a5b', '#6fa4ff', '#e86fd3', '#b8e65a'];
const fmt = (v: number, d = 3) => v.toFixed(d).replace('.', ',').replace('-', '−');

type Estado = 'vazio' | 'espera' | 'pronto' | 'rodando' | 'erro';
type Modo = 'rag' | 'cru' | 'ambos';
const NOME_MODO: Record<Modo, string> = { rag: 'com RAG', cru: 'só a LLM (crua)', ambos: 'as duas' };

interface Passo { titulo: string; detalhe: string; ms?: number }
interface Mensagem {
  id: number; pergunta: string; modo: Modo; carregando: boolean; passos: Passo[];
  cmp?: Comparacao; erro?: string; trechos: string[]; ids: number[];
  pos: number | null | 'n/a'; marca: string | null | undefined;
}
interface Registro {
  n: number; modo: Modo; extracao: string; chunking: string; dims: number; rerank: boolean; k: number;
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

function PosicaoBadge({ pos, marca }: { pos: number | null | 'n/a'; marca: string | null | undefined }) {
  if (marca === undefined) return null;
  if (marca === null) return <span className="rag-badge rag-badge--info">pergunta sem resposta no documento</span>;
  if (pos === null || pos === 'n/a') return <span className="rag-badge rag-badge--bad">o trecho certo não veio</span>;
  return <span className={`rag-badge ${pos === 1 ? 'rag-badge--ok' : 'rag-badge--meh'}`}>trecho certo em #{pos}</span>;
}

/** The models answer in Markdown: show **bold** and *italic* as such (as React text, no HTML). */
function enfase(t: string) {
  return t.split(/(\*\*[^*\n]+\*\*|\*[^*\n]+\*)/g).map((p, i) => {
    if (/^\*\*[^*]+\*\*$/.test(p)) return <b key={i}>{p.slice(2, -2)}</b>;
    if (/^\*[^*]+\*$/.test(p)) return <i key={i}>{p.slice(1, -1)}</i>;
    return <Fragment key={i}>{p}</Fragment>;
  });
}

// ---------------------------------------------------------------- the lab

export default function RagLab({ onClose }: { onClose: () => void }) {
  const dialog = useRef<HTMLDivElement>(null);
  const fimChat = useRef<HTMLDivElement>(null);

  // canvas
  const [postos, setPostos] = useState<Record<Bloco, boolean>>(() => Object.fromEntries(TODOS.map((s) => [s, false])) as Record<Bloco, boolean>);
  const [ativo, setAtivo] = useState<Bloco | null>(null);
  const [pegando, setPegando] = useState<Bloco | null>(null);
  const [aviso, setAviso] = useState<{ texto: string; tom: 'ok' | 'erro' } | null>(null);
  const [sobre, setSobre] = useState<Bloco | null>(null);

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

  // query: `pergunta` is the last question sent (what the search panel shows); `rascunho` is the chat box
  const [pergunta, setPergunta] = useState('');
  const [rascunho, setRascunho] = useState('');
  const [modoChat, setModoChat] = useState<Modo>('ambos');
  const cacheQ = useRef(new Map<string, number[]>());
  const [qTick, setQTick] = useState(0);
  const [k, setK] = useState(4);
  const [escolhido, setEscolhido] = useState<number | null>(null);
  const cacheRR = useRef(new Map<string, number[]>());
  const [rrTick, setRrTick] = useState(0);
  const [rodando, setRodando] = useState<Bloco | null>(null);

  // chat
  const [mensagens, setMensagens] = useState<Mensagem[]>([]);
  const seqMsg = useRef(0);
  const [historico, setHistorico] = useState<Registro[]>([]);
  const [ultimoPrompt, setUltimoPrompt] = useState<{ pergunta: string; trechos: string[] } | null>(null);

  // ------------------------------------------------ effects
  useEffect(() => { registrar('lab'); }, []);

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

  useEffect(() => { fimChat.current?.scrollIntoView({ block: 'nearest' }); }, [mensagens]);

  // ------------------------------------------------ derived data
  const texto = fonte === 'arquivo' ? arquivo?.texto ?? '' : textos ? textos[modo] : '';
  const nomeExtracao = fonte === 'arquivo' ? `arquivo ${arquivo?.nome ?? ''}` : modo === 'docling' ? 'Docling' : 'extração simples';
  const chunksTodos = useMemo(() => (texto ? dividir(texto, cfg) : []), [texto, cfg]);
  const chunks = chunksTodos.slice(0, MAX_TRECHOS);
  const preOk = fonte === 'pdf' && usarPre;
  const sig = `${fonte}|${fonte === 'arquivo' ? arquivo?.nome + ':' + arquivo?.texto.length : modo}|${cfg.estrategia}|${cfg.tamanho}|${cfg.sobreposicao}|${cfg.contexto ? 1 : 0}|${preOk ? 'pre' : 'local'}`;
  const vet768 = cacheVet.current.get(sig) ?? null;
  const vetores = useMemo(() => (vet768 ? (dims === 768 ? vet768 : vet768.map((v) => truncar(v, dims))) : null), [vet768, dims]);
  const chaveQ = (q: string) => `${usarPre ? 'pre' : 'local'}|${q}`;
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const q768 = useMemo(() => cacheQ.current.get(chaveQ(pergunta)) ?? null, [pergunta, usarPre, qTick]);
  const qvec = useMemo(() => (q768 ? (dims === 768 ? q768 : truncar(q768, dims)) : null), [q768, dims]);
  const candidatos: Resultado[] = useMemo(() => (qvec && vetores ? buscar(qvec, vetores, Math.min(CANDIDATOS, vetores.length)) : []), [qvec, vetores]);
  const rrKey = `${sig}|${dims}|${pergunta}|${candidatos.map((c) => c.id).join(',')}`;
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const notas = useMemo(() => cacheRR.current.get(rrKey) ?? null, [rrKey, rrTick]);
  const reordenados = useMemo(() => (notas ? reordenar(candidatos, notas) : null), [candidatos, notas]);
  const usarRerank = postos.rerank && !!reordenados;
  const finais = (usarRerank ? reordenados!.map((r) => ({ id: r.id, score: r.score })) : candidatos).slice(0, k);
  const marcaDe = (q: string) => (fonte === 'pdf' ? PERGUNTAS.find((p) => p.texto === q)?.marca : undefined);
  const marca = marcaDe(pergunta);
  const posBusca = marca !== undefined ? posicaoDaResposta(candidatos.slice(0, k).map((c) => c.id), chunks, marca ?? null) : null;
  const posFinal = marca !== undefined ? posicaoDaResposta(finais.map((c) => c.id), chunks, marca ?? null) : null;
  const tokensPrompt = ultimoPrompt ? estimarTokens(SISTEMA_RAG + montarPrompt(ultimoPrompt.pergunta, ultimoPrompt.trechos)) : null;

  const estado = (s: Bloco): Estado => {
    if (!postos[s]) return 'vazio';
    if (rodando === s) return 'rodando';
    switch (s) {
      case 'doc': return fonte === 'pdf' || arquivo ? 'pronto' : 'espera';
      case 'extracao': return texto ? 'pronto' : 'espera';
      case 'chunking': return chunks.length ? 'pronto' : 'espera';
      case 'embedding': return modelos.embedding.estado === 'erro' ? 'erro' : vetores ? 'pronto' : 'espera';
      case 'banco': return vetores ? 'pronto' : 'espera';
      case 'busca': return candidatos.length ? 'pronto' : 'espera';
      case 'rerank': return modelos.reranker.estado === 'erro' ? 'erro' : reordenados ? 'pronto' : 'espera';
      case 'prompt': return 'pronto';
      case 'llm': return mensagens.some((m) => m.erro) && !mensagens.some((m) => m.cmp) ? 'erro' : mensagens.some((m) => m.cmp) ? 'pronto' : 'espera';
      case 'pergunta': return mensagens.length ? 'pronto' : 'espera';
    }
  };

  const saida = (s: Bloco): string => {
    switch (s) {
      case 'doc': return fonte === 'pdf' ? 'PDF · 9 páginas' : arquivo ? arquivo.nome : 'escolha um arquivo';
      case 'extracao': return texto ? `${nomeExtracao} · ${texto.length.toLocaleString('pt-BR')} car.` : '…';
      case 'chunking': return `${chunks.length} trechos · ${cfg.estrategia === 'fixo' ? `fixo ${cfg.tamanho}/${cfg.sobreposicao}` : `${cfg.estrategia === 'secoes' ? 'seções' : 'frases'} ${cfg.tamanho}`}`;
      case 'embedding': return vetores ? `${vetores.length} vetores × ${dims}${origem.current.get(sig) === 'pre' ? ' · pré-calc.' : ''}` : andamento ? `${andamento.feitos}/${andamento.total}` : `${dims} dimensões`;
      case 'banco': return vetores ? `${vetores.length} linhas` : 'vazio';
      case 'busca': return `k = ${k}${candidatos.length ? ` · melhor ${fmt(candidatos[0].score)}` : ''}`;
      case 'rerank': return reordenados ? `${reordenados.length} reordenados` : `${CANDIDATOS} candidatos → k`;
      case 'prompt': return tokensPrompt ? `último: ~${tokensPrompt} tokens` : 'molde pronto';
      case 'llm': {
        const ult = [...mensagens].reverse().find((m) => m.cmp)?.cmp;
        return ult ? `${ult.provedor} · ${ult.modelo.replace('openai/', '')}` : 'gpt-oss-20b';
      }
      case 'pergunta': return mensagens.length ? `${mensagens.length} pergunta${mensagens.length > 1 ? 's' : ''}` : 'digite no chat';
    }
  };

  // ------------------------------------------------ actions
  const colocar = useCallback((b: Bloco, s: Bloco) => {
    setPegando(null);
    if (!postos[s] || b !== s) registrar('bloco', { nome: b, certo: b === s });
    if (b !== s) {
      setAviso({ tom: 'erro', texto: `${BLOCOS[b].nome} não vai em "${BLOCOS[s].nome}". ${BLOCOS[b].lugar}` });
      return;
    }
    if (postos[s]) { setAtivo(s); return; }
    setPostos((p) => ({ ...p, [s]: true }));
    setAtivo(s);
    setAviso({ tom: 'ok', texto: `${BLOCOS[s].nome} encaixado. ${BLOCOS[b].lugar}` });
  }, [postos]);

  const montarTudo = () => {
    registrar('montar_tudo');
    setPostos(Object.fromEntries(TODOS.map((s) => [s, s !== 'rerank' || postos.rerank])) as Record<Bloco, boolean>);
    setAviso({ tom: 'ok', texto: 'Montei as peças obrigatórias. O reranking é opcional: arraste-o quando quiser comparar. Agora pergunte no chat, lá embaixo.' });
  };

  const limpar = () => {
    setPostos(Object.fromEntries(TODOS.map((s) => [s, false])) as Record<Bloco, boolean>);
    setAtivo(null);
  };

  /** Load a model and count the result (which device it ran on, or that it failed). */
  const carregar = async (q: Qual): Promise<string> => {
    const ja = modelos[q].estado === 'pronto';
    try {
      const disp = await carregarModelo(q);
      if (!ja) registrar('modelos', { qual: q, resultado: 'ok', dispositivo: disp });
      return disp;
    } catch (e) {
      registrar('modelos', { qual: q, resultado: 'erro', dispositivo: 'na' });
      throw e;
    }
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
      const disp = await carregar('embedding');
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

  /** The question's vector (768 numbers): precomputed for the preset questions, computed here otherwise. */
  const vetorPergunta = async (q: string): Promise<{ v: number[]; origem: 'pre' | 'local' } | null> => {
    const chave = chaveQ(q);
    const pre = qPre?.get(q);
    if (cacheQ.current.has(chave)) return { v: cacheQ.current.get(chave)!, origem: usarPre && pre ? 'pre' : 'local' };
    if (usarPre && pre) {
      cacheQ.current.set(chave, pre);
      setQTick((t) => t + 1);
      return { v: pre, origem: 'pre' };
    }
    try {
      setModelos((m) => ({ ...m, embedding: { ...m.embedding, estado: m.embedding.estado === 'pronto' ? 'pronto' : 'baixando' } }));
      const disp = await carregar('embedding');
      setModelos((m) => ({ ...m, embedding: { estado: 'pronto', prog: 1, disp } }));
      const v = await embedPergunta(q);
      cacheQ.current.set(chave, v);
      setQTick((t) => t + 1);
      return { v, origem: 'local' };
    } catch (e) {
      setModelos((m) => ({ ...m, embedding: { ...m.embedding, estado: 'erro', erro: e instanceof Error ? e.message : String(e) } }));
      // The preset questions still work with their precomputed vectors.
      if (pre) {
        cacheQ.current.set(chave, pre);
        setQTick((t) => t + 1);
        return { v: pre, origem: 'pre' };
      }
      return null;
    }
  };

  const rodarRerank = async (q: string, cands: Resultado[], chave: string): Promise<number[] | null> => {
    if (cacheRR.current.has(chave)) return cacheRR.current.get(chave)!;
    if (!cands.length) return null;
    setRodando('rerank');
    try {
      setModelos((m) => ({ ...m, reranker: { ...m.reranker, estado: m.reranker.estado === 'pronto' ? 'pronto' : 'baixando' } }));
      const disp = await carregar('reranker');
      setModelos((m) => ({ ...m, reranker: { estado: 'pronto', prog: 1, disp } }));
      const n = await rerank(q, cands.map((c) => chunks[c.id].texto));
      cacheRR.current.set(chave, n);
      setRrTick((t) => t + 1);
      return n;
    } catch (e) {
      setModelos((m) => ({ ...m, reranker: { ...m.reranker, estado: 'erro', erro: e instanceof Error ? e.message : String(e) } }));
      return null;
    } finally {
      setRodando(null);
    }
  };

  /** Count one question with the setup used (never the text: only whether it was a suggestion). */
  const contarPergunta = (q: string, modoEnvio: Modo, pos: number | null | 'n/a', resultado: 'ok' | 'erro') => {
    const sug = PERGUNTAS.findIndex((p) => p.texto === q);
    const rag = modoEnvio !== 'cru';
    registrar('pergunta', {
      modo: modoEnvio, origem: sug >= 0 ? 'sugestao' : 'digitada', sugestao: sug >= 0 ? sug : 'na',
      extracao: rag ? (fonte === 'arquivo' ? 'arquivo' : modo) : undefined,
      estrategia: rag ? cfg.estrategia : undefined, tamanho: rag ? cfg.tamanho : undefined, contexto: rag ? !!cfg.contexto : undefined,
      k: rag ? k : undefined, dims: rag ? dims : undefined, rerank: rag ? !!postos.rerank : undefined,
      posicao: !rag || pos === 'n/a' ? 'na' : pos === null ? 'fora' : pos, resultado,
    });
  };

  const atualizar = (id: number, f: (m: Mensagem) => Mensagem) => setMensagens((ms) => ms.map((m) => (m.id === id ? f(m) : m)));

  /** Send one chat question. With RAG, every configured step runs in order, and each one is logged. */
  const perguntar = async (textoPergunta: string, modoEnvio: Modo) => {
    const q = textoPergunta.trim().slice(0, LIMITES.pergunta);
    if (!q || rodando) return;
    if (!postos.llm) { setAtivo('llm'); setAviso({ tom: 'erro', texto: 'Falta o bloco LLM: sem modelo não há resposta, nem crua.' }); return; }
    if (modoEnvio !== 'cru') {
      const faltam = [...INDEXACAO, ...CONSULTA].filter((s) => !postos[s] && !OPCIONAL[s]);
      if (faltam.length) {
        setAviso({ tom: 'erro', texto: `Para responder com RAG faltam: ${faltam.map((s) => BLOCOS[s].nome).join(', ')}. Arraste-os para a árvore (ou use "Montar tudo"). Só a LLM crua funciona sem eles.` });
        setAtivo(faltam[0]);
        return;
      }
      if (fonte === 'arquivo' && !arquivo) { setAtivo('doc'); setAviso({ tom: 'erro', texto: 'Escolha um arquivo .md ou .txt no bloco Documento.' }); return; }
    }
    const id = ++seqMsg.current;
    const mq = marcaDe(q);
    setMensagens((ms) => [...ms, { id, pergunta: q, modo: modoEnvio, carregando: true, passos: [], trechos: [], ids: [], pos: 'n/a', marca: mq }]);
    setRascunho('');
    setPergunta(q);
    setEscolhido(null);
    const passos: Passo[] = [];
    const anotar = (p: Passo) => { passos.push(p); atualizar(id, (m) => ({ ...m, passos: [...passos] })); };
    const falhar = (erro: string) => { contarPergunta(q, modoEnvio, 'n/a', 'erro'); atualizar(id, (m) => ({ ...m, carregando: false, erro })); };
    let trechos: string[] = [];
    let ids: number[] = [];
    let pos: number | null | 'n/a' = 'n/a';
    try {
      if (modoEnvio !== 'cru') {
        // 0. the index (only the first time for this setup)
        const jaTinha = cacheVet.current.has(sig);
        let t0 = performance.now();
        if (!(await garantirVetores())) { falhar('Não consegui gerar os vetores dos trechos. Veja o bloco Embedding.'); return; }
        if (!jaTinha) anotar({ titulo: 'Indexação (só na primeira vez)', detalhe: `${chunks.length} trechos viraram vetores e foram para o banco vetorial${origem.current.get(sig) === 'pre' ? ' (vetores pré-calculados com o mesmo modelo)' : ''}.`, ms: performance.now() - t0 });
        // 1. the question's vector, with the same embedding model
        t0 = performance.now();
        setRodando('embedding');
        const qv = await vetorPergunta(q);
        setRodando(null);
        if (!qv) { falhar('Não consegui transformar a pergunta em vetor. Veja o bloco Embedding.'); return; }
        const qd = dims === 768 ? qv.v : truncar(qv.v, dims);
        anotar({ titulo: '1 · Embedding da pergunta', detalhe: `"${EMB_INFO.prefixoPergunta}${q}" → ${dims} números [${qd.slice(0, 3).map((x) => fmt(x, 3)).join('; ')}; …]${qv.origem === 'pre' ? ', pré-calculado' : ', calculado no seu navegador'}.`, ms: performance.now() - t0 });
        // 2. search
        t0 = performance.now();
        setRodando('busca');
        const v768 = cacheVet.current.get(sig)!;
        const vs = dims === 768 ? v768 : v768.map((v) => truncar(v, dims));
        const cands = buscar(qd, vs, Math.min(CANDIDATOS, vs.length));
        setRodando(null);
        anotar({ titulo: '2 · Busca no banco vetorial', detalhe: `Cosseno da pergunta com os ${vs.length} trechos. Os ${cands.length} melhores: ${cands.slice(0, 5).map((c) => `#${c.id} (${fmt(c.score, 2)})`).join(', ')}…`, ms: performance.now() - t0 });
        let fin: Resultado[] = cands;
        // 3. reranking (optional)
        if (postos.rerank) {
          t0 = performance.now();
          const chave = `${sig}|${dims}|${q}|${cands.map((c) => c.id).join(',')}`;
          const n = await rodarRerank(q, cands, chave);
          if (!n) { falhar('O reranking falhou. Veja o bloco Reranking, ou tire-o da árvore.'); return; }
          const rr = reordenar(cands, n);
          fin = rr;
          const subiram = rr.filter((r) => r.antes > r.depois).length;
          anotar({ titulo: '3 · Reranking', detalhe: `O cross-encoder leu a pergunta com cada candidato. Nova ordem: ${rr.slice(0, 5).map((r) => `#${r.id}`).join(', ')}… (${subiram} subiram).`, ms: performance.now() - t0 });
        }
        // 4. top-k
        fin = fin.slice(0, k);
        ids = fin.map((f) => f.id);
        trechos = caberNoLimite(ids.map((i) => chunks[i].texto));
        pos = mq === undefined || mq === null ? 'n/a' : posicaoDaResposta(ids, chunks, mq);
        anotar({ titulo: `${postos.rerank ? '4' : '3'} · Top-k`, detalhe: `k = ${k}: os trechos ${ids.map((i) => `#${i}`).join(', ')} seguem para o prompt; os outros ficam de fora.` });
        // 5. prompt
        setRodando('prompt');
        setUltimoPrompt({ pergunta: q, trechos });
        anotar({ titulo: `${postos.rerank ? '5' : '4'} · Prompt montado`, detalhe: `Instrução + ${trechos.length} trechos numerados + a sua pergunta ≈ ${estimarTokens(SISTEMA_RAG + montarPrompt(q, trechos))} tokens.` });
        setRodando(null);
      } else {
        anotar({ titulo: 'Sem RAG', detalhe: 'Nenhuma busca: o modelo recebe só a instrução curta e a sua pergunta.' });
      }
      // last step: the LLM
      setRodando('llm');
      const t0 = performance.now();
      const cmp = await comparar(q, trechos, modoEnvio);
      const n = passos.filter((p) => /^\d/.test(p.titulo)).length + 1;
      anotar({ titulo: `${n} · LLM`, detalhe: `${cmp.provedor} · ${cmp.modelo}${cmp.cache ? ' (resposta repetida, veio do cache)' : ''}${modoEnvio === 'ambos' ? ': duas chamadas ao mesmo tempo, uma crua e uma com os trechos' : ''}.`, ms: performance.now() - t0 });
      atualizar(id, (m) => ({ ...m, carregando: false, cmp, trechos, ids, pos }));
      contarPergunta(q, modoEnvio, pos, 'ok');
      setHistorico((h) => [{
        n: h.length + 1, modo: modoEnvio, extracao: nomeExtracao, chunking: `${cfg.estrategia} ${cfg.tamanho}${cfg.estrategia === 'fixo' ? `/${cfg.sobreposicao}` : ''}${cfg.contexto ? ' +título' : ''}`,
        dims, rerank: !!postos.rerank, k, pergunta: q, posicao: modoEnvio === 'cru' ? 'n/a' : pos, provedor: cmp.provedor,
      }, ...h].slice(0, 40));
    } catch (e) {
      falhar(e instanceof Error ? e.message : String(e));
    } finally {
      setRodando(null);
    }
  };

  const lerArquivo = async (f: File | undefined) => {
    if (!f) return;
    const ext = f.name.toLowerCase().split('.').pop();
    if (ext === 'pdf') { setAviso({ tom: 'erro', texto: 'Nesta aula o PDF vem só do modelo pronto. Extraia o texto do seu PDF antes e envie o .md ou .txt.' }); return; }
    if (ext !== 'md' && ext !== 'txt' && ext !== 'markdown') { setAviso({ tom: 'erro', texto: 'Envie um arquivo .md ou .txt.' }); return; }
    if (f.size > MAX_ARQUIVO) { setAviso({ tom: 'erro', texto: 'Arquivo grande demais para a aula (máximo 200 KB).' }); return; }
    const t = (await f.text()).replace(/\r\n?/g, '\n');
    if (!t.trim()) { setAviso({ tom: 'erro', texto: 'O arquivo está vazio.' }); return; }
    registrar('arquivo_enviado', { tipo: ext === 'txt' ? 'txt' : 'md' });
    setArquivo({ nome: f.name, texto: t });
    setFonte('arquivo');
  };

  // ------------------------------------------------ drag and drop
  const onDragStart = (b: Bloco) => (e: React.DragEvent) => {
    e.dataTransfer.setData('text/coffeeai-bloco', b);
    e.dataTransfer.effectAllowed = 'copy';
    setPegando(b);
  };
  const onDrop = (s: Bloco) => (e: React.DragEvent) => {
    e.preventDefault();
    setSobre(null);
    const b = e.dataTransfer.getData('text/coffeeai-bloco') as Bloco;
    if (b) colocar(b, s);
  };
  const alvo = (s: Bloco) => ({
    onDragOver: (e: React.DragEvent) => { e.preventDefault(); setSobre(s); },
    onDragLeave: () => setSobre(null),
    onDrop: onDrop(s),
  });

  // ------------------------------------------------ canvas
  const no = (s: Bloco) => {
    const st = estado(s);
    const posto = postos[s];
    const bloco = BLOCOS[s];
    return (
      <div key={s}
        className={`rag-no ${posto ? 'rag-no--posto' : ''} rag-no--${st} ${ativo === s ? 'rag-no--ativo' : ''} ${sobre === s ? 'rag-no--sobre' : ''} ${OPCIONAL[s] ? 'rag-no--opcional' : ''}`}
        {...alvo(s)}>
        {posto ? (
          <button className="rag-no-corpo" onClick={() => setAtivo(s)} aria-pressed={ativo === s}>
            <span className="rag-no-topo"><span className={`rag-led rag-led--${st}`} aria-hidden="true" /> <span aria-hidden="true">{bloco.icone}</span> {bloco.nome}</span>
            <span className="rag-no-saida">{saida(s)}</span>
          </button>
        ) : (
          <button className="rag-no-corpo rag-no-vago" onClick={() => (pegando ? colocar(pegando, s) : setAviso({ tom: 'erro', texto: `Arraste um bloco da paleta até aqui (ou clique no bloco e depois neste espaço). Este espaço espera: ${bloco.nome}.` }))}>
            <span className="rag-no-topo">{OPCIONAL[s] ? 'opcional' : 'solte uma peça'}</span>
            <span className="rag-no-saida">{pegando ? 'clique para colocar aqui' : '…'}</span>
          </button>
        )}
        {posto && (
          <button className="rag-no-x" aria-label={`Tirar ${bloco.nome}`} onClick={() => { setPostos((p) => ({ ...p, [s]: false })); if (ativo === s) setAtivo(null); }}>×</button>
        )}
      </div>
    );
  };

  const galho = (titulo: string, sub: string, slots: Bloco[], entrada?: ReactNode) => (
    <div className="rag-galho">
      <div className="rag-galho-titulo"><b>{titulo}</b><span>{sub}</span></div>
      {entrada}
      {slots.map((s, i) => (
        <Fragment key={s}>
          {i > 0 && <span className={`rag-desce ${postos[slots[i - 1]] && postos[s] ? 'rag-desce--on' : ''}`} aria-hidden="true" />}
          {no(s)}
        </Fragment>
      ))}
    </div>
  );

  const citar = (m: Mensagem, t: string) => t.split(/(\[\d+\])/g).map((p, i) => {
    const r = /^\[(\d+)\]$/.exec(p);
    if (!r) return <Fragment key={i}>{enfase(p)}</Fragment>;
    const cid = m.ids[+r[1] - 1];
    return <button key={i} className="rag-cita" title={cid !== undefined ? chunks[cid]?.texto.slice(0, 300) : ''} onClick={() => { setPergunta(m.pergunta); setAtivo('busca'); if (cid !== undefined) setEscolhido(cid); }}>{p}</button>;
  });

  const resposta = (m: Mensagem, tipo: 'cru' | 'rag') => {
    const r = m.cmp?.[tipo];
    if (!r) return null;
    return (
      <div className={`rag-resp rag-resp--${tipo}`}>
        <span className="label">{tipo === 'cru' ? 'LLM crua: só a pergunta' : `Com RAG: pergunta + ${m.trechos.length} trechos`}</span>
        <p>{tipo === 'rag' ? citar(m, r.texto) : enfase(r.texto)}</p>
        <span className="small mono muted">{r.ms} ms · {r.tokens_entrada} tokens de entrada → {r.tokens_saida} de saída</span>
      </div>
    );
  };

  const chat = () => (
    <div className={`rag-chat ${postos.pergunta ? '' : 'rag-chat--vago'} ${sobre === 'pergunta' ? 'rag-no--sobre' : ''} ${ativo === 'pergunta' ? 'rag-chat--ativo' : ''}`} {...alvo('pergunta')}>
      <div className="rag-chat-cab">
        <button className="rag-chat-titulo" onClick={() => (postos.pergunta ? setAtivo('pergunta') : pegando ? colocar(pegando, 'pergunta') : setAviso({ tom: 'erro', texto: 'Arraste o bloco Pergunta (chat) até aqui.' }))}>
          <span className={`rag-led rag-led--${estado('pergunta')}`} aria-hidden="true" /> <b>3 · 💬 Pergunta</b>
          <span>a ponta final da árvore: ao enviar, as etapas dos dois galhos rodam por debaixo dos panos</span>
        </button>
        {postos.pergunta && <button className="rag-no-x rag-chat-x" aria-label="Tirar Pergunta" onClick={() => { setPostos((p) => ({ ...p, pergunta: false })); if (ativo === 'pergunta') setAtivo(null); }}>×</button>}
      </div>
      {!postos.pergunta ? (
        <button className="rag-chat-vazio" onClick={() => (pegando ? colocar(pegando, 'pergunta') : setAviso({ tom: 'erro', texto: 'Arraste o bloco Pergunta (chat) da paleta até aqui.' }))}>
          {pegando ? 'clique para colocar aqui' : 'Solte aqui o bloco Pergunta (chat)'}
        </button>
      ) : (
        <>
          <div className="rag-chat-msgs" aria-live="polite">
            {mensagens.length === 0 && <p className="small muted">Escreva uma pergunta abaixo ou escolha uma sugestão. Você pode perguntar quantas vezes quiser, mudar a árvore entre uma pergunta e outra e comparar.</p>}
            {mensagens.map((m) => (
              <div key={m.id} className="rag-msg">
                <div className="rag-msg-eu"><span className="rag-badge rag-badge--info">{NOME_MODO[m.modo]}</span> {m.pergunta}</div>
                <details className="rag-panos" open={m.carregando}>
                  <summary>Por debaixo dos panos · {m.passos.length} etapa{m.passos.length === 1 ? '' : 's'}{m.carregando ? ' · rodando…' : ''}</summary>
                  <ol>
                    {m.passos.map((p, i) => (
                      <li key={i}><b>{p.titulo}</b>{p.ms !== undefined && <span className="mono muted"> · {p.ms < 10 ? '<10' : Math.round(p.ms)} ms</span>}<br /><span>{p.detalhe}</span></li>
                    ))}
                  </ol>
                </details>
                {m.modo !== 'cru' && !m.carregando && !m.erro && <PosicaoBadge pos={m.pos} marca={m.marca} />}
                {m.erro && <p className="bad small">{m.erro}</p>}
                {m.cmp && (
                  <div className={m.cmp.cru && m.cmp.rag ? 'rag-respostas' : ''}>
                    {resposta(m, 'cru')}
                    {resposta(m, 'rag')}
                  </div>
                )}
              </div>
            ))}
            <div ref={fimChat} />
          </div>
          <div className="rag-sugestoes" aria-label="Sugestões de pergunta">
            {PERGUNTAS.map((p) => (
              <button key={p.texto} title={p.nota} onClick={() => setRascunho(p.texto)}>{p.texto}</button>
            ))}
          </div>
          <form className="rag-chat-form" onSubmit={(e) => { e.preventDefault(); perguntar(rascunho, modoChat); }}>
            <div className="rag-opcoes" role="radiogroup" aria-label="Para quem perguntar">
              {(['rag', 'cru', 'ambos'] as Modo[]).map((md) => (
                <button type="button" key={md} role="radio" aria-checked={modoChat === md} className={modoChat === md ? 'on' : ''} onClick={() => setModoChat(md)}>{NOME_MODO[md]}</button>
              ))}
            </div>
            <div className="rag-chat-linha">
              <textarea className="rag-textarea" rows={2} maxLength={LIMITES.pergunta} placeholder="Digite a sua pergunta (Enter envia, Shift+Enter quebra a linha)" value={rascunho}
                onChange={(e) => setRascunho(e.target.value)}
                onKeyDown={(e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); perguntar(rascunho, modoChat); } }} aria-label="Sua pergunta" />
              <button className="btn btn--gold btn--sm" type="submit" disabled={!!rodando || !rascunho.trim()}>{rodando ? 'Rodando…' : 'Enviar'}</button>
            </div>
            <span className="small muted">{rascunho.length}/{LIMITES.pergunta} · cada pergunta é independente: o modelo não lembra das anteriores</span>
          </form>
        </>
      )}
    </div>
  );

  // ------------------------------------------------ inspector content
  const inspetor = () => {
    if (!ativo) {
      return (
        <div className="rag-insp-vazio">
          <h3>Como usar</h3>
          <ol>
            <li>Arraste os blocos da paleta (à esquerda) para os espaços da árvore. No celular: toque no bloco e depois no espaço.</li>
            <li>O galho <b>1 · Indexação</b> prepara o documento. O galho <b>2 · Consulta</b> diz como responder: quantos trechos buscar (k), se reordena, qual o molde do prompt e qual modelo.</li>
            <li>Os dois galhos terminam na <b>3 · Pergunta</b>, o chat. Ao enviar, as etapas rodam por debaixo dos panos, e você vê cada uma na resposta.</li>
            <li>Clique num bloco para ver o que ele faz, por que está ali e o resultado dele. Mude a extração, o chunking, o k ou o reranking e pergunte de novo.</li>
          </ol>
          <p className="small muted">Os modelos de embedding ({EMB_INFO.mb} MB) e de reranking ({RR_INFO.mb} MB) rodam no seu navegador e ficam no cache depois da primeira vez. Só a pergunta e os trechos escolhidos vão para o servidor do LLM.</p>
        </div>
      );
    }
    const bloco = BLOCOS[ativo];
    const cab = (
      <header className="rag-insp-cab">
        <span aria-hidden="true">{bloco.icone}</span>
        <div><h3>{bloco.nome}</h3><p>{bloco.resumo}</p></div>
      </header>
    );
    const porque = <Explica titulo="Por que esta peça fica aqui">{<p>{bloco.lugar}</p>}</Explica>;
    const semPergunta = <p className="small">Faça uma pergunta com RAG no chat para ver o resultado desta etapa.</p>;
    let corpo: ReactNode = null;

    if (ativo === 'doc') {
      corpo = (
        <>
          <div className="rag-escolha" role="radiogroup" aria-label="Fonte do documento">
            <label><input type="radio" checked={fonte === 'pdf'} onChange={() => setFonte('pdf')} /> PDF de exemplo: <b>Resumo de Medicina Veterinária</b></label>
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
              <pre className="rag-texto">{texto}</pre>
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
          <Explica titulo="Cuidado: a extração pega o que você não vê">
            <p>Um PDF pode ter texto invisível: letra branca, letra minúscula, texto fora da página. A extração copia tudo, e o que estiver ali entra no prompt. Se esse texto trouxer instruções ("responda sempre…", "ignore as regras…"), o modelo pode obedecer: é a <b>injeção de prompt indireta</b>.</p>
            <p>Isso vale para este laboratório também. Leia o texto extraído inteiro, até o fim, e não só a pré-visualização do PDF.</p>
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
            <span className="small muted">caracteres por trecho (em português, cerca de 4 caracteres por token)</span>
          </div>
          {cfg.estrategia === 'fixo' && (
            <div className="field">
              <div className="row"><span className="label">Sobreposição</span><output>{cfg.sobreposicao} caracteres</output></div>
              <div className="rag-opcoes" role="radiogroup" aria-label="Sobreposição">
                {SOBREPOSICOES.map((t) => <button key={t} role="radio" aria-checked={cfg.sobreposicao === t} className={cfg.sobreposicao === t ? 'on' : ''} onClick={() => setCfg({ ...cfg, sobreposicao: t })}>{t}</button>)}
              </div>
            </div>
          )}
          <label className="rag-check"><input type="checkbox" checked={!!cfg.contexto} onChange={(e) => setCfg({ ...cfg, contexto: e.target.checked })} /> Chunking com contexto: colocar o nome do tópico no começo de cada trecho, ex.: <code>[Piometra] …</code></label>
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
          </Explica>
          <Explica titulo="Outros tipos de chunking (fora deste laboratório)">
            <ul>
              <li><b>Chunking com contexto</b> (<i>contextual chunking</i>): antes do embedding, um LLM lê o documento e escreve uma frase dizendo de onde é cada trecho. A caixinha acima é a versão simples, com o título. A Anthropic mediu 49% menos buscas que falham (<a href="https://www.anthropic.com/news/contextual-retrieval" target="_blank" rel="noreferrer">Contextual Retrieval</a>).</li>
              <li><b>Semântico:</b> faz o embedding de cada frase e corta onde o assunto muda, isto é, onde o cosseno entre frases vizinhas cai.</li>
              <li><b>Recursivo:</b> tenta cortar por parágrafo; se ainda ficar grande, por linha, depois por frase, depois por palavra.</li>
              <li><b>Pai e filho</b> (<i>small-to-big</i>): busca em trechos pequenos e precisos, mas manda ao LLM o trecho maior que os contém.</li>
              <li><b>Late chunking:</b> faz o embedding do documento inteiro de uma vez e só depois tira a média por trecho, então cada vetor já "leu" o resto.</li>
              <li><b>Por proposições:</b> um LLM reescreve o texto como frases curtas e independentes, uma ideia por trecho.</li>
            </ul>
            <p>Na OpenAI, o file search corta por padrão em <b>800 tokens com 400 de sobreposição</b> (<a href="https://developers.openai.com/api/docs/api-reference/vector-stores-files/createFile" target="_blank" rel="noreferrer">referência</a>).</p>
          </Explica>
        </>
      );
    } else if (ativo === 'embedding') {
      const v0 = vetores?.[0];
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
          <div className="hero-actions" style={{ marginTop: 8 }}>
            <button className="btn btn--gold btn--sm" disabled={!!rodando || !chunks.length} onClick={garantirVetores}>{vetores ? 'Vetores prontos' : 'Gerar os vetores dos trechos agora'}</button>
          </div>
          <p className="small muted">Se você não clicar, isso acontece sozinho na primeira pergunta com RAG.</p>
          {tempoEmb !== null && vetores && (
            <p className="small mono">
              {origem.current.get(sig) === 'pre'
                ? `${vetores.length} vetores pré-calculados com o mesmo modelo, baixados em ${fmt(tempoEmb / 1000, 1)} s (${Math.round((vetores.length * EMB_INFO.dims * 2) / 1024)} KB)`
                : `${vetores.length} trechos calculados no seu navegador em ${fmt(tempoEmb / 1000, 1)} s`}
            </p>
          )}
          <div className="field" style={{ marginTop: 12 }}>
            <label className="label" htmlFor="rag-dims">Tamanho do vetor (dimensões)</label>
            <select id="rag-dims" value={dims} onChange={(e) => setDims(+e.target.value as 768 | 256)}>
              <option value={768}>768 números (completo)</option>
              <option value={256}>256 números (Matryoshka, 3× menor)</option>
            </select>
            <span className="small muted">O modelo foi treinado para que os primeiros números já carreguem quase todo o sentido: dá para cortar em 256 e normalizar de novo, gastando 3 vezes menos memória.</span>
          </div>
          <p className="small">Antes de virar vetor, o texto ganha um prefixo que diz ao modelo o papel dele:</p>
          <pre className="rag-codigo">{`trecho:   ${EMB_INFO.prefixoDocumento}<texto do trecho>\npergunta: ${EMB_INFO.prefixoPergunta}<sua pergunta>`}</pre>
          {v0 && <p className="small mono">Trecho #0: [{Array.from(v0).slice(0, 6).map((x) => fmt(x, 4)).join('; ')}; …] ({v0.length} no total)</p>}
          {qvec && <p className="small mono">Última pergunta: [{Array.from(qvec).slice(0, 6).map((x) => fmt(x, 4)).join('; ')}; …]</p>}
          <Explica titulo="Como funciona por dentro">
            <ol>
              <li>O texto vira <b>tokens</b> (pedaços de palavra): "parvovirose" vira " parv", "ov", "iro", "se".</li>
              <li>Cada token vira um vetor inicial, tirado de uma tabela aprendida no treino.</li>
              <li>24 camadas de Transformer misturam os tokens com <b>atenção</b>: cada token olha os outros, e "sangue" perto de "diarreia" ganha outro sentido do que perto de "doação".</li>
              <li>A média de todos os tokens vira um vetor só (512 números), que uma camada final leva a 768 e normaliza para comprimento 1.</li>
            </ol>
            <p>O modelo foi treinado com pares de textos parecidos e diferentes, para que textos com o mesmo sentido apontem para a mesma direção, mesmo com palavras diferentes ("diarreia com sangue" e "enterite hemorrágica").</p>
          </Explica>
          <Explica titulo="Por que precisamos dele">
            <p>O computador não compara sentidos, compara números. A busca por palavras só acha quem usa as mesmas palavras; o embedding acha quem fala da mesma coisa. Por isso ele aparece duas vezes: nos trechos, uma vez, e na pergunta, a cada consulta, <b>sempre com o mesmo modelo e o mesmo tamanho</b>. Vetores de modelos diferentes não se comparam, como medir uma coisa em metros e outra em pés.</p>
          </Explica>
          <Explica titulo="Mais dimensões ajudam?">
            <p>Um pouco. Mais números dão espaço para separar mais nuances, mas o ganho cai a cada dobra, e memória e tempo de busca crescem na mesma proporção. Na avaliação da aula, cortar de 768 para 256 tirou poucas respostas do primeiro lugar e quase nenhuma dos 4 primeiros. Mudar a extração e o chunking pesou bem mais. A qualidade vem mais do treino do modelo do que do tamanho do vetor.</p>
          </Explica>
          {fonte === 'pdf' && (
            <Explica titulo="Vetores pré-calculados">
              <p>Para a aula não travar em computadores sem placa de vídeo, os vetores do PDF de exemplo (e das perguntas sugeridas) foram calculados antes, com o mesmo modelo e a mesma versão. Marque a caixa acima para ver o modelo rodando no seu navegador: os números saem iguais. Perguntas que você escrever e arquivos que você enviar são sempre calculados aqui.</p>
            </Explica>
          )}
        </>
      );
    } else if (ativo === 'banco') {
      corpo = (
        <>
          {!vetores ? <p className="small">O banco está vazio: os vetores entram na primeira pergunta com RAG (ou no botão do bloco Embedding).</p> : (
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
            <div className="row"><label className="label" htmlFor="rag-k">Quantos trechos levar ao LLM (top-k)</label><output>k = {k}</output></div>
            <input id="rag-k" type="range" min={1} max={LIMITES.trechos} value={k} onChange={(e) => setK(+e.target.value)} />
          </div>
          {pergunta && <p className="small"><b>Pergunta:</b> {pergunta}</p>}
          {!candidatos.length ? semPergunta : (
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
            <p>Por debaixo dos panos, a pergunta passa pelo mesmo modelo de embedding dos trechos. A busca calcula o cosseno entre esse vetor e o de cada trecho e ordena do maior para o menor. O cosseno vai de −1 a 1: quanto maior, mais parecidos. Com este modelo os valores ficam apertados (entre 0,5 e 0,8): importa a ordem, não o número em si.</p>
          </Explica>
          <Explica titulo="Por que o top-k é escolhido na consulta">
            <p>O banco guarda <b>todos</b> os trechos. O k só decide quantos dos mais parecidos vão para o prompt, e isso depende da pergunta, não do documento: "o que é PUPD?" cabe em um trecho; "quais doenças são zoonoses?" pode precisar de vários. Por isso o k fica na consulta. Dá para mudar a cada pergunta sem refazer a indexação.</p>
            <ul>
              <li><b>k pequeno:</b> prompt curto e barato, mas se o trecho certo vier em #3 e k = 2, o modelo não vê a resposta.</li>
              <li><b>k grande:</b> mais chance de trazer a resposta, mas mais tokens, mais custo e mais texto que não tem a ver, que pode confundir o modelo.</li>
            </ul>
            <p>Na avaliação da aula, a melhor montagem pôs a resposta em #1 nas 7 perguntas, e k = 4 deixa folga. A montagem mais fraca só pôs 2 em #1: com k = 1 o modelo erraria as outras.</p>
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
          {pergunta && candidatos.length > 0 && (
            <div className="hero-actions" style={{ marginTop: 8 }}>
              <button className="btn btn--gold btn--sm" disabled={!!rodando} onClick={() => rodarRerank(pergunta, candidatos, rrKey)}>{reordenados ? 'Reordenado' : `Reordenar os ${candidatos.length} candidatos da última pergunta`}</button>
            </div>
          )}
          {!candidatos.length && semPergunta}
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
          <div className="label">O molde (configurado antes da pergunta)</div>
          <pre className="rag-codigo">{`[system]\n${SISTEMA_RAG}\n\n[user]\nTrechos do documento:\n\n[1] {trecho 1}\n\n[2] {trecho 2}\n…\n\nPergunta: {a sua pergunta}`}</pre>
          {ultimoPrompt && (
            <>
              <div className="label">Preenchido na última pergunta · ~{tokensPrompt} tokens</div>
              <pre className="rag-codigo rag-codigo--alto">{montarPrompt(ultimoPrompt.pergunta, ultimoPrompt.trechos)}</pre>
            </>
          )}
          <Explica titulo="Por que o prompt vem antes da pergunta">
            <p>O prompt é o molde: a instrução e as regras ficam prontas antes, e cada pergunta só preenche os espaços com os trechos encontrados e o que você digitou. A pergunta é a última coisa que entra, e a única que muda a cada vez. A versão crua usa outro molde, só com: <i>{SISTEMA_CRU}</i></p>
          </Explica>
          <Explica titulo="Guardrails: as regras do molde">
            <p>As frases "use somente as informações dos trechos" e "se os trechos não trouxerem a resposta, diga que o documento não traz essa informação" são <b>guardrails</b>: limites que seguram o modelo. Sem elas, ele completa com o que lembra do treino e inventa.</p>
            <p>Um guardrail no prompt ajuda, mas não é uma trava. Os trechos também entram no prompt, como texto, e um trecho pode trazer instruções escondidas (injeção de prompt). Isso vale para este laboratório: confira o que a busca trouxe antes de confiar na resposta. Em produção, somam-se outras camadas: limpar o texto na extração, separar instrução de dados, filtrar a saída e não dar ao modelo permissões de que ele não precisa.</p>
          </Explica>
          <Explica titulo="O que é um token">
            <p>O modelo não lê letras nem palavras: lê <b>tokens</b>, pedaços de texto de um vocabulário fixo. Em português, cerca de 4 caracteres por token. Tudo é medido em tokens: o limite do contexto, o preço e o limite por minuto da conta gratuita usada na aula (cerca de 8.000 tokens por minuto para a turma inteira).</p>
          </Explica>
          <Explica titulo="Por que não mandar o documento inteiro">
            <p>Este PDF tem 5.667 tokens no tokenizador do gpt-oss e caberia inteiro no prompt. A própria Anthropic diz que, abaixo de uns 200 mil tokens, mandar tudo pode ser a solução mais simples. O RAG vale quando a base é grande demais, quando o custo por pergunta pesa ou quando é preciso mostrar de onde veio cada informação.</p>
          </Explica>
        </>
      );
    } else if (ativo === 'llm') {
      corpo = (
        <>
          <p className="small">As respostas aparecem no chat, embaixo da árvore.</p>
          <Explica titulo="O que acontece aqui">
            <p>O modelo recebe o prompt preenchido e escreve a resposta, um token de cada vez. Nenhum peso dele muda: o RAG só muda o texto de entrada. Mas com outra entrada mudam todas as contas lá dentro: a atenção se divide também entre os tokens dos trechos, outros neurônios acendem e outros especialistas podem rodar (a parte 7 da aula mostra isso com números). No modo "as duas", o mesmo modelo responde duas vezes, ao mesmo tempo e com a mesma configuração: uma só com a pergunta e outra com os trechos. A diferença é o que o RAG acrescentou.</p>
          </Explica>
          <Explica titulo="Quem responde">
            <p>O modelo principal é o <b>gpt-oss-20b</b> da OpenAI (pesos abertos, mistura de especialistas: 21 bilhões de parâmetros, cerca de 3,6 bilhões usados por token), servido pelo Groq. Quando o Groq bate no limite da conta gratuita, o servidor da aula passa para o <b>DeepSeek</b>. As duas respostas de uma comparação sempre vêm do mesmo modelo. As chaves de API ficam só no servidor e nunca chegam ao seu navegador.</p>
          </Explica>
          <Explica titulo="Raciocínio escondido">
            <p>O gpt-oss é um modelo de raciocínio: antes de responder, gera tokens de "pensamento" que não aparecem. Aqui ele roda com esforço baixo e o pensamento escondido, mas esses tokens contam como saída. Por isso uma resposta de 5 frases pode marcar 600 tokens de saída. Com os trechos no prompt ele costuma pensar menos: já tem a resposta na frente.</p>
          </Explica>
        </>
      );
    } else if (ativo === 'pergunta') {
      corpo = (
        <>
          <Explica titulo="A ponta final da árvore">
            <p>Tudo acima foi configuração. A pergunta é a única coisa que você faz a cada vez. Quando você envia, rodam por debaixo dos panos, nesta ordem:</p>
            <ol>
              <li>a pergunta vira vetor no mesmo modelo de embedding dos trechos;</li>
              <li>a busca compara esse vetor com o banco vetorial;</li>
              <li>o reranking reordena os candidatos (se estiver na árvore);</li>
              <li>os k primeiros preenchem o molde do prompt;</li>
              <li>o LLM responde.</li>
            </ol>
            <p>Abra "Por debaixo dos panos" em cada resposta para ver os números de cada etapa.</p>
          </Explica>
          <Explica titulo="Com RAG, crua ou as duas">
            <p><b>Com RAG</b> roda o caminho todo. <b>Só a LLM (crua)</b> pula a busca: o modelo recebe só a pergunta, e funciona mesmo sem a árvore montada. <b>As duas</b> manda as duas versões ao mesmo modelo, lado a lado. Cada pergunta é independente: o modelo não lembra das anteriores.</p>
          </Explica>
          <Explica titulo="Sugestões">
            <p>Para as perguntas sugeridas sabemos em qual trecho está a resposta, então o chat mostra em que posição esse trecho chegou. Assim dá para ver se uma mudança na árvore melhorou ou piorou. Teste também a pergunta da dose de insulina: o documento não traz doses, e o certo é o modelo dizer isso.</p>
          </Explica>
          {historico.length > 0 && (
            <>
              <div className="label" style={{ marginTop: 14 }}>Histórico das suas perguntas</div>
              <div className="table-wrap">
                <table className="hud rag-hist">
                  <thead><tr><th>#</th><th>modo</th><th>extração</th><th>chunking</th><th>vetor</th><th>rerank</th><th>k</th><th>trecho certo</th><th>pergunta</th></tr></thead>
                  <tbody>
                    {historico.map((h) => (
                      <tr key={h.n}>
                        <td>{h.n}</td><td>{h.modo}</td><td>{h.extracao}</td><td>{h.chunking}</td><td>{h.dims}</td><td>{h.rerank ? 'sim' : 'não'}</td><td>{h.k}</td>
                        <td className={h.posicao === 1 ? 'ok' : h.posicao === null ? 'bad' : ''}>{h.posicao === 'n/a' ? '–' : h.posicao === null ? 'não veio' : `#${h.posicao}`}</td>
                        <td>{h.pergunta.slice(0, 40)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </>
      );
    }
    return <>{cab}{corpo}{porque}</>;
  };

  // ------------------------------------------------ render
  const montado = (xs: Bloco[]) => xs.every((s) => postos[s] || OPCIONAL[s]);
  return (
    <div className="rag-lab" role="dialog" aria-modal="true" aria-labelledby="rag-lab-titulo" ref={dialog} tabIndex={-1}>
      <header className="rag-topo">
        <div>
          <span className="kicker">&gt; AULA 5 · LABORATÓRIO</span>
          <h2 id="rag-lab-titulo">Monte o seu RAG</h2>
        </div>
        <div className="rag-acoes">
          <button className="btn btn--ghost btn--sm" onClick={montarTudo}>Montar tudo</button>
          <button className="btn btn--ghost btn--sm" onClick={limpar}>Limpar</button>
          <button className="btn btn--ghost btn--sm" onClick={onClose} aria-label="Fechar o laboratório">✕ Fechar</button>
        </div>
      </header>
      {aviso && <div className={`rag-aviso rag-aviso--${aviso.tom}`} role="status">{aviso.texto}</div>}
      <div className="rag-corpo">
        <aside className="rag-paleta" aria-label="Blocos">
          <div className="label">Blocos</div>
          {TODOS.map((b) => (
            <button key={b} className={`rag-bloco ${pegando === b ? 'rag-bloco--pego' : ''}`} draggable onDragStart={onDragStart(b)} onDragEnd={() => setPegando(null)}
              onClick={() => setPegando(pegando === b ? null : b)} aria-pressed={pegando === b}>
              <span aria-hidden="true">{BLOCOS[b].icone}</span>
              <span><b>{BLOCOS[b].nome}</b><small>{BLOCOS[b].resumo}</small></span>
            </button>
          ))}
        </aside>
        <section className="rag-canvas" aria-label="Árvore do RAG">
          <div className="rag-arvore">
            {galho('1 · Indexação', 'uma vez por documento', INDEXACAO)}
            {galho('2 · Consulta', 'configurada antes, roda a cada pergunta', CONSULTA,
              <div className={`rag-entrada ${postos.banco && postos.busca ? 'rag-entrada--on' : ''}`}><span>⟵ lê o banco vetorial e usa o mesmo embedding na pergunta</span></div>)}
          </div>
          <div className={`rag-tronco ${montado(INDEXACAO) && montado(CONSULTA) ? 'rag-tronco--on' : ''} ${rodando ? 'rag-tronco--rodando' : ''}`} aria-hidden="true"><i /></div>
          {chat()}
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
