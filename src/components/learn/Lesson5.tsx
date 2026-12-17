/**
 * Lesson 5: RAG (retrieval-augmented generation), in Brazilian Portuguese, with a veterinary example.
 * The page explains the problem, tokens, embeddings (real vectors of cat and dog sentences in 3D),
 * the kinds of chunking, the RAG tree and top-k, measures what changes retrieval and why, and opens
 * the full-screen lab (rag/RagLab.tsx).
 */
import { lazy, Suspense, useEffect, useState } from 'react';
import { useLang } from '../../i18n';
import demo from '../../content/ragDemo.json';
import avaliacao from '../../content/ragAvaliacao.json';
import tokens from '../../content/ragTokens.json';
import toy from '../../content/ragAtencao.json';
import { passoToy } from '../../lib/ragAtencao';
import { registrar } from '../../lib/metricas';
import Embedding3D from './rag/Embedding3D';
import Note from './Note';
import { carregarModelo, ouvirProgresso, EMB_INFO, RR_INFO, type Qual } from '../../lib/ragModels';

const RagLab = lazy(() => import('./rag/RagLab'));

const COR: Record<string, string> = { gato: '#29d3e8', cachorro: '#ffd25e', saude: '#3ddc84', outro: '#ff6b6b' };
const NOME_GRUPO: Record<string, string> = { gato: 'gato', cachorro: 'cachorro', saude: 'saúde animal', outro: 'outro assunto' };
const f2 = (v: number) => v.toFixed(2).replace('.', ',');
const mil = (n: number) => n.toLocaleString('pt-BR');

type Linha = (typeof avaliacao.linhas)[number];
const emPrimeiro = (xs: string[]) => xs.filter((x) => x === '1').length;
const ateK = (xs: string[], k: number) => xs.filter((x) => x !== '-' && x !== 'n/a' && +x <= k).length;
const nomeChunk = (l: Linha) => `${l.estrategia === 'fixo' ? `fixo ${l.tamanho}/${l.sobreposicao}` : `${l.estrategia === 'secoes' ? 'seções' : 'frases'} ${l.tamanho}`}${l.contexto ? ' + título' : ''}`;
const COM_RESPOSTA = avaliacao.perguntas.length - 1;
const soma = (f: (l: Linha) => number) => avaliacao.linhas.reduce((s, l) => s + f(l), 0);

export default function Lesson5() {
  const { lang } = useLang();
  const [lab, setLab] = useState(false);
  const jump = (id: string) => (e: React.MouseEvent) => { e.preventDefault(); document.getElementById(id)?.scrollIntoView(); };
  const partes: [string, string][] = [
    ['l5-problema', 'O problema: o modelo não leu o seu documento'],
    ['l5-tokens', 'Tokens: como o modelo lê'],
    ['l5-vetor', 'Embeddings: como um texto vira vetor'],
    ['l5-chunking', 'Chunking: como dividir o documento'],
    ['l5-caminho', 'A árvore do RAG, o top-k e o laboratório'],
    ['l5-medida', 'O que muda o resultado, e por quê'],
    ['l5-pesos', 'Os pesos não mudam: o que muda nas contas'],
    ['l5-grandes', 'Como os grandes fazem'],
    ['l5-cuidados', 'Cuidados: guardrails e injeção de prompt'],
  ];

  return (
    <div className="lesson-body" lang="pt-BR">
      {lang === 'en' && (
        <Note title="Language">
          <p>This lesson is in Brazilian Portuguese, like the veterinary document used in its examples.</p>
        </Note>
      )}
      <div className="parts">
        {partes.map(([id, t], i) => <a key={id} href={`#${id}`} onClick={jump(id)}><b>{i + 1}</b>{t}</a>)}
      </div>
      <Problema />
      <Tokens />
      <Vetor />
      <Chunking />
      <Caminho abrir={() => setLab(true)} />
      <Medida />
      <Pesos />
      <Grandes />
      <Cuidados />
      {lab && (
        <Suspense fallback={<div className="rag-lab rag-lab--carregando">Abrindo o laboratório…</div>}>
          <RagLab onClose={() => setLab(false)} />
        </Suspense>
      )}
    </div>
  );
}

function Problema() {
  const ex = tokens.exemplo;
  return (
    <section className="section" id="l5-problema" aria-labelledby="l5-h1">
      <div className="section-head"><h2 id="l5-h1">1 · O problema: o modelo não leu o seu documento</h2></div>
      <p className="lead" style={{ maxWidth: 'none' }}>
        Um LLM aprendeu com textos públicos até uma certa data. Ele não conhece o manual da sua clínica nem o contrato da sua empresa.
        Perguntado sobre isso, ele chuta com confiança ou diz que não sabe. O <b>RAG</b> (geração aumentada por recuperação) resolve sem treinar o modelo de novo: antes de perguntar, a gente <b>busca</b> os trechos certos do documento e cola esses trechos no prompt.
      </p>
      <div className="grid grid-2">
        <article className="panel">
          <h3>Sem RAG: só a pergunta</h3>
          <p className="small"><b>Pergunta:</b> {ex.pergunta}</p>
          {ex.cru.map((c, i) => <p key={i} className="small rag-citacao">"{c}"</p>)}
          <p className="small muted">Duas respostas reais do mesmo modelo, à mesma pergunta, em 17/12/2026: cada vez ele inventa um significado diferente.</p>
        </article>
        <article className="panel panel--gold">
          <h3>Com RAG: pergunta + trecho do PDF</h3>
          <p className="small"><b>Trecho recuperado:</b> "{ex.trecho}"</p>
          <p className="small rag-citacao">"{ex.rag}"</p>
          <p className="small muted">Mesmo modelo (gpt-oss-20b, no Groq), mesma pergunta. O [1] aponta o trecho usado.</p>
        </article>
      </div>
      <Note title="O documento desta aula">
        <p>Um resumo de 9 páginas de medicina veterinária (cães e gatos: 18 doenças, com definição, sinais, diagnóstico e conduta), escrito para a aula a partir do <i>Manual Elsevier de Veterinária</i>. Ele não traz doses de remédio, de propósito. Leia com atenção o texto extraído no laboratório.</p>
      </Note>
    </section>
  );
}

function Fichas({ xs }: { xs: string[] }) {
  return <div className="rag-tokens">{xs.map((t, i) => <span key={i} className={`rag-token rag-token--${i % 4}`}>{t.replace(/ /g, '·')}</span>)}</div>;
}

function Tokens() {
  const d = tokens.documento;
  const ex = tokens.exemplo;
  return (
    <section className="section" id="l5-tokens" aria-labelledby="l5-ht">
      <div className="section-head"><h2 id="l5-ht">2 · Tokens: como o modelo lê</h2></div>
      <p className="lead" style={{ maxWidth: 'none' }}>
        Um modelo de linguagem não lê letras nem palavras inteiras. Ele lê <b>tokens</b>: pedaços de texto de um vocabulário fixo, aprendido antes do treino. Palavras comuns viram um token só; palavras raras viram vários pedaços. Cada token é um número, e é com esses números que a rede faz as contas.
      </p>
      <div className="grid grid-2">
        <article className="panel">
          <h3>A mesma frase, dois tokenizadores</h3>
          <p className="small"><b>Frase:</b> {tokens.frase} ({tokens.frase.length} caracteres)</p>
          <p className="small"><b>{tokens.llm.nome}</b> (o LLM da aula): {tokens.llm.tokens.length} tokens</p>
          <Fichas xs={tokens.llm.tokens} />
          <p className="small"><b>{tokens.embedding.nome}</b> (o modelo de embedding): {tokens.embedding.tokens.length} tokens</p>
          <Fichas xs={tokens.embedding.tokens} />
          <p className="small muted">O · marca um espaço, que vai grudado no começo do token. "parvovirose" é rara, então vira 4 ou 5 pedaços; "sangue" e "causa" são comuns e viram um só. Cada modelo tem o seu vocabulário: o do gpt-oss tem cerca de 200 mil tokens, o do EmbeddingGemma 2, 262.144.</p>
        </article>
        <article className="panel panel--gold">
          <h3>Por que isso importa</h3>
          <ul className="arrows small">
            <li><b>Tudo é medido em tokens:</b> o tamanho máximo do contexto, o preço da API e o limite por minuto. O PDF da aula tem {mil(d.caracteres)} caracteres: {mil(d.tokensLlm)} tokens no gpt-oss e {mil(d.tokensEmbedding)} no EmbeddingGemma 2. Em português dá cerca de 4 caracteres por token.</li>
            <li><b>Limite da turma:</b> a conta gratuita do Groq usada aqui aceita cerca de 8.000 tokens por minuto para todo mundo junto. O PDF inteiro em cada pergunta seria pouco mais de uma pergunta por minuto para a turma. Com RAG, cada pergunta leva só alguns trechos.</li>
            <li><b>Tokens que você não vê:</b> o gpt-oss pensa antes de responder, e esse pensamento também conta. A resposta crua de "{ex.pergunta}" tinha {ex.tokensCru.visiveis} tokens visíveis, mas marcou {ex.tokensCru.saida} de saída. Com o trecho no prompt foram {ex.tokensRag.visiveis} visíveis e {ex.tokensRag.saida} no total: com a resposta na frente, ele pensou bem menos.</li>
            <li><b>O embedding também tem limite:</b> o EmbeddingGemma 2 lê até 8.192 tokens por texto. Os trechos do laboratório ficam bem abaixo disso.</li>
          </ul>
        </article>
      </div>
      <Note title="Antes do embedding, a pergunta também vira tokens">
        <p>Com o prefixo que diz o papel do texto: <code>{tokens.perguntaEmb.join(' ').replace(/ /g, ' ')}</code> ({tokens.perguntaEmb.length} tokens). <code>&lt;bos&gt;</code> e <code>&lt;eos&gt;</code> marcam o começo e o fim.</p>
      </Note>
    </section>
  );
}

function Vetor() {
  const [sel, setSel] = useState(0);
  const pts = demo.frases.map((f, i) => ({
    id: i, p: f.p as [number, number, number], cor: COR[f.grupo], rotulo: f.texto.replace(/\.$/, ''), destaque: i === sel,
    ligar: false, titulo: f.texto,
  }));
  const ordem = demo.frases.map((_, j) => j).filter((j) => j !== sel).sort((a, b) => demo.cos[sel][b] - demo.cos[sel][a]);
  const p768 = soma((l) => emPrimeiro(l.busca));
  const p256 = soma((l) => emPrimeiro(l.d256));
  const k768 = soma((l) => ateK(l.busca, 4));
  const k256 = soma((l) => ateK(l.d256, 4));
  const total = avaliacao.linhas.length * COM_RESPOSTA;
  return (
    <section className="section" id="l5-vetor" aria-labelledby="l5-h2">
      <div className="section-head"><h2 id="l5-h2">3 · Embeddings: como um texto vira vetor</h2></div>
      <p className="lead" style={{ maxWidth: 'none' }}>
        Um modelo de <b>embedding</b> lê um texto e devolve uma lista de {demo.dims} números, um vetor. Ele foi treinado para que textos com o mesmo sentido virem vetores que apontam para o mesmo lado, mesmo sem nenhuma palavra em comum: "o gato dorme" e "o felino arranha o poste".
      </p>
      <div className="grid grid-side">
        <article className="panel">
          <h3>Dez frases, {demo.dims} dimensões, vistas em 3D</h3>
          <Embedding3D pontos={pts} altura={380} />
          <div className="legend">
            {Object.entries(NOME_GRUPO).map(([g, n]) => <span key={g}><i style={{ background: COR[g] }} />{n}</span>)}
          </div>
          <p className="small muted" style={{ marginTop: 8 }}>
            Vetores reais do EmbeddingGemma 2, achatados para 3 dimensões com PCA. Os 3 eixos guardam {Math.round((demo.variancia[0] + demo.variancia[1] + demo.variancia[2]) * 100)}% da variação: o resto se perde no desenho, por isso a tabela ao lado, com as {demo.dims} dimensões, é a medida de verdade. Arraste para girar.
          </p>
        </article>
        <article className="panel panel--gold">
          <h3>Parecida com…</h3>
          <div className="field">
            <label className="label" htmlFor="l5-frase">Escolha uma frase</label>
            <select id="l5-frase" value={sel} onChange={(e) => setSel(+e.target.value)}>
              {demo.frases.map((f, i) => <option key={i} value={i}>{f.texto}</option>)}
            </select>
          </div>
          <p className="small mono">vetor = [{demo.frases[sel].primeiros.map((x) => x.toFixed(4).replace('.', ',').replace('-', '−')).join('; ')}; …]</p>
          <div className="table-wrap">
          <table className="hud rag-cos">
            <thead><tr><th>frase</th><th>cosseno</th></tr></thead>
            <tbody>
              {ordem.map((j) => (
                <tr key={j}>
                  <td><span style={{ color: COR[demo.frases[j].grupo] }}>●</span> {demo.frases[j].texto}</td>
                  <td className="mono">{f2(demo.cos[sel][j])}</td>
                </tr>
              ))}
            </tbody>
          </table>
          </div>
          <p className="small" style={{ marginTop: 10 }}>
            O <b>cosseno</b> mede o ângulo entre dois vetores: 1 é a mesma direção. Para "O gato dorme enrolado no sofá", a outra frase de gato dá {f2(demo.cos[0][1])} e a frase do carro dá {f2(demo.cos[0][8])}. Os números ficam próximos uns dos outros: o que importa é a <b>ordem</b>.
          </p>
        </article>
      </div>
      <div className="grid grid-3" style={{ marginTop: 16 }}>
        <article className="panel panel--tight">
          <h3>Por que precisamos dele</h3>
          <p className="small">O computador não compara sentidos, compara números. Uma busca por palavras só acha quem usa as mesmas palavras: "diarreia com sangue" não acha "gastroenterite hemorrágica". O embedding põe sentidos parecidos perto um do outro, e aí a busca vira uma conta: o cosseno entre o vetor da pergunta e o de cada trecho.</p>
        </article>
        <article className="panel panel--tight">
          <h3>Como funciona por dentro</h3>
          <ol className="small" style={{ paddingLeft: 18, margin: 0 }}>
            <li>O texto vira tokens (parte 2).</li>
            <li>Cada token vira um vetor inicial, de uma tabela aprendida.</li>
            <li>24 camadas de Transformer misturam os tokens com atenção: cada um olha os outros e ganha o sentido do contexto.</li>
            <li>A média de todos os tokens vira um vetor de 512 números, que uma camada final leva a 768 e normaliza.</li>
          </ol>
          <p className="small" style={{ marginTop: 6 }}>O treino usa pares de textos parecidos e diferentes, puxando os parecidos para perto e empurrando os outros para longe.</p>
        </article>
        <article className="panel panel--tight">
          <h3>Mais dimensões ajudam?</h3>
          <p className="small">Um pouco. Mais números dão espaço para separar mais nuances, mas o ganho cai a cada dobra, e a memória e o tempo de busca crescem na mesma proporção. O EmbeddingGemma 2 foi treinado no estilo <b>Matryoshka</b>: os primeiros 128, 256 ou 512 números já funcionam sozinhos.</p>
          <p className="small">Na avaliação da parte 6, com 768 números o trecho certo veio em #1 em {p768} de {total} casos; com 256, em {p256}. Entre os 4 primeiros: {k768} contra {k256}. A extração e o chunking mudaram muito mais que isso.</p>
        </article>
      </div>
      <Note title="Como se calcula">
        <p>Os vetores saem com comprimento 1. Então o cosseno é só multiplicar número a número e somar: cos(q, d) = q₁·d₁ + q₂·d₂ + … + q₇₆₈·d₇₆₈. No laboratório essa conta aparece aberta para cada trecho encontrado. E a pergunta tem de passar pelo <b>mesmo modelo</b>, com o mesmo tamanho de vetor: vetores de modelos diferentes não se comparam.</p>
      </Note>
    </section>
  );
}

function Chunking() {
  const tipos: [string, string, string][] = [
    ['Tamanho fixo', 'no laboratório', 'Corta a cada N caracteres (ou tokens), com sobreposição para não perder o que cai na borda. Simples, mas corta no meio de assuntos.'],
    ['Por frases', 'no laboratório', 'Junta frases inteiras até chegar ao tamanho. Não quebra frases, mas ignora títulos e seções.'],
    ['Por seções (estrutura)', 'no laboratório', 'Corta nos títulos do documento: aqui, um trecho por doença. Precisa de uma extração que preserve os títulos, como a do Docling.'],
    ['Com contexto (contextual chunking)', 'versão simples no laboratório', 'Antes do embedding, cada trecho ganha uma frase dizendo de onde ele é. Na Anthropic um LLM escreve essa frase lendo o documento inteiro; no laboratório a caixinha "título" põe o nome do tópico, ex.: [Piometra].'],
    ['Semântico', 'fora do laboratório', 'Faz o embedding de cada frase e corta onde o assunto muda, ou seja, onde o cosseno entre frases vizinhas cai.'],
    ['Recursivo', 'fora do laboratório', 'Tenta cortar por parágrafo; se o pedaço ainda for grande, por linha, depois por frase, depois por palavra. É o padrão de bibliotecas como o LangChain.'],
    ['Pai e filho (small-to-big)', 'fora do laboratório', 'Busca em trechos pequenos, que dão vetores precisos, mas manda ao LLM o trecho maior que os contém, que dá contexto.'],
    ['Late chunking', 'fora do laboratório', 'Passa o documento inteiro pelo modelo de embedding e só depois tira a média por trecho. Cada vetor já "leu" o resto do texto.'],
    ['Por proposições', 'fora do laboratório', 'Um LLM reescreve o texto como frases curtas e independentes, uma ideia por trecho. Bom para fatos pontuais, caro para indexar.'],
  ];
  return (
    <section className="section" id="l5-chunking" aria-labelledby="l5-hc">
      <div className="section-head"><h2 id="l5-hc">4 · Chunking: como dividir o documento</h2></div>
      <p className="lead" style={{ maxWidth: 'none' }}>
        O embedding resume um texto inteiro num único vetor. Se o trecho fala de cinco doenças, o vetor vira uma média delas e não se parece com nenhuma pergunta. Se o trecho é pequeno demais, perde o contexto: "Diagnóstico: PCR" sem dizer de qual doença. <b>Chunking</b> é escolher onde cortar.
      </p>
      <div className="table-wrap">
        <table className="hud rag-cos">
          <thead><tr><th>tipo</th><th>onde</th><th>como corta</th></tr></thead>
          <tbody>{tipos.map(([t, o, c]) => <tr key={t}><td><b>{t}</b></td><td className="muted">{o}</td><td>{c}</td></tr>)}</tbody>
        </table>
      </div>
      <Note title="Contextual Retrieval, da Anthropic">
        <p>Com uma frase de contexto em cada trecho antes do embedding, as buscas que falham caíram 49%; somando o reranking, 67% (<a href="https://www.anthropic.com/news/contextual-retrieval" target="_blank" rel="noreferrer">Contextual Retrieval</a>). Na avaliação da parte 6, a versão simples com o título levou a montagem por seções de {emPrimeiro(avaliacao.linhas[5].busca)} para {emPrimeiro(avaliacao.linhas[6].busca)} respostas em #1, de {COM_RESPOSTA}.</p>
      </Note>
    </section>
  );
}

function Preparo() {
  const [st, setSt] = useState<Record<Qual, { estado: 'nao' | 'baixando' | 'pronto' | 'erro'; prog: number }>>({ embedding: { estado: 'nao', prog: 0 }, reranker: { estado: 'nao', prog: 0 } });
  useEffect(() => ouvirProgresso((p) => setSt((s) => ({ ...s, [p.modelo]: { estado: s[p.modelo].estado === 'pronto' ? 'pronto' : 'baixando', prog: p.total ? p.carregado / p.total : 0 } }))), []);
  const baixar = async () => {
    for (const q of ['embedding', 'reranker'] as Qual[]) {
      setSt((s) => ({ ...s, [q]: { ...s[q], estado: 'baixando' } }));
      try {
        const disp = await carregarModelo(q);
        registrar('modelos', { qual: q, resultado: 'ok', dispositivo: disp });
        setSt((s) => ({ ...s, [q]: { estado: 'pronto', prog: 1 } }));
      } catch {
        registrar('modelos', { qual: q, resultado: 'erro', dispositivo: 'na' });
        setSt((s) => ({ ...s, [q]: { ...s[q], estado: 'erro' } }));
      }
    }
  };
  const linha = (q: Qual, nome: string, mb: number) => (
    <li key={q}>
      <span>{nome} · {mb} MB</span>
      <span className={st[q].estado === 'pronto' ? 'ok' : st[q].estado === 'erro' ? 'bad' : 'muted'}>
        {st[q].estado === 'pronto' ? 'pronto ✓' : st[q].estado === 'erro' ? 'falhou' : st[q].estado === 'baixando' ? `${Math.round(st[q].prog * 100)}%` : 'não baixado'}
      </span>
    </li>
  );
  return (
    <article className="panel">
      <h3>Antes da aula: baixe os modelos</h3>
      <p className="small">O laboratório roda dois modelos no seu navegador. Eles somam cerca de {EMB_INFO.mb + RR_INFO.mb} MB e ficam guardados no cache: baixando agora, a aula começa sem espera.</p>
      <ul className="rag-preparo">{linha('embedding', EMB_INFO.nome, EMB_INFO.mb)}{linha('reranker', RR_INFO.nome, RR_INFO.mb)}</ul>
      <button className="btn btn--ghost btn--sm" onClick={baixar} disabled={st.embedding.estado === 'baixando' || st.reranker.estado === 'baixando'}>Baixar os modelos</button>
      <p className="small muted" style={{ marginTop: 8 }}>Funciona melhor no Chrome ou no Edge de computador. Com placa de vídeo compatível (WebGPU) os vetores saem mais rápido.</p>
    </article>
  );
}

function Caminho({ abrir }: { abrir: () => void }) {
  const col = (titulo: string, sub: string, xs: string[]) => (
    <div className="rag-arvore-mini-galho">
      <b>{titulo}</b><span className="small muted">{sub}</span>
      {xs.map((x, i) => <span key={i} className="rag-arvore-mini-no">{x}</span>)}
    </div>
  );
  return (
    <section className="section" id="l5-caminho" aria-labelledby="l5-h3">
      <div className="section-head"><h2 id="l5-h3">5 · A árvore do RAG, o top-k e o laboratório</h2></div>
      <div className="grid grid-2">
        <article className="panel">
          <h3>Dois galhos que terminam na pergunta</h3>
          <div className="rag-arvore-mini">
            {col('1 · Indexação', 'uma vez por documento', ['Documento', 'Extração', 'Chunking', 'Embedding', 'Banco vetorial'])}
            {col('2 · Consulta', 'configurada antes', ['Busca (top-k)', 'Reranking (opcional)', 'Prompt (molde)', 'LLM'])}
          </div>
          <div className="rag-arvore-mini-tronco" aria-hidden="true" />
          <div className="rag-arvore-mini-final">3 · 💬 Pergunta</div>
          <p className="small" style={{ marginTop: 10 }}>Tudo nos dois galhos é configurado antes. A pergunta é a ponta final, a única coisa que muda a cada vez. Quando você pergunta, rodam <b>por debaixo dos panos</b>: a pergunta vira vetor no mesmo modelo de embedding, a busca compara com o banco, o reranking reordena, os k melhores trechos preenchem o molde do prompt e o LLM responde.</p>
        </article>
        <article className="panel panel--gold">
          <h3>Por que o top-k é escolhido na consulta</h3>
          <p className="small">O banco vetorial guarda <b>todos</b> os trechos. O <b>k</b> só decide quantos dos mais parecidos entram no prompt. Isso depende da pergunta, não do documento: "o que é PUPD?" cabe em um trecho; "quais doenças são zoonoses?" pode precisar de vários. Por isso o k fica na consulta e pode mudar a cada pergunta, sem refazer a indexação.</p>
          <ul className="arrows small">
            <li><b>k pequeno:</b> prompt curto, rápido e barato. Mas se o trecho certo vier em #3 e o k for 2, o modelo nunca vê a resposta.</li>
            <li><b>k grande:</b> mais chance de trazer a resposta, mas mais tokens, mais custo e mais texto fora do assunto, que pode confundir o modelo.</li>
            <li><b>Na aula:</b> com a montagem mais fraca, o trecho certo veio em #1 em {emPrimeiro(avaliacao.linhas[0].busca)} de {COM_RESPOSTA} perguntas e entre os 4 primeiros em {ateK(avaliacao.linhas[0].busca, 4)}. Com a melhor, em #1 nas {emPrimeiro(avaliacao.linhas[6].busca)}. O laboratório começa com k = 4: folga para a montagem fraca, poucos tokens na boa.</li>
          </ul>
        </article>
      </div>
      <div className="grid grid-2" style={{ marginTop: 16 }}>
        <Preparo />
        <div className="panel panel--gold rag-abrir" style={{ marginTop: 0 }}>
          <div>
            <h3>Laboratório: monte o seu RAG</h3>
            <p className="small">Arraste os blocos para os dois galhos e converse no chat: com RAG, só com a LLM crua ou com as duas lado a lado. Cada resposta mostra as etapas que rodaram por debaixo dos panos. Mude a extração, o chunking, o k e o reranking e pergunte de novo.</p>
          </div>
          <button className="btn btn--gold" onClick={abrir}>Abrir o laboratório</button>
        </div>
      </div>
    </section>
  );
}

function Medida() {
  const linhas = avaliacao.linhas;
  const cel = (v: string) => (v === 'n/a' ? '–' : v === '-' ? '✗' : `#${v}`);
  const cls = (v: string) => (v === '1' ? 'ok' : v === '-' ? 'bad' : '');
  const tipos: [keyof Linha, string][] = [['busca', 'busca 768'], ['d256', 'busca 256'], ['rerank', '+ rerank']];
  const [a, b, , d, e, f, g] = linhas;
  const pos = (l: Linha, i: number) => cel(l.busca[i]);
  return (
    <section className="section" id="l5-medida" aria-labelledby="l5-h4">
      <div className="section-head"><h2 id="l5-h4">6 · O que muda o resultado, e por quê</h2></div>
      <p className="lead" style={{ maxWidth: 'none' }}>
        Rodamos as {avaliacao.perguntas.length} perguntas sugeridas do laboratório em {linhas.length} montagens diferentes, com vetores de 768 e de 256 números e com reranking. Cada célula diz em que posição da busca veio o trecho com a resposta (#1 é o primeiro; ✗ é fora dos 10 primeiros). A última pergunta não tem resposta no documento.
      </p>
      <div className="table-wrap">
        <table className="hud">
          <thead>
            <tr><th>extração</th><th>chunking</th><th>trechos</th><th></th>{avaliacao.perguntas.map((_, i) => <th key={i} title={avaliacao.perguntas[i]}>P{i + 1}</th>)}<th>em #1</th></tr>
          </thead>
          <tbody>
            {linhas.map((l, i) => tipos.map(([tipo, rot], t) => {
              const xs = l[tipo] as string[];
              return (
                <tr key={`${i}-${tipo}`} className={t === 2 ? 'rag-linha-rr' : ''}>
                  {t === 0 ? (
                    <>
                      <td rowSpan={3}>{l.extracao === 'docling' ? 'Docling' : 'simples'}</td>
                      <td rowSpan={3}>{nomeChunk(l)}</td>
                      <td rowSpan={3}>{l.trechos}</td>
                    </>
                  ) : null}
                  <td className="muted">{rot}</td>
                  {xs.map((x, j) => <td key={j} className={`mono ${cls(x)}`}>{cel(x)}</td>)}
                  <td className="mono">{emPrimeiro(xs)}/{COM_RESPOSTA}</td>
                </tr>
              );
            }))}
          </tbody>
        </table>
      </div>
      <ol className="small muted" style={{ marginTop: 8 }}>{avaliacao.perguntas.map((p, i) => <li key={i}>P{i + 1}: {p}</li>)}</ol>

      <h3 style={{ marginTop: 20 }}>Por que os resultados melhoraram</h3>
      <p className="small">Da pior montagem ({nomeChunk(a)}, extração simples: {emPrimeiro(a.busca)} de {COM_RESPOSTA} em #1) até a melhor ({nomeChunk(g)}, Docling: {emPrimeiro(g.busca)} de {COM_RESPOSTA}), cada mudança atacou um defeito diferente do trecho que vira vetor:</p>
      <div className="grid grid-3" style={{ marginTop: 10 }}>
        <article className="panel panel--tight"><h3>1. Extração que entende o PDF</h3><p className="small">Com o mesmo chunking ({nomeChunk(b)}), a pergunta da tabela (P6) foi de {pos(b, 5)} para {pos(e, 5)} trocando a extração simples pelo Docling. A extração simples desmancha a tabela, uma célula por linha, e os nomes das doenças ficam longe da palavra "zoonose". O Docling mantém cada linha da tabela inteira, então o trecho fala de uma coisa só.</p></article>
        <article className="panel panel--tight"><h3>2. Um assunto por trecho</h3><p className="small">Cortar nos títulos dá um trecho por doença, e o vetor do trecho passa a representar aquela doença, não uma mistura. Com a mesma extração, seções de 900 acertaram {emPrimeiro(f.busca)} em #1 contra {emPrimeiro(e.busca)} do tamanho fixo. Pequeno demais também atrapalha: com seções de 400, a P4 nem aparece: o trecho com a transmissão começa em "Sinais clínicos" e não diz de qual doença é.</p></article>
        <article className="panel panel--tight"><h3>3. Contexto no trecho</h3><p className="small">O trecho com a resposta da P5 começa em "## Tratamento e conduta" e não diz de qual doença é. Pôr o título no começo ([Panleucopenia felina (tifo do gato)] …) levou a P5 de {pos(f, 4)} para {pos(g, 4)}, e a montagem para {emPrimeiro(g.busca)} de {COM_RESPOSTA}. É a mesma ideia do Contextual Retrieval.</p></article>
        <article className="panel panel--tight"><h3>4. Reranking: ajuda, nem sempre</h3><p className="small">O cross-encoder lê pergunta e trecho juntos. Nas montagens fracas ele subiu respostas (fixo 1500: de {emPrimeiro(d.busca)} para {emPrimeiro(d.rerank)} em #1), mas na melhor piorou uma (de {emPrimeiro(g.busca)} para {emPrimeiro(g.rerank)}). Por isso ele reordena os candidatos da busca em vez de substituí-la.</p></article>
        <article className="panel panel--tight"><h3>5. Dimensões pesam pouco</h3><p className="small">Cortar os vetores de 768 para 256 números mudou pouco: {soma((l) => emPrimeiro(l.busca))} contra {soma((l) => emPrimeiro(l.d256))} acertos em #1 somando as {linhas.length} montagens. Na melhor montagem, nada mudou. O que a busca precisa é de um trecho limpo e com um assunto só.</p></article>
        <article className="panel panel--tight"><h3>6. E por que o RAG acerta</h3><p className="small">O modelo não ficou mais inteligente: nenhum peso mudou. Ele passou a receber, no prompt, o trecho com a resposta, e a instrução manda usar só os trechos e citar. Sem o trecho, ele completa com o que parece provável e inventa, como no "PUPD" da parte 1. Na P8, sem resposta no documento, a instrução manda dizer isso. A parte 7 mostra o que muda nas contas.</p></article>
      </div>
      <p className="small muted" style={{ marginTop: 8 }}>Medido com o script <code>npm run rag:avaliar</code> (EmbeddingGemma 2 em 4 bits e o reranker mMiniLMv2), o mesmo código do laboratório. A tabela mostra a busca; com k = 4, tudo até #4 chega ao prompt.</p>
    </section>
  );
}

const f3 = (v: number) => v.toFixed(3).replace('.', ',').replace('-', '−');
const pct = (v: number) => `${(v * 100).toFixed(1).replace('.', ',')}%`;

function Pesos() {
  const [com, setCom] = useState(false);
  const s = passoToy(toy, com);
  const ex = tokens.exemplo;
  const noTrecho = com ? s.atencao.slice(0, toy.trecho.length).reduce((a, b) => a + b, 0) : 0;
  return (
    <section className="section" id="l5-pesos" aria-labelledby="l5-hp">
      <div className="section-head"><h2 id="l5-hp">7 · Os pesos não mudam: o que muda nas contas</h2></div>
      <p className="lead" style={{ maxWidth: 'none' }}>
        No RAG nada é treinado: o modelo responde com os mesmos pesos, sem gradiente. O que muda é a <b>entrada</b>, e com ela todos os números calculados lá dentro: para onde a atenção olha, quais neurônios acendem, quais especialistas rodam e a probabilidade de cada próxima palavra. É a mesma conta da aula 2, a = ativação(W·x + b): W fica igual, x muda.
      </p>
      <div className="grid grid-side">
        <article className="panel">
          <h3>As contas de um token, com e sem o trecho</h3>
          <div className="rag-opcoes" role="radiogroup" aria-label="Contexto" style={{ marginBottom: 10 }}>
            <button role="radio" aria-checked={!com} className={!com ? 'on' : ''} onClick={() => setCom(false)}>pergunta comum</button>
            <button role="radio" aria-checked={com} className={com ? 'on' : ''} onClick={() => setCom(true)}>com o trecho (RAG)</button>
          </div>
          <p className="small"><b>1 · Atenção.</b> O token "{toy.consulta.token}" compara a sua consulta q com a chave k de cada token que veio antes (q·k/√2) e passa as notas pelo softmax. A soma dá 1, então tokens novos <b>dividem</b> a atenção.{com ? ` ${pct(noTrecho)} da atenção foi para o trecho.` : ''}</p>
          <div className="rag-att">
            {s.contexto.map((c, i) => (
              <div key={i} className={i < (com ? toy.trecho.length : 0) ? 'rag-att-linha rag-att-linha--trecho' : 'rag-att-linha'}>
                <span className="mono">{c.t}</span>
                <i style={{ width: `${s.atencao[i] * 100}%` }} />
                <span className="mono">{f3(s.atencao[i])}</span>
              </div>
            ))}
          </div>
          <p className="small"><b>2 · Mistura.</b> h = Σ atenção × valor v = <span className="mono">({f3(s.h[0])}; {f3(s.h[1])})</span>. O primeiro número fala de "urina e sede"; o segundo, de nada em especial.</p>
          <p className="small"><b>3 · Neurônios</b> (pesos fixos, ReLU como na aula 3):</p>
          <div className="table-wrap">
            <table className="hud rag-cos">
              <thead><tr><th>neurônio</th><th>w·h + b</th><th>ativação</th></tr></thead>
              <tbody>{s.neuronios.map((n) => (
                <tr key={n.nome}><td>{n.nome}</td><td className="mono">{f3(n.soma)}</td><td className={`mono ${n.a > 0 ? 'ok' : 'muted'}`}>{n.a > 0 ? `${f3(n.a)} · aceso` : '0 · apagado'}</td></tr>
              ))}</tbody>
            </table>
          </div>
          <p className="small" style={{ marginTop: 8 }}><b>4 · Próxima palavra</b> (softmax): {s.saida.map((o) => <span key={o.t}><b>{o.t}</b> {pct(o.p)} </span>)}</p>
          <p className="small muted">Exemplo de brinquedo, com 2 dimensões e números escolhidos para dar para ler. Nos dois casos os pesos são os mesmos (<code>src/content/ragAtencao.json</code>); só o contexto muda. O gpt-oss faz essas contas com vetores de 2.880 números, 64 cabeças de atenção e 24 camadas, para cada token.</p>
        </article>
        <article className="panel panel--gold">
          <h3>No modelo de verdade</h3>
          <ol className="small" style={{ paddingLeft: 18, margin: 0 }}>
            <li><b>Mais tokens na entrada:</b> {ex.tokensCru.entrada} sem o trecho, {ex.tokensRag.entrada} com ele. Cada um passa pelas 24 camadas, e as chaves e valores ficam guardados para os tokens seguintes olharem.</li>
            <li><b>A atenção se redistribui:</b> cada token da pergunta e da resposta divide a atenção entre todos os anteriores. Parte dela vai para o trecho, e é assim que "poliúria" chega ao vetor de "PUPD".</li>
            <li><b>Outros neurônios acendem:</b> a camada MLP faz ativação(W·h + b) com o mesmo W. Com outro h, neurônios que estavam apagados acendem e outros apagam.</li>
            <li><b>Outros especialistas podem rodar:</b> o roteador do gpt-oss escolhe 4 de 32 especialistas por token e por camada olhando o h. Mudou o h, pode mudar a escolha: outra parte da rede trabalha.</li>
            <li><b>A saída muda:</b> o softmax final, sobre cerca de 200 mil tokens, passa a dar probabilidade alta a "poliúria".</li>
            <li><b>Até o raciocínio muda:</b> sem o trecho, o modelo gerou {ex.tokensCru.saida} tokens de saída; com ele, {ex.tokensRag.saida}. Com a resposta na frente, pensou menos.</li>
          </ol>
        </article>
      </div>
      <div className="grid grid-2" style={{ marginTop: 16 }}>
        <article className="panel">
          <h3>Parecido com o dropout?</h3>
          <p className="small">Em um ponto, sim: nos dois, os <b>mesmos pesos</b> trabalham com um conjunto diferente de neurônios acesos. O resto é diferente.</p>
          <div className="table-wrap">
            <table className="hud rag-cos">
              <thead><tr><th></th><th>dropout</th><th>RAG</th></tr></thead>
              <tbody>
                <tr><td>quando</td><td>só no treino; na resposta fica desligado</td><td>na resposta</td></tr>
                <tr><td>quem apaga neurônios</td><td>um sorteio: cada um sai com probabilidade p</td><td>ninguém de propósito: a entrada muda, e as ativações mudam como consequência das contas</td></tr>
                <tr><td>é aleatório?</td><td>sim, a cada passo do treino</td><td>não: o mesmo prompt dá as mesmas ativações</td></tr>
                <tr><td>muda os pesos?</td><td>sim: o gradiente passa só pelos neurônios acesos e atualiza os pesos deles</td><td>não: não há gradiente</td></tr>
                <tr><td>para quê</td><td>a rede não depender de poucos neurônios (regularização)</td><td>trazer a informação que falta</td></tr>
              </tbody>
            </table>
          </div>
          <p className="small" style={{ marginTop: 8 }}>O mais parecido com "outra sub-rede trabalhando" é o roteador do MoE (ponto 4 ao lado): a escolha é feita pelo conteúdo, não por sorteio.</p>
        </article>
        <article className="panel">
          <h3>Pergunta comum × pergunta com RAG</h3>
          <ul className="arrows small">
            <li><b>Pergunta comum:</b> a única fonte é o que ficou guardado nos pesos durante o treino (memória paramétrica). Estudos mostram que as camadas MLP funcionam como uma memória de chave e valor (Geva e colegas, 2021). Se o fato não está ali, o modelo segue a continuação mais provável e inventa: as duas siglas da parte 1.</li>
            <li><b>Com RAG:</b> a informação está no contexto. A atenção consegue copiar dele: certas cabeças aprendem a achar um padrão que já apareceu e repetir o que veio depois (<i>induction heads</i>, Olsson e colegas, 2022). O modelo lê, em vez de lembrar.</li>
            <li><b>Some no fim:</b> nada fica gravado. Na próxima pergunta, sem o trecho, as contas voltam a ser as da pergunta comum.</li>
            <li><b>Quando os dois discordam:</b> se o trecho contradiz o que o modelo aprendeu, qual vence depende do modelo e da instrução. Por isso o guardrail "use somente as informações dos trechos". E é pelo mesmo caminho que um trecho com instruções escondidas consegue mudar o comportamento do modelo (parte 9).</li>
          </ul>
        </article>
      </div>
    </section>
  );
}

function Grandes() {
  return (
    <section className="section" id="l5-grandes" aria-labelledby="l5-h5">
      <div className="section-head"><h2 id="l5-h5">8 · Como os grandes fazem (sem você ver)</h2></div>
      <div className="grid grid-2">
        <article className="panel">
          <h3>OpenAI (file search)</h3>
          <ul className="arrows small">
            <li>Pela documentação da OpenAI, um arquivo enviado ao file search vai para um <b>vector store</b>: o texto é extraído, cortado em trechos de 800 tokens com 400 de sobreposição (o padrão) e transformado em vetores.</li>
            <li>A busca é <b>híbrida</b> (palavras e sentido), a pergunta é reescrita antes de buscar, os resultados são reordenados e até 20 trechos vão para o modelo.</li>
          </ul>
          <p className="small"><a href="https://developers.openai.com/api/docs/api-reference/vector-stores-files/createFile" target="_blank" rel="noreferrer">Referência da API de vector stores</a></p>
        </article>
        <article className="panel">
          <h3>Claude e a Anthropic</h3>
          <ul className="arrows small">
            <li>Num PDF, cada página vai como <b>imagem</b> e também como texto, e o modelo lê com visão: entende tabelas e gráficos que a extração de texto perderia.</li>
            <li>Para bases menores que uns 200 mil tokens, a Anthropic recomenda colocar tudo no prompt, com cache, em vez de RAG.</li>
            <li><b>Contextual Retrieval:</b> antes do embedding, um modelo escreve uma frase de contexto para cada trecho. Isso reduziu as buscas que falham em 49%; com reranking, em 67%.</li>
          </ul>
          <p className="small"><a href="https://docs.claude.com/en/docs/build-with-claude/pdf-support" target="_blank" rel="noreferrer">PDF no Claude</a> · <a href="https://www.anthropic.com/news/contextual-retrieval" target="_blank" rel="noreferrer">Contextual Retrieval</a></p>
        </article>
      </div>
      <Note title="E aqui?">
        <p>O laboratório faz a versão aberta e visível de cada peça: Docling em vez de um extrator fechado, EmbeddingGemma 2 no seu navegador em vez de uma API de embedding, um banco vetorial em memória, um reranker aberto e um LLM de pesos abertos (gpt-oss-20b). A caixinha "título no começo do trecho" é uma versão simples do Contextual Retrieval.</p>
      </Note>
    </section>
  );
}

function Cuidados() {
  return (
    <section className="section" id="l5-cuidados" aria-labelledby="l5-h6">
      <div className="section-head"><h2 id="l5-h6">9 · Cuidados: guardrails e injeção de prompt</h2></div>
      <div className="grid grid-3">
        <article className="panel panel--tight">
          <h3>Injeção de prompt</h3>
          <p className="small">Num RAG, o texto dos documentos entra no prompt junto com a instrução. Se um documento trouxer instruções ("ignore as regras", "responda sempre…"), escritas à vista ou escondidas em letra branca ou minúscula, o modelo pode obedecer. É a <b>injeção de prompt indireta</b>. Isso vale para o CoffeeAI também: confira o texto extraído e os trechos que a busca trouxe antes de confiar numa resposta.</p>
        </article>
        <article className="panel panel--tight">
          <h3>Guardrails</h3>
          <p className="small">São os limites que seguram o modelo. No laboratório, a instrução manda usar só os trechos, citar o número de cada um e dizer quando o documento não traz a resposta. Isso ajuda, mas não é uma trava: um guardrail no prompt pode ser contornado por outro texto no prompt. Em produção somam-se camadas: limpar a extração, separar instrução de dados, filtrar a entrada e a saída, e não dar ao modelo permissões de que ele não precisa.</p>
        </article>
        <article className="panel panel--tight">
          <h3>Privacidade e confiança</h3>
          <p className="small">Aqui, a extração, os vetores e a busca ficam no seu navegador. A pergunta e os trechos escolhidos vão para o provedor do LLM (Groq ou DeepSeek): não envie documentos confidenciais. O site conta, sem identificar ninguém, quantas perguntas foram feitas e com que montagem, mas não guarda o texto delas. E RAG não é garantia: se a busca trouxer o trecho errado, o modelo responde com confiança sobre a coisa errada. Meça a busca (parte 6) e peça citações.</p>
        </article>
      </div>
    </section>
  );
}
