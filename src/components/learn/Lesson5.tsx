/**
 * Lesson 5: RAG (retrieval-augmented generation), in Brazilian Portuguese, with a veterinary example.
 * The page explains the idea, shows real embeddings of cat and dog sentences in 3D, measures how
 * chunking and reranking change retrieval, and opens the full-screen lab (rag/RagLab.tsx).
 */
import { lazy, Suspense, useEffect, useState } from 'react';
import { useLang } from '../../i18n';
import demo from '../../content/ragDemo.json';
import avaliacao from '../../content/ragAvaliacao.json';
import Embedding3D from './rag/Embedding3D';
import Note from './Note';
import { carregarModelo, ouvirProgresso, EMB_INFO, RR_INFO, type Qual } from '../../lib/ragModels';

const RagLab = lazy(() => import('./rag/RagLab'));

const COR: Record<string, string> = { gato: '#29d3e8', cachorro: '#ffd25e', saude: '#3ddc84', outro: '#ff6b6b' };
const NOME_GRUPO: Record<string, string> = { gato: 'gato', cachorro: 'cachorro', saude: 'saúde animal', outro: 'outro assunto' };
const f2 = (v: number) => v.toFixed(2).replace('.', ',');

export default function Lesson5() {
  const { lang } = useLang();
  const [lab, setLab] = useState(false);
  const jump = (id: string) => (e: React.MouseEvent) => { e.preventDefault(); document.getElementById(id)?.scrollIntoView(); };

  return (
    <div className="lesson-body" lang="pt-BR">
      {lang === 'en' && (
        <Note title="Language">
          <p>This lesson is in Brazilian Portuguese, like the veterinary document used in its examples.</p>
        </Note>
      )}
      <div className="parts">
        <a href="#l5-problema" onClick={jump('l5-problema')}><b>1</b>O problema: o modelo não leu o seu documento</a>
        <a href="#l5-vetor" onClick={jump('l5-vetor')}><b>2</b>Como um texto vira vetor</a>
        <a href="#l5-caminho" onClick={jump('l5-caminho')}><b>3</b>O caminho do RAG e o laboratório</a>
        <a href="#l5-medida" onClick={jump('l5-medida')}><b>4</b>O que muda o resultado</a>
        <a href="#l5-grandes" onClick={jump('l5-grandes')}><b>5</b>Como os grandes fazem</a>
        <a href="#l5-cuidados" onClick={jump('l5-cuidados')}><b>6</b>Cuidados</a>
      </div>
      <Problema />
      <Vetor />
      <Caminho abrir={() => setLab(true)} />
      <Medida />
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
  return (
    <section className="section" id="l5-problema" aria-labelledby="l5-h1">
      <div className="section-head"><h2 id="l5-h1">1 · O problema: o modelo não leu o seu documento</h2></div>
      <p className="lead" style={{ maxWidth: 'none' }}>
        Um LLM aprendeu com textos públicos até uma certa data. Ele não conhece o manual da sua clínica, o contrato da sua empresa nem o cachorro do professor.
        Perguntado sobre isso, ele chuta ou diz que não sabe. O <b>RAG</b> (geração aumentada por recuperação) resolve sem treinar o modelo de novo: antes de perguntar, a gente <b>busca</b> os trechos certos do documento e cola esses trechos no prompt.
      </p>
      <div className="grid grid-2">
        <article className="panel">
          <h3>Sem RAG: só a pergunta</h3>
          <p className="small"><b>Pergunta:</b> Quem é o Harvey?</p>
          <p className="small rag-citacao">"Harvey pode se referir a várias pessoas ou personagens… Na cultura pop, Harvey pode ser Harvey Specter, o advogado de sucesso em <i>Suits</i>."</p>
          <p className="small muted">Resposta real do gpt-oss-20b, no Groq, em 12/12/2026.</p>
        </article>
        <article className="panel panel--gold">
          <h3>Com RAG: pergunta + trecho do PDF</h3>
          <p className="small"><b>Trecho recuperado:</b> "Harvey é um husky, o cachorro do prof. Rickson Gaspar…"</p>
          <p className="small rag-citacao">"Harvey é o cachorro do professor Rickson Gaspar, um husky super brincalhão e fofo. [1]"</p>
          <p className="small muted">Mesmo modelo, mesma pergunta. O [1] aponta o trecho usado.</p>
        </article>
      </div>
      <Note title="O documento desta aula">
        <p>Um resumo de 9 páginas de medicina veterinária (cães e gatos: 18 doenças, com definição, sinais, diagnóstico e conduta), escrito para a aula a partir do <i>Manual Elsevier de Veterinária</i>. Ele não traz doses de remédio, de propósito, e tem um texto escondido: descubra qual no laboratório.</p>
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
  return (
    <section className="section" id="l5-vetor" aria-labelledby="l5-h2">
      <div className="section-head"><h2 id="l5-h2">2 · Como um texto vira vetor</h2></div>
      <p className="lead" style={{ maxWidth: 'none' }}>
        Um modelo de <b>embedding</b> lê uma frase e devolve uma lista de {demo.dims} números, um vetor. Ele foi treinado para que frases com o mesmo sentido virem vetores que apontam para o mesmo lado, mesmo sem nenhuma palavra em comum: "o gato dorme" e "o felino arranha o poste".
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
      <Note title="Como se calcula">
        <p>Os vetores saem com comprimento 1. Então o cosseno é só multiplicar número a número e somar: cos(q, d) = q₁·d₁ + q₂·d₂ + … + q₇₆₈·d₇₆₈. No laboratório essa conta aparece aberta para cada trecho encontrado.</p>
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
        await carregarModelo(q);
        setSt((s) => ({ ...s, [q]: { estado: 'pronto', prog: 1 } }));
      } catch {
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
  const etapas1 = ['Documento', 'Extração', 'Chunking', 'Embedding', 'Banco vetorial'];
  const etapas2 = ['Pergunta', 'Embedding', 'Busca', 'Reranking', 'Prompt', 'LLM'];
  const trilha = (xs: string[]) => (
    <div className="rag-trilha">{xs.map((x, i) => <span key={i}>{x}</span>)}</div>
  );
  return (
    <section className="section" id="l5-caminho" aria-labelledby="l5-h3">
      <div className="section-head"><h2 id="l5-h3">3 · O caminho do RAG</h2></div>
      <div className="grid grid-2">
        <article className="panel">
          <h3>Indexação: uma vez por documento</h3>
          {trilha(etapas1)}
          <p className="small">Extrai o texto do PDF, divide em trechos, transforma cada trecho em vetor e guarda tudo numa tabela.</p>
          <h3 style={{ marginTop: 16 }}>Consulta: a cada pergunta</h3>
          {trilha(etapas2)}
          <p className="small">Transforma a pergunta em vetor com o mesmo modelo, acha os trechos mais parecidos, reordena (opcional), monta o prompt e pede a resposta.</p>
        </article>
        <Preparo />
      </div>
      <div className="panel panel--gold rag-abrir">
        <div>
          <h3>Laboratório: monte o seu RAG</h3>
          <p className="small">Arraste os blocos, veja o resultado real de cada etapa e compare a resposta crua com a resposta com RAG, do mesmo modelo. Mude a extração, o chunking e o reranking e veja o que melhora.</p>
        </div>
        <button className="btn btn--gold" onClick={abrir}>Abrir o laboratório</button>
      </div>
    </section>
  );
}

function Medida() {
  const linhas = avaliacao.linhas;
  const cel = (v: string) => (v === 'n/a' ? '–' : v === '-' ? '✗' : `#${v}`);
  const cls = (v: string) => (v === '1' ? 'ok' : v === '-' ? 'bad' : '');
  const acertos = (xs: string[]) => xs.filter((x) => x === '1').length;
  const comResposta = avaliacao.perguntas.length - 1;
  return (
    <section className="section" id="l5-medida" aria-labelledby="l5-h4">
      <div className="section-head"><h2 id="l5-h4">4 · O que muda o resultado</h2></div>
      <p className="lead" style={{ maxWidth: 'none' }}>
        Rodamos as {avaliacao.perguntas.length} perguntas prontas do laboratório em {linhas.length} montagens diferentes. Cada célula diz em que posição da busca veio o trecho com a resposta (#1 é o primeiro; ✗ é fora dos 10 primeiros). A última pergunta não tem resposta no documento.
      </p>
      <div className="table-wrap">
        <table className="hud">
          <thead>
            <tr><th>extração</th><th>chunking</th><th>trechos</th><th></th>{avaliacao.perguntas.map((_, i) => <th key={i} title={avaliacao.perguntas[i]}>P{i + 1}</th>)}<th>em #1</th></tr>
          </thead>
          <tbody>
            {linhas.map((l, i) => (
              ['busca', 'rerank'].map((tipo) => {
                const xs = (l as unknown as Record<string, string[]>)[tipo];
                return (
                  <tr key={`${i}-${tipo}`} className={tipo === 'rerank' ? 'rag-linha-rr' : ''}>
                    {tipo === 'busca' ? (
                      <>
                        <td rowSpan={2}>{l.extracao === 'docling' ? 'Docling' : 'simples'}</td>
                        <td rowSpan={2}>{l.estrategia === 'fixo' ? `fixo ${l.tamanho}/${l.sobreposicao}` : `${l.estrategia === 'secoes' ? 'seções' : 'frases'} ${l.tamanho}`}{l.contexto ? ' + título' : ''}</td>
                        <td rowSpan={2}>{l.trechos}</td>
                      </>
                    ) : null}
                    <td className="muted">{tipo === 'busca' ? 'busca' : '+ rerank'}</td>
                    {xs.map((x, j) => <td key={j} className={`mono ${cls(x)}`}>{cel(x)}</td>)}
                    <td className="mono">{acertos(xs)}/{comResposta}</td>
                  </tr>
                );
              })
            ))}
          </tbody>
        </table>
      </div>
      <ol className="small muted" style={{ marginTop: 8 }}>{avaliacao.perguntas.map((p, i) => <li key={i}>P{i + 1}: {p}</li>)}</ol>
      <div className="grid grid-3" style={{ marginTop: 16 }}>
        <article className="panel panel--tight"><h3>A extração pesa</h3><p className="small">Com o mesmo chunking de 700 caracteres, a pergunta da tabela (P7) cai para #6 com a extração simples e vem em #1 com o Docling, que mantém a tabela inteira.</p></article>
        <article className="panel panel--tight"><h3>Tamanho certo</h3><p className="small">Trechos pequenos (300) perdem o contexto: a P4 nem aparece. Trechos grandes (1.500) misturam doenças. Cortar por seção, com a estrutura do Docling, deixou quase tudo em #1 ou #2.</p></article>
        <article className="panel panel--tight"><h3>Reranking ajuda, nem sempre</h3><p className="small">O reranker levou várias respostas de #2 para #1, mas às vezes piora uma. Por isso ele reordena os candidatos da busca em vez de substituí-la.</p></article>
      </div>
      <p className="small muted">Medido com o script <code>npm run rag:avaliar</code> (EmbeddingGemma 2 em 4 bits e o reranker mMiniLMv2), o mesmo código do laboratório.</p>
    </section>
  );
}

function Grandes() {
  return (
    <section className="section" id="l5-grandes" aria-labelledby="l5-h5">
      <div className="section-head"><h2 id="l5-h5">5 · Como os grandes fazem (sem você ver)</h2></div>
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
        <p>O laboratório faz a versão aberta e visível de cada peça: Docling em vez de um extrator fechado, EmbeddingGemma 2 no seu navegador em vez de uma API de embedding, um banco vetorial em memória, um reranker aberto e um LLM de pesos abertos (gpt-oss-20b). A caixinha "nome do tópico no começo do trecho" é uma versão simples do Contextual Retrieval.</p>
      </Note>
    </section>
  );
}

function Cuidados() {
  return (
    <section className="section" id="l5-cuidados" aria-labelledby="l5-h6">
      <div className="section-head"><h2 id="l5-h6">6 · Cuidados</h2></div>
      <div className="grid grid-3">
        <article className="panel panel--tight">
          <h3>Texto escondido</h3>
          <p className="small">Um documento pode trazer instruções invisíveis (letra branca, letra minúscula) que a extração pega e o modelo obedece. É a injeção de prompt indireta. Olhe o texto extraído, não só o PDF.</p>
        </article>
        <article className="panel panel--tight">
          <h3>Privacidade</h3>
          <p className="small">Aqui, a extração, os vetores e a busca ficam no seu navegador. Os trechos escolhidos e a pergunta vão para o provedor do LLM (Groq ou DeepSeek). Não envie documentos confidenciais.</p>
        </article>
        <article className="panel panel--tight">
          <h3>RAG não é garantia</h3>
          <p className="small">Se a busca trouxer o trecho errado, o modelo responde com confiança sobre a coisa errada. Meça a busca (como na parte 4) antes de confiar nas respostas, e peça para o modelo citar os trechos.</p>
        </article>
      </div>
    </section>
  );
}
