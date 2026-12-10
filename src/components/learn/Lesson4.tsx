/**
 * Lesson 4: the Neural Fourier Head (NFH)
 * A spectral decomposition head that makes forecasts interpretable.
 */
import { useMemo } from 'react';
import {
  CartesianGrid, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts';
import { fx, num, pfx, useLang, type Lang } from '../../i18n';
import {
  H, K, q, m, L, tau,
  P, F, PPt, PPt_inv, PPt_det, alphaSteps, Ft, Q,
  x1, x2, h, W, b, c, yhat, decomp, naoOrtogonal, nbeatsShift,
  W_densa, b_densa, W_roundtrip,
  ig_gT, ig_gS, ig_forma,
  yhat_shock, decomp_shock,
  abdutiva, abd_w, abd_w0, abd_h, abd_theta, abd_xi,
  type Vec,
} from '../../lib/nfh';
import Note from './Note';
import Tex from './Tex';

const HOURS = ['12h', '15h', '18h', '21h', '00h', '03h', '06h', '09h'];
const WINDOW_HOURS = ['00h', '03h', '06h', '09h'];

/** Format a matrix row as a string for display. */
const rowStr = (row: Vec, digits: number, lang: Lang): string =>
  row.map((v) => fx(v, digits, lang)).join(', ');

export default function Lesson4() {
  const { lang } = useLang();
  const pt = lang === 'pt';
  const jump = (id: string) => (e: React.MouseEvent) => {
    e.preventDefault();
    document.getElementById(id)?.scrollIntoView();
  };

  return (
    <div className="lesson-body">
      <div className="parts">
        <a href="#l4-problema" onClick={jump('l4-problema')}><b>1</b>{pt ? 'O problema e a série' : 'The problem and the series'}</a>
        <a href="#l4-bases" onClick={jump('l4-bases')}><b>2</b>{pt ? 'As bases P e F' : 'The bases P and F'}</a>
        <a href="#l4-ortogonaliza" onClick={jump('l4-ortogonaliza')}><b>3</b>{pt ? 'Tirar a reta dos ciclos' : 'Removing the line from the cycles'}</a>
        <a href="#l4-decomposicao" onClick={jump('l4-decomposicao')}><b>4</b>{pt ? 'Decompor a previsão' : 'Decomposing the forecast'}</a>
        <a href="#l4-energia" onClick={jump('l4-energia')}><b>5</b>{pt ? 'Balanço de energia' : 'Energy balance'}</a>
        <a href="#l4-conversao" onClick={jump('l4-conversao')}><b>6</b>{pt ? 'NFH ↔ camada densa' : 'NFH ↔ dense layer'}</a>
        <a href="#l4-ig" onClick={jump('l4-ig')}><b>7</b>{pt ? 'De onde vem cada parte' : 'Where each part comes from'}</a>
        <a href="#l4-choque" onClick={jump('l4-choque')}><b>8</b>{pt ? 'Um choque às 03h' : 'A shock at 03h'}</a>
        <a href="#l4-abdutiva" onClick={jump('l4-abdutiva')}><b>9</b>{pt ? 'Uma garantia formal' : 'A formal guarantee'}</a>
      </div>
      <Part1Problem />
      <Part2Bases />
      <Part3Ortho />
      <Part4Decomp />
      <Part5Energy />
      <Part6Conversion />
      <Part7IG />
      <Part8Shock />
      <Part9Abductive />
    </div>
  );
}

// ============================================================================
// Part 1: The problem and the series
// ============================================================================
function Part1Problem() {
  const { lang } = useLang();
  const pt = lang === 'pt';

  // Build forecast chart data
  const forecastData = useMemo(() =>
    HOURS.map((hour, j) => ({
      hour,
      j,
      yhat: yhat[j],
      T: decomp.T[j],
      S: decomp.S[j],
      R: decomp.R[j],
    })), []);

  return (
    <section className="section" id="l4-problema" aria-labelledby="l4-h-problema">
      <div className="section-head">
        <h2 id="l4-h-problema">1 · {pt ? 'O problema: de que é feita a previsão?' : 'The problem: what is the forecast made of?'}</h2>
      </div>
      <p className="lead" style={{ maxWidth: 'none' }}>
        {pt
          ? `A Enfermeira Joy do Centro Pokémon de Pallet quer saber quantos Pokémon vão chegar para tratamento nas próximas 24 horas. A Pokédex de previsão olha as últimas 12 horas (janela L = ${L}) de duas variáveis: treinadores na cidade e sol. Ela dá ${H} leituras a cada 3 horas. A pergunta desta aula: de que é feita a previsão (tendência, ciclo diário, ciclo de 12h, resíduo) e de onde vem cada parte?`
          : `Nurse Joy at the Pallet Pokémon Center wants to know how many Pokémon will arrive for treatment in the next 24 hours. The prediction Pokédex looks at the last 12 hours (window L = ${L}) of two variables: trainers in town and sun. It gives ${H} readings every 3 hours. The question of this lesson: what is the forecast made of (trend, daily cycle, 12h cycle, residual) and where does each part come from?`}
      </p>

      <div className="grid grid-2">
        <article className="panel">
          <h3>{pt ? 'A janela de entrada' : 'The input window'}</h3>
          <div className="table-wrap">
            <table className="hud">
              <thead>
                <tr>
                  <th>{pt ? 'Hora' : 'Hour'}</th>
                  {WINDOW_HOURS.map((h) => <th key={h}>{h}</th>)}
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>x₁ · {pt ? 'treinadores' : 'trainers'}</td>
                  {x1.map((v, i) => <td key={i}>{num(v, lang)}</td>)}
                </tr>
                <tr>
                  <td>x₂ · {pt ? 'sol' : 'sun'}</td>
                  {x2.map((v, i) => <td key={i}>{num(v, lang)}</td>)}
                </tr>
              </tbody>
            </table>
          </div>
          <p className="small" style={{ margin: '8px 0 0' }}>
            {pt
              ? `x₁ = treinadores na cidade (centenas), x₂ = sol (0 = noite, 1 = sol pleno). A Liga começou e os treinadores chegam aos poucos (${num(x1[0], lang)} → ${num(x1[3], lang)}); o sol sobe de madrugada para manhã.`
              : `x₁ = trainers in town (hundreds), x₂ = sun (0 = night, 1 = full sun). The League started and trainers are arriving (${num(x1[0], lang)} → ${num(x1[3], lang)}); the sun rises from dawn to morning.`}
          </p>
        </article>
        <article className="panel panel--gold">
          <h3>{pt ? 'O horizonte de previsão' : 'The forecast horizon'}</h3>
          <p className="small">
            {pt
              ? `H = ${H} leituras (12h, 15h, 18h, 21h, 00h, 03h, 06h, 09h), uma a cada 3 horas, cobrindo 24 horas. A grade temporal é τⱼ = j/${H}: ${tau.map((t) => fx(t, 4, lang)).join(', ')}.`
              : `H = ${H} readings (12h, 15h, 18h, 21h, 00h, 03h, 06h, 09h), one every 3 hours, covering 24 hours. The time grid is τⱼ = j/${H}: ${tau.map((t) => fx(t, 4, lang)).join(', ')}.`}
          </p>
          <p className="small" style={{ margin: 0 }}>
            {pt
              ? `Grau polinomial q = ${q} (reta), K = ${K} harmônicos (ciclos de 24h e 12h), m = q + 1 + 2K = ${m} dimensões estruturais ≤ H = ${H} (condição de Nyquist). O resíduo tem H − m = ${H - m} dimensões.`
              : `Polynomial degree q = ${q} (line), K = ${K} harmonics (24h and 12h cycles), m = q + 1 + 2K = ${m} structural dimensions ≤ H = ${H} (Nyquist condition). The residual has H − m = ${H - m} dimensions.`}
          </p>
        </article>
      </div>

      <article className="panel" style={{ marginTop: 20 }}>
        <h3>{pt ? 'A previsão e suas componentes' : 'The forecast and its components'}</h3>
        <div style={{ width: '100%', height: 280 }}>
          <ResponsiveContainer>
            <LineChart data={forecastData} margin={{ top: 10, right: 16, bottom: 22, left: 4 }}>
              <CartesianGrid stroke="#2a3547" strokeDasharray="3 3" />
              <XAxis dataKey="hour" stroke="#a9b6c8" fontSize={11} />
              <YAxis domain={['auto', 'auto']} stroke="#a9b6c8" fontSize={11} width={44} />
              <Tooltip
                contentStyle={{ background: '#0d1b2a', border: '1px solid #29d3e8', fontFamily: 'var(--font-mono)', fontSize: 12 }}
                formatter={(v: number, n: string) => [fx(v, 2, lang), n === 'yhat' ? 'ŷ' : n]}
                labelFormatter={(h) => `${pt ? 'Hora' : 'Hour'}: ${h}`}
              />
              <Legend wrapperStyle={{ paddingTop: 12 }} formatter={(v) =>
                v === 'yhat' ? (pt ? 'previsão ŷ' : 'forecast ŷ') :
                v === 'T' ? (pt ? 'tendência T' : 'trend T') :
                v === 'S' ? (pt ? 'sazonalidade S' : 'seasonality S') :
                (pt ? 'resíduo R' : 'residual R')
              } />
              <Line dataKey="yhat" stroke="#ffd25e" strokeWidth={2.5} dot={{ r: 4 }} isAnimationActive={false} />
              <Line dataKey="T" stroke="#29d3e8" strokeWidth={1.8} strokeDasharray="5 3" dot={false} isAnimationActive={false} />
              <Line dataKey="S" stroke="#7b4dff" strokeWidth={1.8} dot={false} isAnimationActive={false} />
              <Line dataKey="R" stroke="#4cc46a" strokeWidth={1.5} strokeDasharray="2 2" dot={false} isAnimationActive={false} />
              <ReferenceLine y={decomp.media} stroke="#a9b6c8" strokeDasharray="3 3" />
            </LineChart>
          </ResponsiveContainer>
        </div>
        <p className="small muted" style={{ margin: 0 }}>
          {pt
            ? `Previsão média = ${fx(decomp.media, 2, lang)} Pokémon. A tendência (reta) mostra o crescimento; a sazonalidade mostra os picos de almoço/jantar e de 12h; neste exemplo sintético o resíduo é zero.`
            : `Average forecast = ${fx(decomp.media, 2, lang)} Pokémon. The trend (line) shows growth; seasonality shows the lunch/dinner and 12h peaks; in this synthetic example the residual is zero.`}
        </p>
      </article>

      <Note title={pt ? 'Duas perguntas diferentes' : 'Two different questions'}>
        {pt
          ? 'A explicação estrutural (de que é feita a previsão: tendência + sazonalidade + resíduo) e a atribuição (de quais entradas ela depende: x₁ ou x₂) respondem perguntas diferentes. A NFH responde as duas, mas com ferramentas distintas: decomposição espectral para a estrutura, Integrated Gradients para a atribuição.'
          : 'The structural explanation (what the forecast is made of: trend + seasonality + residual) and the attribution (which inputs it depends on: x₁ or x₂) answer different questions. The NFH answers both, but with different tools: spectral decomposition for the structure, Integrated Gradients for the attribution.'}
      </Note>
    </section>
  );
}

// ============================================================================
// Part 2: The bases P and F
// ============================================================================
function Part2Bases() {
  const { lang } = useLang();
  const pt = lang === 'pt';

  return (
    <section className="section" id="l4-bases" aria-labelledby="l4-h-bases">
      <div className="section-head">
        <h2 id="l4-h-bases">2 · {pt ? 'As bases P e F: tendência e Fourier' : 'The bases P and F: trend and Fourier'}</h2>
      </div>

      <div className="grid grid-2">
        <article className="panel">
          <h3>P · {pt ? 'base de tendência' : 'trend basis'} ({q + 1}×{H})</h3>
          <p className="small">{pt ? 'Cada linha i é τʲⁱ: a linha 0 é o vetor de 1s, a linha 1 é a grade τ.' : 'Each row i is τʲⁱ: row 0 is the vector of 1s, row 1 is the grid τ.'}</p>
          <div className="table-wrap">
            <table className="hud" style={{ fontSize: '.75rem' }}>
              <thead><tr><th>i</th>{HOURS.map((h, j) => <th key={j}>{h}</th>)}</tr></thead>
              <tbody>
                {P.map((row, i) => (
                  <tr key={i}>
                    <td className="gold">{i}</td>
                    {row.map((v, j) => <td key={j}>{fx(v, 4, lang)}</td>)}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </article>
        <article className="panel">
          <h3>F · {pt ? 'base de Fourier' : 'Fourier basis'} ({2 * K}×{H})</h3>
          <p className="small">{pt ? 'Linhas 2k−1 e 2k são cos(2πkτ) e sin(2πkτ) para k = 1 e 2.' : 'Rows 2k−1 and 2k are cos(2πkτ) and sin(2πkτ) for k = 1 and 2.'}</p>
          <div className="table-wrap">
            <table className="hud" style={{ fontSize: '.75rem' }}>
              <thead><tr><th>{pt ? 'linha' : 'row'}</th>{HOURS.map((h, j) => <th key={j}>{h}</th>)}</tr></thead>
              <tbody>
                {F.map((row, i) => (
                  <tr key={i}>
                    <td className="gold">{['cos 24h', 'sin 24h', 'cos 12h', 'sin 12h'][i]}</td>
                    {row.map((v, j) => <td key={j}>{fx(v, 4, lang)}</td>)}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </article>
      </div>

      <article className="panel" style={{ marginTop: 20 }}>
        <h3>P Pᵀ · {pt ? 'matriz de Gram e inversa' : 'Gram matrix and inverse'}</h3>
        <div className="formula">{`P Pᵀ = [${rowStr(PPt[0], 4, lang)}]    det = ${fx(PPt_det, 4, lang)}
       [${rowStr(PPt[1], 4, lang)}]

(P Pᵀ)⁻¹ = (1/${fx(PPt_det, 4, lang)}) · [${fx(PPt[1][1], 4, lang)}, ${fx(-PPt[0][1], 4, lang)}]
                       [${fx(-PPt[1][0], 4, lang)}, ${fx(PPt[0][0], 4, lang)}]

         = [${rowStr(PPt_inv[0], 4, lang)}]
           [${rowStr(PPt_inv[1], 4, lang)}]`}</div>
        <p className="small muted" style={{ margin: 0 }}>
          {pt
            ? 'A inversa 2×2 é d/det, −b/det, −c/det, a/det. Com ela, projetos na direção de tendência.'
            : 'The 2×2 inverse is d/det, −b/det, −c/det, a/det. With it, we project onto the trend direction.'}
        </p>
      </article>

      <Note title={pt ? 'Por que essa grade?' : 'Why this grid?'}>
        {pt
          ? `A grade τⱼ = j/H coloca o horizonte no intervalo [0, 1). Com H = ${H} e K = ${K} harmônicos, temos m = ${m} ≤ H, a condição de Nyquist que garante que a decomposição é única.`
          : `The grid τⱼ = j/H puts the horizon in [0, 1). With H = ${H} and K = ${K} harmonics, we have m = ${m} ≤ H, the Nyquist condition that guarantees the decomposition is unique.`}
      </Note>
    </section>
  );
}

// ============================================================================
// Part 3: Orthogonalization
// ============================================================================
function Part3Ortho() {
  const { lang } = useLang();
  const pt = lang === 'pt';

  return (
    <section className="section" id="l4-ortogonaliza" aria-labelledby="l4-h-ortogonaliza">
      <div className="section-head">
        <h2 id="l4-h-ortogonaliza">3 · {pt ? 'Tirar a reta dos ciclos: Π_T, F̃ e Q' : 'Removing the line from the cycles: Π_T, F̃ and Q'}</h2>
      </div>
      <p className="lead" style={{ maxWidth: 'none' }}>
        {pt
          ? 'Cada linha de F mistura ciclo e reta (por exemplo, cos(2πτ) tem média 0 mas passa por pontos que seguem uma tendência linear). Para separar os dois, projetamos cada linha de F na direção da tendência e subtraímos.'
          : 'Each row of F mixes cycle and line (for example, cos(2πτ) has mean 0 but passes through points that follow a linear trend). To separate them, we project each row of F onto the trend direction and subtract.'}
      </p>

      <article className="panel">
        <h3>{pt ? 'Passo a passo: a parte polinomial α de cada linha de F' : 'Step by step: the polynomial part α of each row of F'}</h3>
        <p className="small">
          <Tex>{'\\alpha = (P P^\\top)^{-1} P f^\\top'}</Tex> {pt ? 'para cada linha f de F.' : 'for each row f of F.'}
        </p>
        <div className="formula">{alphaSteps.map((s, i) => {
          const label = ['cos 24h', 'sin 24h', 'cos 12h', 'sin 12h'][i];
          return `${label}: Σfⱼ = ${fx(s.sums[0], 4, lang)},  Στⱼfⱼ = ${fx(s.sums[1], 4, lang)}  →  α = (${fx(s.alpha[0], 4, lang)}, ${fx(s.alpha[1], 4, lang)})`;
        }).join('\n')}</div>
      </article>

      <article className="panel" style={{ marginTop: 20 }}>
        <h3>F̃ · {pt ? 'base sazonal (F sem a reta)' : 'seasonal basis (F without the line)'} ({2 * K}×{H})</h3>
        <p className="small">{pt ? 'F̃ = F(I − Π_T): cada linha é o ciclo puro, ortogonal à tendência.' : 'F̃ = F(I − Π_T): each row is the pure cycle, orthogonal to the trend.'}</p>
        <div className="table-wrap">
          <table className="hud" style={{ fontSize: '.72rem' }}>
            <thead><tr><th>{pt ? 'linha' : 'row'}</th>{HOURS.map((h, j) => <th key={j}>{h}</th>)}</tr></thead>
            <tbody>
              {Ft.map((row, i) => (
                <tr key={i}>
                  <td className="gold">{['cos̃ 24h', 'sĩn 24h', 'cos̃ 12h', 'sĩn 12h'][i]}</td>
                  {row.map((v, j) => <td key={j}>{fx(v, 4, lang)}</td>)}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </article>

      <article className="panel" style={{ marginTop: 20 }}>
        <h3>Q · {pt ? 'base residual por Gram–Schmidt' : 'residual basis via Gram–Schmidt'} ({H}×{H - m})</h3>
        <p className="small">
          {pt
            ? `Gram–Schmidt de e₁, …, e₈ contra span(P, F): os primeiros ${m} vetores caem no espaço estrutural, sobram ${H - m} vetores ortogonais.`
            : `Gram-Schmidt of e₁, …, e₈ against span(P, F): the first ${m} vectors fall into the structural space, ${H - m} orthogonal vectors remain.`}
        </p>
        <div className="table-wrap">
          <table className="hud" style={{ fontSize: '.75rem' }}>
            <thead><tr><th>j</th>{HOURS.map((h, j) => <th key={j}>{h}</th>)}</tr></thead>
            <tbody>
              {Q[0] && Array.from({ length: Q[0].length }, (_, col) => (
                <tr key={col}>
                  <td className="gold">q{col + 1}</td>
                  {Q.map((row, j) => <td key={j}>{fx(row[col], 4, lang)}</td>)}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <Note title={pt ? 'u depende da base, R não' : 'u depends on the basis, R does not'}>
          {pt
            ? 'A escolha da ordem dos vetores em Gram–Schmidt muda Q, logo muda os coeficientes u. Mas R = Qu é sempre o mesmo: é a projeção no complemento ortogonal do espaço estrutural.'
            : 'The order of vectors in Gram–Schmidt changes Q, hence the coefficients u. But R = Qu is always the same: it is the projection onto the orthogonal complement of the structural space.'}
        </Note>
      </article>
    </section>
  );
}

// ============================================================================
// Part 4: Decomposition
// ============================================================================
function Part4Decomp() {
  const { lang } = useLang();
  const pt = lang === 'pt';

  // Show the identification formulas with numbers
  const theta_T = decomp.theta_T;
  const theta_S = decomp.theta_S;
  const u = decomp.u;

  return (
    <section className="section" id="l4-decomposicao" aria-labelledby="l4-h-decomposicao">
      <div className="section-head">
        <h2 id="l4-h-decomposicao">4 · {pt ? 'Decompor a previsão: T + S + R = ŷ' : 'Decomposing the forecast: T + S + R = ŷ'}</h2>
      </div>

      <article className="panel">
        <h3>{pt ? 'As três fórmulas de identificabilidade' : 'The three identifiability formulas'}</h3>
        <div className="formula">{pt
          ? `θ_T = (P Pᵀ)⁻¹ P ŷ    →   θ_T = (${fx(theta_T[0], 4, lang)}, ${fx(theta_T[1], 4, lang)})
θ_S = (F̃ F̃ᵀ)⁻¹ F̃ ŷ   →   θ_S = (${theta_S.map((v) => fx(v, 4, lang)).join(', ')})
u   = Qᵀ ŷ            →   u   = (${u.map((v) => fx(v, 4, lang)).join(', ')})`
          : `θ_T = (P Pᵀ)⁻¹ P ŷ    →   θ_T = (${fx(theta_T[0], 4, lang)}, ${fx(theta_T[1], 4, lang)})
θ_S = (F̃ F̃ᵀ)⁻¹ F̃ ŷ   →   θ_S = (${theta_S.map((v) => fx(v, 4, lang)).join(', ')})
u   = Qᵀ ŷ            →   u   = (${u.map((v) => fx(v, 4, lang)).join(', ')})`}</div>
        <p className="small">
          {pt
            ? 'θ_T = (nível, inclinação), θ_S = (a₁, b₁, a₂, b₂) para os dois ciclos. Neste exemplo, u = (0, 0): não há resíduo.'
            : 'θ_T = (level, slope), θ_S = (a₁, b₁, a₂, b₂) for the two cycles. In this example, u = (0, 0): no residual.'}
        </p>
      </article>

      <article className="panel" style={{ marginTop: 20 }}>
        <h3>{pt ? 'As componentes, hora a hora' : 'The components, hour by hour'}</h3>
        <div className="table-wrap">
          <table className="hud" style={{ fontSize: '.78rem' }}>
            <thead>
              <tr>
                <th>{pt ? 'Hora' : 'Hour'}</th>
                <th>ŷ</th>
                <th>T</th>
                <th>S</th>
                <th>R</th>
                <th>T+S+R</th>
                <th>{pt ? 'erro' : 'error'}</th>
              </tr>
            </thead>
            <tbody>
              {HOURS.map((hour, j) => {
                const sum = decomp.T[j] + decomp.S[j] + decomp.R[j];
                const err = Math.abs(yhat[j] - sum);
                return (
                  <tr key={j}>
                    <td>{hour}</td>
                    <td className="gold">{fx(yhat[j], 4, lang)}</td>
                    <td>{fx(decomp.T[j], 4, lang)}</td>
                    <td>{fx(decomp.S[j], 4, lang)}</td>
                    <td>{fx(decomp.R[j], 4, lang)}</td>
                    <td>{fx(sum, 4, lang)}</td>
                    <td className={err < 1e-6 ? 'ok' : 'bad'}>{fx(err, 6, lang)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </article>

      <article className="panel" style={{ marginTop: 20 }}>
        <h3>{pt ? 'Amplitudes e fases dos ciclos' : 'Amplitudes and phases of the cycles'}</h3>
        <div className="formula">{`A₁ = √(a₁² + b₁²) = ${fx(decomp.A[0], 4, lang)}    φ₁ = atan2(b₁, a₁) = ${fx(decomp.phi[0], 4, lang)} rad
A₂ = √(a₂² + b₂²) = ${fx(decomp.A[1], 4, lang)}    φ₂ = atan2(b₂, a₂) = ${fx(decomp.phi[1], 4, lang)} rad`}</div>
        <p className="small muted" style={{ margin: 0 }}>
          {pt
            ? `O ciclo de 24h tem amplitude ${fx(decomp.A[0], 2, lang)} Pokémon; o de 12h tem ${fx(decomp.A[1], 2, lang)}.`
            : `The 24h cycle has amplitude ${fx(decomp.A[0], 2, lang)} Pokémon; the 12h cycle has ${fx(decomp.A[1], 2, lang)}.`}
        </p>
      </article>

      <Note title={pt ? 'Por que a tendência fica com o nível médio' : 'Why the trend gets the mean level'}>
        {pt
          ? 'O vetor de 1s está em P (é a linha 0). Como F̃ é ortogonal a P, a constante da previsão fica toda na tendência. Diferente do N-BEATS-I, onde o 1 está nas duas bases e somar c a T e subtrair c de S dá outra divisão igualmente válida.'
          : 'The vector of 1s is in P (row 0). Since F̃ is orthogonal to P, the forecast constant stays entirely in the trend. Unlike N-BEATS-I, where 1 is in both bases and adding c to T while subtracting c from S gives another equally valid split.'}
      </Note>
    </section>
  );
}

// ============================================================================
// Part 5: Energy balance
// ============================================================================
function Part5Energy() {
  const { lang } = useLang();
  const pt = lang === 'pt';

  const eps_T_pct = decomp.eps_T * 100;
  const eps_S_pct = decomp.eps_S * 100;
  const eps_R_pct = decomp.eps_R * 100;
  const e1_pct = decomp.e[0] * 100;
  const e2_pct = decomp.e[1] * 100;

  // Non-orthogonal example
  const no = naoOrtogonal;
  const no_eps_T_pct = no.eps_T * 100;
  const no_eps_S_pct = no.eps_S * 100;
  const no_cruzado_pct = no.cruzado * 100;

  // N-BEATS shift example with c = 5
  const shifted = nbeatsShift(decomp, 5);

  return (
    <section className="section" id="l4-energia" aria-labelledby="l4-h-energia">
      <div className="section-head">
        <h2 id="l4-h-energia">5 · {pt ? 'Balanço de energia na previsão centrada' : 'Energy balance in the centered forecast'}</h2>
      </div>

      <article className="panel">
        <h3>{pt ? 'As participações εₜ, εₛ, εᵣ' : 'The shares εₜ, εₛ, εᵣ'}</h3>
        <div className="formula">{`‖ŷ_c‖² = ‖T_c‖² + ‖S‖² + ‖R‖²   (${pt ? 'Pitágoras' : 'Pythagorean theorem'})

ε_T = ‖T_c‖² / ‖ŷ_c‖² = ${fx(eps_T_pct, 2, lang)}%
ε_S = ‖S‖² / ‖ŷ_c‖²   = ${fx(eps_S_pct, 2, lang)}%
ε_R = ‖R‖² / ‖ŷ_c‖²   = ${fx(eps_R_pct, 2, lang)}%

${pt ? 'Soma' : 'Sum'}: ${fx(eps_T_pct + eps_S_pct + eps_R_pct, 2, lang)}%`}</div>
        <p className="small">
          {pt
            ? `T_c é a tendência centrada (T − média). Neste exemplo, ${fx(eps_T_pct, 1, lang)}% da forma vem da tendência e ${fx(eps_S_pct, 1, lang)}% vem da sazonalidade.`
            : `T_c is the centered trend (T − mean). In this example, ${fx(eps_T_pct, 1, lang)}% of the shape comes from the trend and ${fx(eps_S_pct, 1, lang)}% from seasonality.`}
        </p>
      </article>

      <article className="panel" style={{ marginTop: 20 }}>
        <h3>{pt ? 'Participação de cada harmônico' : 'Share of each harmonic'}</h3>
        <div className="formula">{`e₁ = ⟨S₁, S⟩ / ‖ŷ_c‖² = ${fx(e1_pct, 2, lang)}%   (${pt ? 'ciclo de 24h' : '24h cycle'})
e₂ = ⟨S₂, S⟩ / ‖ŷ_c‖² = ${fx(e2_pct, 2, lang)}%   (${pt ? 'ciclo de 12h' : '12h cycle'})`}</div>
      </article>

      <div className="grid grid-2" style={{ marginTop: 20 }}>
        <article className="panel panel--gold">
          <h3>{pt ? 'O que dá errado sem ortogonalizar' : 'What goes wrong without orthogonalizing'}</h3>
          <p className="small">
            {pt
              ? 'Se usássemos F em vez de F̃ (sem tirar a reta):'
              : 'If we used F instead of F̃ (without removing the line):'}
          </p>
          <div className="formula">{`ε'_T = ${fx(no_eps_T_pct, 2, lang)}%
ε'_S = ${fx(no_eps_S_pct, 2, lang)}%
${pt ? 'termo cruzado' : 'cross term'} = ${fx(no_cruzado_pct, 2, lang)}%

${pt ? 'Soma' : 'Sum'}: ${fx(no_eps_T_pct + no_eps_S_pct + no_cruzado_pct, 2, lang)}%`}</div>
          <p className="small bad" style={{ margin: 0 }}>
            {pt
              ? 'As "participações" somam mais de 100% e aparecem termos cruzados. Sem ortogonalidade, não há porcentagens limpas.'
              : 'The "shares" add up to more than 100% and cross terms appear. Without orthogonality, there are no clean percentages.'}
          </p>
        </article>
        <article className="panel">
          <h3>{pt ? 'O problema do N-BEATS-I' : 'The N-BEATS-I problem'}</h3>
          <p className="small">
            {pt
              ? 'No N-BEATS-I, o vetor constante está nas duas bases. Somar c = 5 a T e subtrair de S dá outra divisão:'
              : 'In N-BEATS-I, the constant vector is in both bases. Adding c = 5 to T and subtracting from S gives another split:'}
          </p>
          <div className="formula">{`T'₀ = T₀ + 5 = ${fx(decomp.T[0] + 5, 4, lang)}
S'₀ = S₀ − 5 = ${fx(decomp.S[0] - 5, 4, lang)}
T'₀ + S'₀ = ${fx(shifted.T_shifted[0] + shifted.S_shifted[0], 4, lang)} = T₀ + S₀`}</div>
          <p className="small muted" style={{ margin: 0 }}>
            {pt
              ? 'A previsão é a mesma, mas a divisão é diferente. Na NFH, o vetor 1 só está em P, e a divisão é única.'
              : 'The forecast is the same, but the split is different. In NFH, the vector 1 is only in P, and the split is unique.'}
          </p>
        </article>
      </div>
    </section>
  );
}

// ============================================================================
// Part 6: Conversion
// ============================================================================
function Part6Conversion() {
  const { lang } = useLang();
  const pt = lang === 'pt';

  // Show comparison table
  const cols = ['h₁', 'h₂', 'h₃'];

  return (
    <section className="section" id="l4-conversao" aria-labelledby="l4-h-conversao">
      <div className="section-head">
        <h2 id="l4-h-conversao">6 · {pt ? 'A camada NFH e a conversão para camada densa' : 'The NFH layer and conversion to dense layer'}</h2>
      </div>

      <article className="panel">
        <h3>{pt ? 'O backbone feito à mão' : 'The hand-made backbone'}</h3>
        <p className="small">
          {pt
            ? 'Como a rede da Aula 2, o backbone é feito à mão para ver a ideia. Três neurônios:'
            : 'Like the lesson 2 network, the backbone is hand-made to show the idea. Three neurons:'}
        </p>
        <div className="formula">{`h₁ = x₁[09h] = ${fx(h[0], 4, lang)}
h₂ = (x₁[09h] − x₁[00h]) / 3 = (${fx(x1[3], 1, lang)} − ${fx(x1[0], 1, lang)}) / 3 = ${fx(h[1], 4, lang)}
h₃ = x₂[09h] − x₂[00h] = ${fx(x2[3], 1, lang)} − ${fx(x2[0], 1, lang)} = ${fx(h[2], 4, lang)}

h = (${h.map((v) => fx(v, 4, lang)).join(', ')})`}</div>
      </article>

      <div className="grid grid-2" style={{ marginTop: 20 }}>
        <article className="panel">
          <h3>{pt ? 'Camada NFH: W e b' : 'NFH layer: W and b'} ({H}×3, {H})</h3>
          <p className="small">{pt ? 'W tem blocos W_T, W_S, W_R; b tem b_T, b_S, b_R.' : 'W has blocks W_T, W_S, W_R; b has b_T, b_S, b_R.'}</p>
          <div className="table-wrap">
            <table className="hud" style={{ fontSize: '.75rem' }}>
              <thead><tr><th></th>{cols.map((c) => <th key={c}>{c}</th>)}<th>b</th></tr></thead>
              <tbody>
                {W.map((row, i) => {
                  const label = i < 2 ? `θ_T,${i}` : i < 6 ? `θ_S,${i - 2}` : `u,${i - 6}`;
                  return (
                    <tr key={i}>
                      <td className="gold">{label}</td>
                      {row.map((v, j) => <td key={j}>{fx(v, 2, lang)}</td>)}
                      <td className="cyan">{fx(b[i], 2, lang)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <p className="small muted" style={{ margin: 0 }}>
            {pt
              ? `c = Wh + b = (${c.map((v) => fx(v, 4, lang)).join(', ')})`
              : `c = Wh + b = (${c.map((v) => fx(v, 4, lang)).join(', ')})`}
          </p>
        </article>
        <article className="panel">
          <h3>{pt ? 'Camada densa equivalente: W\' = MW, b\' = Mb' : 'Equivalent dense layer: W\' = MW, b\' = Mb'}</h3>
          <div className="table-wrap">
            <table className="hud" style={{ fontSize: '.75rem' }}>
              <thead><tr><th>{pt ? 'Hora' : 'Hour'}</th>{cols.map((c) => <th key={c}>{c}</th>)}<th>b'</th></tr></thead>
              <tbody>
                {W_densa.map((row, i) => (
                  <tr key={i}>
                    <td>{HOURS[i]}</td>
                    {row.map((v, j) => <td key={j}>{fx(v, 4, lang)}</td>)}
                    <td className="cyan">{fx(b_densa[i], 4, lang)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="small muted" style={{ margin: 0 }}>
            {pt ? 'Mesma previsão, pesos sem leitura estrutural.' : 'Same forecast, weights without structural reading.'}
          </p>
        </article>
      </div>

      <Note title={pt ? 'Ida e volta' : 'Round trip'}>
        {pt
          ? `M⁻¹ W' devolve W. Erro máximo de ida e volta: ${fx(Math.max(...W.flat().map((v, i) => Math.abs(v - W_roundtrip[Math.floor(i / 3)][i % 3]))), 10, lang)}.`
          : `M⁻¹ W' gives back W. Max round-trip error: ${fx(Math.max(...W.flat().map((v, i) => Math.abs(v - W_roundtrip[Math.floor(i / 3)][i % 3]))), 10, lang)}.`}
      </Note>
    </section>
  );
}

// ============================================================================
// Part 7: Integrated Gradients
// ============================================================================
function Part7IG() {
  const { lang } = useLang();
  const pt = lang === 'pt';

  // IG data for tables
  const igT = ig_gT;
  const igS = ig_gS;
  const igF = ig_forma;

  return (
    <section className="section" id="l4-ig" aria-labelledby="l4-h-ig">
      <div className="section-head">
        <h2 id="l4-h-ig">7 · {pt ? 'De onde vem cada parte: Integrated Gradients' : 'Where each part comes from: Integrated Gradients'}</h2>
      </div>
      <p className="lead" style={{ maxWidth: 'none' }}>
        {pt
          ? 'A decomposição diz o que a previsão é (tendência + sazonalidade). Os Integrated Gradients dizem de onde vem: quais entradas contribuíram para cada componente.'
          : 'The decomposition says what the forecast is (trend + seasonality). Integrated Gradients say where it comes from: which inputs contributed to each component.'}
      </p>

      <article className="panel">
        <h3>g_T · {pt ? 'nível médio da tendência' : 'mean level of the trend'}</h3>
        <div className="formula">{`g_T(X) = (1/H) Σ Tⱼ = ${fx(igT.g_X, 4, lang)}
g_T(X') = ${fx(igT.g_ref, 4, lang)}   (${pt ? 'referência: X\' = 0' : 'reference: X\' = 0'})
Δ = g_T(X) − g_T(X') = ${fx(igT.delta, 4, lang)}`}</div>
        <p className="small">{pt ? 'IG por defasagem:' : 'IG by lag:'}</p>
        <div className="table-wrap">
          <table className="hud" style={{ fontSize: '.75rem' }}>
            <thead>
              <tr>
                <th>{pt ? 'entrada' : 'input'}</th>
                {WINDOW_HOURS.map((h) => <th key={h}>{h}</th>)}
                <th>{pt ? 'por var' : 'by var'}</th>
                <th>π</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>x₁</td>
                {igT.ig.slice(0, 4).map((v, i) => <td key={i}>{fx(v, 4, lang)}</td>)}
                <td className="gold">{fx(igT.por_var[0], 4, lang)}</td>
                <td>{fx(igT.pi[0] * 100, 1, lang)}%</td>
              </tr>
              <tr>
                <td>x₂</td>
                {igT.ig.slice(4, 8).map((v, i) => <td key={i}>{fx(v, 4, lang)}</td>)}
                <td className="gold">{fx(igT.por_var[1], 4, lang)}</td>
                <td>{fx(igT.pi[1] * 100, 1, lang)}%</td>
              </tr>
            </tbody>
          </table>
        </div>
        <p className="small muted" style={{ margin: 0 }}>
          {pt
            ? `Soma dos IG = ${fx(igT.soma, 4, lang)} ≈ Δ. O nível médio vem 100% de x₁ (treinadores).`
            : `Sum of IG = ${fx(igT.soma, 4, lang)} ≈ Δ. The mean level comes 100% from x₁ (trainers).`}
        </p>
      </article>

      <article className="panel" style={{ marginTop: 20 }}>
        <h3>g_S · {pt ? 'energia da sazonalidade' : 'seasonality energy'} = ‖S‖²</h3>
        <div className="formula">{`g_S(X) = ${fx(igS.g_X, 4, lang)}
g_S(X') = ${fx(igS.g_ref, 4, lang)}   (${pt ? 'só o viés b_S = 2' : 'only the bias b_S = 2'})
Δ = ${fx(igS.delta, 4, lang)}`}</div>
        <p className="small">{pt ? 'IG por defasagem:' : 'IG by lag:'}</p>
        <div className="table-wrap">
          <table className="hud" style={{ fontSize: '.75rem' }}>
            <thead>
              <tr>
                <th>{pt ? 'entrada' : 'input'}</th>
                {WINDOW_HOURS.map((h) => <th key={h}>{h}</th>)}
                <th>{pt ? 'por var' : 'by var'}</th>
                <th>π</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>x₁</td>
                {igS.ig.slice(0, 4).map((v, i) => <td key={i}>{fx(v, 4, lang)}</td>)}
                <td className="gold">{fx(igS.por_var[0], 4, lang)}</td>
                <td>{fx(igS.pi[0] * 100, 1, lang)}%</td>
              </tr>
              <tr>
                <td>x₂</td>
                {igS.ig.slice(4, 8).map((v, i) => <td key={i}>{fx(v, 4, lang)}</td>)}
                <td className="gold">{fx(igS.por_var[1], 4, lang)}</td>
                <td>{fx(igS.pi[1] * 100, 1, lang)}%</td>
              </tr>
            </tbody>
          </table>
        </div>
        <p className="small muted" style={{ margin: 0 }}>
          {pt
            ? `A energia da sazonalidade vem 100% de x₂ (sol) — especificamente de x₂[09h].`
            : `The seasonality energy comes 100% from x₂ (sun) — specifically from x₂[09h].`}
        </p>
      </article>

      <Note title={pt ? 'Um funcional único confunde' : 'A single functional conflates'}>
        {pt
          ? `g_T dá 100% a x₁, g_S dá 100% a x₂. Se usássemos um funcional único como ‖ŷ_c‖² = ${fx(igF.g_X, 2, lang)}, teríamos x₁: ${fx(igF.pi[0] * 100, 1, lang)}% e x₂: ${fx(igF.pi[1] * 100, 1, lang)}%, misturando as duas perguntas.`
          : `g_T gives 100% to x₁, g_S gives 100% to x₂. If we used a single functional like ‖ŷ_c‖² = ${fx(igF.g_X, 2, lang)}, we would get x₁: ${fx(igF.pi[0] * 100, 1, lang)}% and x₂: ${fx(igF.pi[1] * 100, 1, lang)}%, conflating the two questions.`}
      </Note>
    </section>
  );
}

// ============================================================================
// Part 8: Shock
// ============================================================================
function Part8Shock() {
  const { lang } = useLang();
  const pt = lang === 'pt';

  const ds = decomp_shock;

  // Chart data for shock
  const shockData = useMemo(() =>
    HOURS.map((hour, j) => ({
      hour,
      j,
      original: yhat[j],
      shock: yhat_shock[j],
      T: ds.T[j],
      S: ds.S[j],
      R: ds.R[j],
    })), [ds]);

  return (
    <section className="section" id="l4-choque" aria-labelledby="l4-h-choque">
      <div className="section-head">
        <h2 id="l4-h-choque">8 · {pt ? 'Um choque às 03h: o que cai em cada componente' : 'A shock at 03h: what falls into each component'}</h2>
      </div>
      <p className="lead" style={{ maxWidth: 'none' }}>
        {pt
          ? 'Um ônibus de treinadores chega às 03h e acrescenta +3 Pokémon. Como a decomposição muda?'
          : 'A bus of trainers arrives at 03h and adds +3 Pokémon. How does the decomposition change?'}
      </p>

      <div className="grid grid-2">
        <article className="panel">
          <h3>{pt ? 'Novos coeficientes' : 'New coefficients'}</h3>
          <div className="formula">{`θ_T = (${ds.theta_T.map((v) => fx(v, 4, lang)).join(', ')})
θ_S = (${ds.theta_S.map((v) => fx(v, 4, lang)).join(', ')})
u   = (${ds.u.map((v) => fx(v, 4, lang)).join(', ')})`}</div>
        </article>
        <article className="panel panel--gold">
          <h3>{pt ? 'Novas participações' : 'New shares'}</h3>
          <div className="formula">{`ε_T = ${fx(ds.eps_T * 100, 2, lang)}%
ε_S = ${fx(ds.eps_S * 100, 2, lang)}%
ε_R = ${fx(ds.eps_R * 100, 2, lang)}%`}</div>
          <p className="small" style={{ margin: 0 }}>
            {pt
              ? 'O pico se espalha pelas três componentes; o resíduo guarda o que nem a reta nem os ciclos expressam.'
              : 'The spike spreads across all three components; the residual holds what neither the line nor the cycles express.'}
          </p>
        </article>
      </div>

      <article className="panel" style={{ marginTop: 20 }}>
        <h3>{pt ? 'Previsão com choque' : 'Forecast with shock'}</h3>
        <div style={{ width: '100%', height: 260 }}>
          <ResponsiveContainer>
            <LineChart data={shockData} margin={{ top: 10, right: 16, bottom: 22, left: 4 }}>
              <CartesianGrid stroke="#2a3547" strokeDasharray="3 3" />
              <XAxis dataKey="hour" stroke="#a9b6c8" fontSize={11} />
              <YAxis domain={['auto', 'auto']} stroke="#a9b6c8" fontSize={11} width={44} />
              <Tooltip
                contentStyle={{ background: '#0d1b2a', border: '1px solid #29d3e8', fontFamily: 'var(--font-mono)', fontSize: 12 }}
                formatter={(v: number, n: string) => [fx(v, 2, lang), n]}
                labelFormatter={(h) => `${pt ? 'Hora' : 'Hour'}: ${h}`}
              />
              <Legend wrapperStyle={{ paddingTop: 12 }} formatter={(v) =>
                v === 'original' ? (pt ? 'ŷ original' : 'original ŷ') :
                v === 'shock' ? (pt ? 'ŷ + choque' : 'ŷ + shock') :
                v === 'T' ? 'T' : v === 'S' ? 'S' : 'R'
              } />
              <Line dataKey="original" stroke="#a9b6c8" strokeWidth={1.5} strokeDasharray="5 3" dot={false} isAnimationActive={false} />
              <Line dataKey="shock" stroke="#ffd25e" strokeWidth={2.5} dot={{ r: 4 }} isAnimationActive={false} />
              <Line dataKey="R" stroke="#4cc46a" strokeWidth={2} dot={false} isAnimationActive={false} />
              <ReferenceLine x="03h" stroke="#ff6b6b" strokeDasharray="3 3" />
            </LineChart>
          </ResponsiveContainer>
        </div>
        <p className="small muted" style={{ margin: 0 }}>
          {pt
            ? 'A linha verde mostra o resíduo R: o pico pontual que os ciclos não capturam.'
            : 'The green line shows the residual R: the point spike that the cycles cannot capture.'}
        </p>
      </article>
    </section>
  );
}

// ============================================================================
// Part 9: Abductive explanation
// ============================================================================
function Part9Abductive() {
  const { lang } = useLang();
  const pt = lang === 'pt';

  const a = abdutiva;

  return (
    <section className="section" id="l4-abdutiva" aria-labelledby="l4-h-abdutiva">
      <div className="section-head">
        <h2 id="l4-h-abdutiva">9 · {pt ? 'Uma garantia formal: a explicação abdutiva' : 'A formal guarantee: the abductive explanation'}</h2>
      </div>
      <p className="lead" style={{ maxWidth: 'none' }}>
        {pt
          ? 'Os Integrated Gradients dizem quais entradas contribuíram mais. Mas não garantem que fixar só essas entradas seja suficiente. A explicação abdutiva faz essa garantia.'
          : 'Integrated Gradients say which inputs contributed most. But they do not guarantee that fixing only those inputs is sufficient. The abductive explanation provides that guarantee.'}
      </p>

      <article className="panel">
        <h3>{pt ? 'O problema' : 'The problem'}</h3>
        <p className="small">
          {pt
            ? `Uma Pokédex maior com 4 neurônios na última camada e ativação tanh (caixa [−1, 1]⁴). A propriedade "a tendência continua subindo com ao menos metade da inclinação": θ_T,1 ≥ ξ = ${fx(abd_xi, 4, lang)}.`
            : `A larger Pokédex with 4 neurons in the last layer and tanh activation (box [−1, 1]⁴). The property "the trend keeps rising with at least half the slope": θ_T,1 ≥ ξ = ${fx(abd_xi, 4, lang)}.`}
        </p>
        <div className="formula">{`θ_T,1 = wᵀh + w₀ = ${abd_w.map((v) => fx(v, 2, lang)).join('·h + ')} + ${fx(abd_w0, 2, lang)}
w = (${abd_w.map((v) => fx(v, 2, lang)).join(', ')}),  w₀ = ${fx(abd_w0, 2, lang)}
h* = (${abd_h.map((v) => fx(v, 2, lang)).join(', ')})
θ* = ${fx(abd_theta, 4, lang)},  ξ = θ*/2 = ${fx(abd_xi, 4, lang)}`}</div>
      </article>

      <article className="panel" style={{ marginTop: 20 }}>
        <h3>{pt ? 'Ganhos δ e ordem gulosa' : 'Gains δ and greedy order'}</h3>
        <div className="formula">{`Γ(∅) = w₀ − Σ|wᵢ| = ${fx(abd_w0, 2, lang)} − ${abd_w.map((v) => fx(Math.abs(v), 2, lang)).join(' − ')} = ${fx(a.gamma0, 4, lang)}

δᵢ = wᵢ hᵢ* + |wᵢ|
δ₁ = ${fx(abd_w[0], 2, lang)}·${fx(abd_h[0], 2, lang)} + ${fx(Math.abs(abd_w[0]), 2, lang)} = ${fx(a.delta[0], 4, lang)}
δ₂ = ${fx(abd_w[1], 2, lang)}·${pfx(abd_h[1], 2, lang)} + ${fx(Math.abs(abd_w[1]), 2, lang)} = ${fx(a.delta[1], 4, lang)}
δ₃ = ${fx(abd_w[2], 2, lang)}·${fx(abd_h[2], 2, lang)} + ${fx(Math.abs(abd_w[2]), 2, lang)} = ${fx(a.delta[2], 4, lang)}
δ₄ = ${fx(abd_w[3], 2, lang)}·${fx(abd_h[3], 2, lang)} + ${fx(Math.abs(abd_w[3]), 2, lang)} = ${fx(a.delta[3], 4, lang)}

${pt ? 'Ordem gulosa (decrescente em δ)' : 'Greedy order (decreasing in δ)'}: h${a.ordem.join(', h')}`}</div>
      </article>

      <article className="panel" style={{ marginTop: 20 }}>
        <h3>{pt ? 'Acumulado e explicação' : 'Cumulative and explanation'}</h3>
        <div className="table-wrap">
          <table className="hud" style={{ fontSize: '.78rem' }}>
            <thead>
              <tr>
                <th>k</th>
                <th>{pt ? 'fixa' : 'fixes'}</th>
                <th>Γ</th>
                <th>≥ ξ?</th>
              </tr>
            </thead>
            <tbody>
              {a.acum.map((g, k) => {
                const fixed = k === 0 ? '∅' : `{h${a.ordem.slice(0, k).join(', h')}}`;
                const ok = g >= abd_xi;
                return (
                  <tr key={k} className={ok && (k === 0 || a.acum[k - 1] < abd_xi) ? 'current' : ''}>
                    <td>{k}</td>
                    <td>{fixed}</td>
                    <td className="gold">{fx(g, 4, lang)}</td>
                    <td className={ok ? 'ok' : 'bad'}>{ok ? '✓' : '✗'}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <p className="small">
          {pt
            ? `Explicação mínima: A = {h${a.A.join(', h')}} com |A| = ${a.kstar}. Força bruta confirma: ${a.minimos_forca_bruta.length} mínimo(s) de tamanho ${a.kstar}.`
            : `Minimal explanation: A = {h${a.A.join(', h')}} with |A| = ${a.kstar}. Brute force confirms: ${a.minimos_forca_bruta.length} minimum(s) of size ${a.kstar}.`}
        </p>
      </article>

      <article className="panel panel--gold" style={{ marginTop: 20 }}>
        <h3>{pt ? 'Comparação com a ordem dos IG' : 'Comparison with the IG order'}</h3>
        <div className="formula">{`|wᵢ hᵢ*| = (${abd_w.map((wi, i) => fx(Math.abs(wi * abd_h[i]), 4, lang)).join(', ')})
${pt ? 'Ordem IG' : 'IG order'}: h${a.ordem_ig.join(', h')}

${pt ? 'Acumulado com ordem IG' : 'Cumulative with IG order'}: ${a.acum_ig.map((v) => fx(v, 4, lang)).join(' → ')}
k_IG = ${a.k_ig}   (${pt ? 'precisa de todos os 4' : 'needs all 4'})`}</div>
        <p className="small" style={{ margin: 0 }}>
          {pt
            ? `A ordem IG (${a.ordem_ig.map((i) => `h${i}`).join(', ')}) precisa de k = ${a.k_ig} neurônios. h₂ contribui pouco agora (${fx(abd_w[1] * abd_h[1], 4, lang)}), mas solto poderia derrubar a inclinação em ${fx(Math.abs(abd_w[1]), 2, lang)}.`
            : `The IG order (${a.ordem_ig.map((i) => `h${i}`).join(', ')}) needs k = ${a.k_ig} neurons. h₂ contributes little now (${fx(abd_w[1] * abd_h[1], 4, lang)}), but free it could drop the slope by ${fx(Math.abs(abd_w[1]), 2, lang)}.`}
        </p>
      </article>

      <Note title={pt ? 'A garantia vale na última camada e é relativa à caixa' : 'The guarantee holds at the last layer and is relative to the box'}>
        {pt
          ? 'A explicação abdutiva garante que, se os neurônios de A ficarem fixos nos valores observados e os outros variarem livremente na caixa [−1, 1], a propriedade continua valendo. Não é uma explicação nas variáveis de entrada; é uma explicação na representação interna do modelo.'
          : 'The abductive explanation guarantees that, if the neurons in A stay fixed at the observed values and the others vary freely in the box [−1, 1], the property still holds. It is not an explanation in the input variables; it is an explanation in the model\'s internal representation.'}
      </Note>
    </section>
  );
}
