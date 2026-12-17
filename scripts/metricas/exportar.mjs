// Copies the anonymous usage totals of the lesson relay to the `metricas` branch.
// Run by .github/workflows/metricas.yml (daily, or by hand with a date).
//
// Env: METRICAS_DIR (checkout of the `metricas` branch), ENDPOINT (relay URL),
//      DIAS (optional, "2026-12-17" or "2026-12-16,2026-12-17"; default: yesterday and today, São Paulo).
// Writes dias/AAAA-MM-DD.json (raw rows + summary), resumo.json (one line per day) and README.md.
import { mkdirSync, readFileSync, readdirSync, writeFileSync, existsSync } from 'node:fs';
import { join } from 'node:path';

const DIR = process.env.METRICAS_DIR || 'metricas-data';
const ENDPOINT = (process.env.ENDPOINT || 'https://coffeeai-rag.ricksonlivio.workers.dev').replace(/\/$/, '');

export function diaSP(ms) {
  return new Intl.DateTimeFormat('en-CA', { timeZone: 'America/Sao_Paulo', year: 'numeric', month: '2-digit', day: '2-digit' }).format(new Date(ms));
}

export function diasPedidos(env, agora = Date.now()) {
  const raw = (env || '').trim();
  if (!raw) return [diaSP(agora - 86400000), diaSP(agora)];
  const dias = raw.split(/[\s,]+/).filter(Boolean);
  for (const d of dias) if (!/^\d{4}-\d{2}-\d{2}$/.test(d)) throw new Error(`Invalid date: ${d}`);
  return dias;
}

/** One line of resumo.json from a day's summary. */
export function linha(r) {
  const modo = r.perguntas_detalhe?.modo || {};
  return {
    dia: r.dia,
    visitantes: r.visitantes,
    visitas: r.visitas,
    aulas_abertas: r.aulas_abertas,
    laboratorio: r.laboratorio_aberto,
    perguntas: r.perguntas,
    perguntas_rag: modo.rag || 0,
    perguntas_cru: modo.cru || 0,
    perguntas_ambos: modo.ambos || 0,
    llm_status: r.llm?.status || {},
  };
}

export function readme(linhas) {
  const t = linhas.slice().reverse().map((l) => {
    const aulas = Object.entries(l.aulas_abertas || {}).map(([n, v]) => `${n}: ${v}`).join(', ') || '–';
    return `| ${l.dia} | ${l.visitantes} | ${l.visitas} | ${aulas} | ${l.laboratorio} | ${l.perguntas} | ${l.perguntas_rag} / ${l.perguntas_cru} / ${l.perguntas_ambos} |`;
  });
  return [
    '# CoffeeAI · métricas anônimas',
    '',
    'Totais por dia (horário de São Paulo), copiados todo dia do relay da Aula 5 por `.github/workflows/metricas.yml`.',
    'Sem IP, sem cookies e sem o texto das perguntas. Visitantes únicos usam um id aleatório que o navegador troca todo dia.',
    'Detalhes por hora, por montagem do laboratório e por resultado em `dias/AAAA-MM-DD.json`.',
    '',
    '| dia | visitantes | visitas | aulas abertas | laboratório | perguntas | RAG / crua / as duas |',
    '|---|---|---|---|---|---|---|',
    ...t,
    '',
  ].join('\n');
}

async function main() {
  const dias = diasPedidos(process.env.DIAS);
  mkdirSync(join(DIR, 'dias'), { recursive: true });
  for (const dia of dias) {
    const res = await fetch(`${ENDPOINT}/metricas?dia=${dia}`, { headers: { 'User-Agent': 'coffeeai-metricas-action' } });
    if (res.status === 405 || res.status === 404 || res.status === 503) {
      console.log(`${dia}: o relay ainda não tem /metricas (HTTP ${res.status}); faça o deploy de relay/rag-worker.`);
      return;
    }
    if (!res.ok) throw new Error(`${dia}: HTTP ${res.status}`);
    const { resumo, bruto } = await res.json();
    if (!bruto.linhas.length && !existsSync(join(DIR, 'dias', `${dia}.json`))) { console.log(`${dia}: sem dados`); continue; }
    writeFileSync(join(DIR, 'dias', `${dia}.json`), `${JSON.stringify({ resumo, bruto }, null, 1)}\n`);
    console.log(`${dia}: ${resumo.visitantes} visitantes, ${resumo.visitas} visitas, ${resumo.perguntas} perguntas`);
  }
  const linhas = readdirSync(join(DIR, 'dias')).filter((f) => /^\d{4}-\d{2}-\d{2}\.json$/.test(f)).sort()
    .map((f) => linha(JSON.parse(readFileSync(join(DIR, 'dias', f), 'utf-8')).resumo));
  writeFileSync(join(DIR, 'resumo.json'), `${JSON.stringify(linhas, null, 1)}\n`);
  writeFileSync(join(DIR, 'README.md'), readme(linhas));
}

if (import.meta.url === `file://${process.argv[1]}`) {
  main().catch((e) => { console.error(e.message); process.exit(1); });
}
