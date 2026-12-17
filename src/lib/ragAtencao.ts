/**
 * Lesson 5: a toy forward pass that shows why RAG changes the answer without changing a weight.
 * One attention head (the "PUPD" token looks at the context), two ReLU neurons and a softmax over
 * two next tokens, all with fixed weights from src/content/ragAtencao.json. Only the context changes:
 * the question alone, or the excerpt followed by the question.
 */

export interface Toy {
  consulta: { token: string; q: number[] };
  pergunta: TokenToy[];
  trecho: TokenToy[];
  neuronios: { nome: string; w: number[]; b: number }[];
  saida: { t: string; w: number[] }[];
}

export interface TokenToy { t: string; k: number[]; v: number[] }
export interface PassoToy {
  contexto: TokenToy[];
  /** q·k/√d for each context token. */
  notas: number[];
  /** softmax of the scores: how much the query token looks at each token. */
  atencao: number[];
  /** the attention output: Σ αᵢ·vᵢ */
  h: number[];
  /** each neuron: ReLU(w·h + b) */
  neuronios: { nome: string; soma: number; a: number }[];
  /** logits and probabilities of the next token */
  saida: { t: string; z: number; p: number }[];
}

const dot = (a: number[], b: number[]) => a.reduce((s, x, i) => s + x * b[i], 0);
const softmax = (xs: number[]) => {
  const m = Math.max(...xs);
  const e = xs.map((x) => Math.exp(x - m));
  const t = e.reduce((s, x) => s + x, 0);
  return e.map((x) => x / t);
};

export function passoToy(toy: Toy, comTrecho: boolean): PassoToy {
  // Causal attention: the excerpt comes first in the prompt, then the question up to "PUPD".
  const contexto: TokenToy[] = comTrecho ? [...toy.trecho, ...toy.pergunta] : [...toy.pergunta];
  const q = toy.consulta.q;
  const notas = contexto.map((c) => dot(q, c.k) / Math.sqrt(q.length));
  const atencao = softmax(notas);
  const h = q.map((_, j) => contexto.reduce((s, c, i) => s + atencao[i] * c.v[j], 0));
  const neuronios = toy.neuronios.map((n) => {
    const soma = dot(n.w, h) + n.b;
    return { nome: n.nome, soma, a: Math.max(0, soma) };
  });
  const a = neuronios.map((n) => n.a);
  const z = toy.saida.map((s) => dot(s.w, a));
  const p = softmax(z);
  return { contexto, notas, atencao, h, neuronios, saida: toy.saida.map((s, i) => ({ t: s.t, z: z[i], p: p[i] })) };
}

