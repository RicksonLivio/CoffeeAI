# Relay do LLM da Aula 5 (RAG) — Cloudflare Worker

Recebe do laboratório de RAG a pergunta e os trechos escolhidos e chama o modelo duas vezes, em paralelo e no mesmo provedor: uma só com a pergunta (cru) e outra com os trechos (RAG). Extração, embeddings, busca e reranking rodam no navegador; só esta chamada passa por aqui, porque as chaves de API não podem ir para o navegador.

- **Provedores:** Groq (`openai/gpt-oss-20b`, raciocínio baixo) como principal; DeepSeek (`deepseek-flash`, modo de raciocínio desligado) quando o Groq responde 429 ou falha. Depois de um 429, o isolate fica sem usar o Groq pelo tempo do `Retry-After`.
- **Proteções:** só a origem do site (403 para as outras), corpo até 32 KB, pergunta até 500 caracteres, até 8 trechos e 12.000 caracteres, respostas curtas, 8 comparações por minuto por sessão e 40 por IP (bindings de Rate Limiting, com janela em memória como reserva), cache de pedidos iguais e erros genéricos. Nada identificável é registrado; o DeepSeek recebe só um id anônimo de sessão (`user_id`).
- **Contrato:** `POST /` com `{ sessao, pergunta, trechos: [{ id, texto }], modo: 'ambos' | 'rag' | 'cru' }` → `{ provedor, modelo, cru?, rag?, cache }`, cada resposta com `texto`, `tokens_entrada`, `tokens_saida` e `ms`.

## Publicar

```bash
cd relay/rag-worker
npx wrangler secret put GROQ_API_KEY
npx wrangler secret put DEEPSEEK_API_KEY
npx wrangler deploy
```

Testes: `tests/rag-worker.test.ts` (provedores simulados via `fetch`).
