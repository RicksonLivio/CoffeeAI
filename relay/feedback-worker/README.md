# Relay de Feedback — Cloudflare Worker

Worker que recebe feedback anônimo do site CoffeeAI e dispara um `repository_dispatch` no GitHub Actions para salvar os dados.

## O que ele faz

1. Recebe um `POST` com JSON `{ aula, nota, texto }` do navegador.
2. Valida os campos (mesma lógica compartilhada com o GitHub Actions).
3. Descarta silenciosamente envios com o campo honeypot preenchido (responde 200 para bots).
4. **Não repassa** IP, User-Agent, cookies ou qualquer informação identificável.
5. Dispara `POST https://api.github.com/repos/RicksonLivio/CoffeeAI/dispatches` com `event_type: 'feedback'` e o payload validado.

## Deploy passo a passo

### 1. Criar um GitHub PAT (fine-grained)

1. Vá em **GitHub → Settings → Developer settings → Personal access tokens → Fine-grained tokens**.
2. Clique em **Generate new token**.
3. **Resource owner:** sua conta.
4. **Repository access:** Only select repositories → **RicksonLivio/CoffeeAI**.
5. **Permissions → Repository permissions → Contents:** Read and write (necessário para `repository_dispatch`).
6. Gere o token e copie-o (ele não será mostrado de novo).

### 2. Instalar o Wrangler e fazer login

```bash
npx wrangler login
```

### 3. Configurar o segredo do GitHub Token

```bash
cd relay/feedback-worker
npx wrangler secret put GITHUB_TOKEN
# Cole o PAT quando solicitado.
```

### 4. Fazer deploy do Worker

```bash
npx wrangler deploy
```

O Wrangler mostrará a URL do Worker (ex: `https://coffeeai-feedback.<seu-subdominio>.workers.dev`).

### 5. Configurar a variável no repositório GitHub

1. Vá em **GitHub → RicksonLivio/CoffeeAI → Settings → Secrets and variables → Actions → Variables**.
2. Clique em **New repository variable**.
3. Nome: `FEEDBACK_ENDPOINT`
4. Valor: a URL do Worker (ex: `https://coffeeai-feedback.xxx.workers.dev`).

O próximo deploy do site (push na `main`) usará essa URL automaticamente.

## Desenvolvimento local

```bash
cd relay/feedback-worker
npx wrangler dev
# O Worker estará em http://localhost:8787
```

Para testar, faça um POST:

```bash
curl -X POST http://localhost:8787 \
  -H "Content-Type: application/json" \
  -H "Origin: http://localhost:5174" \
  -d '{"aula":"Geral","texto":"Teste local"}'
```

## Rate limiting (opcional)

O Cloudflare oferece bindings de rate limiting que podem ser adicionados ao `wrangler.toml`. Veja o comentário no arquivo para a configuração. Com isso, você limita quantas requisições por minuto cada IP pode fazer ao Worker, sem precisar de código adicional.

## Segurança

- O token do GitHub fica apenas no Cloudflare (via `wrangler secret`), **nunca** no código ou no navegador.
- O Worker não registra (log) nenhum dado do visitante.
- Origens permitidas: `https://ricksonlivio.github.io`, `http://localhost:5173`, `http://localhost:5174`, `http://localhost:4173`, `http://localhost:4174`.
