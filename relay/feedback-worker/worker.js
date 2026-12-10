// Cloudflare Worker: feedback relay for CoffeeAI.
// Receives anonymous feedback from the browser, validates it,
// and dispatches a repository_dispatch event to GitHub Actions.
// No IP, user-agent, or identifying headers are forwarded or logged.
import { validateFeedback } from './validate.js';

const ALLOWED_ORIGINS = [
  'https://ricksonlivio.github.io',
  'http://localhost:5173',
  'http://localhost:5174',
  'http://localhost:4173',
  'http://localhost:4174',
];

const MAX_BODY_BYTES = 8192;

function corsHeaders(origin) {
  if (!origin || !ALLOWED_ORIGINS.includes(origin)) return {};
  return {
    'Access-Control-Allow-Origin': origin,
    'Access-Control-Allow-Methods': 'POST, OPTIONS',
    'Access-Control-Allow-Headers': 'Content-Type',
    'Access-Control-Max-Age': '86400',
  };
}

export default {
  async fetch(request, env) {
    const origin = request.headers.get('Origin') || '';
    const cors = corsHeaders(origin);

    // Preflight
    if (request.method === 'OPTIONS') {
      return new Response(null, { status: 204, headers: cors });
    }

    // Only POST
    if (request.method !== 'POST') {
      return new Response(JSON.stringify({ error: 'Method not allowed' }), {
        status: 405,
        headers: { ...cors, 'Content-Type': 'application/json' },
      });
    }

    // Only the site itself may submit: other websites (and requests without Origin) are refused
    // before anything is dispatched. CORS alone would only hide the response, not block the write.
    if (!ALLOWED_ORIGINS.includes(origin)) {
      return new Response(JSON.stringify({ error: 'Forbidden' }), {
        status: 403,
        headers: { 'Content-Type': 'application/json' },
      });
    }

    // Body size limit
    const contentLength = parseInt(request.headers.get('Content-Length') || '0', 10);
    if (contentLength > MAX_BODY_BYTES) {
      return new Response(JSON.stringify({ error: 'Payload too large' }), {
        status: 413,
        headers: { ...cors, 'Content-Type': 'application/json' },
      });
    }

    let body;
    try {
      const text = await request.text();
      if (text.length > MAX_BODY_BYTES) {
        return new Response(JSON.stringify({ error: 'Payload too large' }), {
          status: 413,
          headers: { ...cors, 'Content-Type': 'application/json' },
        });
      }
      body = JSON.parse(text);
    } catch {
      return new Response(JSON.stringify({ error: 'Invalid JSON' }), {
        status: 400,
        headers: { ...cors, 'Content-Type': 'application/json' },
      });
    }

    const result = validateFeedback(body);

    // Honeypot: answer 200 to bots, but don't dispatch.
    if (!result.ok && result.error === '__honeypot__') {
      return new Response(JSON.stringify({ status: 'accepted' }), {
        status: 200,
        headers: { ...cors, 'Content-Type': 'application/json' },
      });
    }

    if (!result.ok) {
      return new Response(JSON.stringify({ error: result.error }), {
        status: 400,
        headers: { ...cors, 'Content-Type': 'application/json' },
      });
    }

    // Dispatch to GitHub Actions — only the validated payload, nothing identifying.
    const token = env.GITHUB_TOKEN;
    if (!token) {
      return new Response(JSON.stringify({ error: 'Service unavailable' }), {
        status: 503,
        headers: { ...cors, 'Content-Type': 'application/json' },
      });
    }

    try {
      const ghRes = await fetch(
        'https://api.github.com/repos/RicksonLivio/CoffeeAI/dispatches',
        {
          method: 'POST',
          headers: {
            Authorization: `Bearer ${token}`,
            Accept: 'application/vnd.github+json',
            'X-GitHub-Api-Version': '2022-11-28',
            'User-Agent': 'CoffeeAI-Feedback-Worker/1.0',
            'Content-Type': 'application/json',
          },
          body: JSON.stringify({
            event_type: 'feedback',
            client_payload: result.data,
          }),
        }
      );

      if (ghRes.status >= 200 && ghRes.status < 300) {
        return new Response(JSON.stringify({ status: 'accepted' }), {
          status: 202,
          headers: { ...cors, 'Content-Type': 'application/json' },
        });
      }

      // Generic error — don't leak GitHub details.
      return new Response(JSON.stringify({ error: 'Service error' }), {
        status: 502,
        headers: { ...cors, 'Content-Type': 'application/json' },
      });
    } catch {
      return new Response(JSON.stringify({ error: 'Service error' }), {
        status: 502,
        headers: { ...cors, 'Content-Type': 'application/json' },
      });
    }
  },
};
