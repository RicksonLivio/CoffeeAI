import { useCallback, useEffect, useRef, useState, type FormEvent } from 'react';
import { useLang } from '../../i18n';

const ENDPOINT = import.meta.env.VITE_FEEDBACK_ENDPOINT || '';

const AULAS = [
  'Aula 0 · Introdução à IA',
  'Aula 1 · Perceptron e MLP',
  'Aula 2 · CNN',
  'Aula 3 · Séries temporais',
  'Aula 4 · RNN',
  'Geral',
];

const TEXT_MAX = 2000;

type FormStatus = 'idle' | 'sending' | 'success' | 'error';

interface FeedbackItem {
  id: string;
  criado_em: string;
  aula: string;
  nota: number | null;
  texto: string;
}

function Stars({ nota }: { nota: number | null }) {
  if (nota === null) return null;
  return (
    <span aria-label={`${nota}/5`} role="img" style={{ color: 'var(--gold-400)', letterSpacing: '2px' }}>
      {'★'.repeat(nota)}{'☆'.repeat(5 - nota)}
    </span>
  );
}

export default function FeedbackSection({ initialOpen }: { initialOpen: boolean }) {
  const { lang } = useLang();
  const pt = lang === 'pt';

  const [formOpen, setFormOpen] = useState(initialOpen);
  const [viewOpen, setViewOpen] = useState(false);

  // Form state
  const [aula, setAula] = useState('Geral');
  const [nota, setNota] = useState<number | null>(null);
  const [texto, setTexto] = useState('');
  const [status, setStatus] = useState<FormStatus>('idle');
  const formRef = useRef<HTMLDivElement>(null);

  // Viewer state
  const [feedbacks, setFeedbacks] = useState<FeedbackItem[]>([]);
  const [viewStatus, setViewStatus] = useState<'idle' | 'loading' | 'error' | 'empty'>('idle');
  const [viewError, setViewError] = useState('');

  // Scroll into view when opened via URL
  useEffect(() => {
    if (initialOpen && formRef.current) {
      formRef.current.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  }, [initialOpen]);

  const toggleForm = useCallback(() => {
    const next = !formOpen;
    setFormOpen(next);
    if (next) {
      setViewOpen(false);
      setTimeout(() => formRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' }), 0);
    }
  }, [formOpen]);

  const toggleView = useCallback(() => {
    const next = !viewOpen;
    setViewOpen(next);
    if (next) {
      setFormOpen(false);
      fetchFeedbacks();
      setTimeout(() => formRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' }), 0);
    }
  }, [viewOpen]);

  async function fetchFeedbacks() {
    setViewStatus('loading');
    try {
      const res = await fetch(
        'https://api.github.com/repos/RicksonLivio/CoffeeAI/contents/feedback/index.json?ref=feedback',
        { headers: { Accept: 'application/vnd.github.raw+json' } }
      );
      if (res.status === 404) {
        setFeedbacks([]);
        setViewStatus('empty');
        return;
      }
      if (res.status === 403 || res.status === 429) {
        setViewError(pt ? 'Limite de requisições atingido. Tente em alguns minutos.' : 'Rate limit reached. Try again in a few minutes.');
        setViewStatus('error');
        return;
      }
      if (!res.ok) {
        setViewError(pt ? 'Erro ao carregar feedbacks.' : 'Error loading feedback.');
        setViewStatus('error');
        return;
      }
      const data = await res.json();
      if (!Array.isArray(data)) {
        setFeedbacks([]);
        setViewStatus('empty');
        return;
      }
      // Validate shape defensively.
      const valid = data.filter(
        (item: unknown): item is FeedbackItem =>
          item !== null &&
          typeof item === 'object' &&
          typeof (item as FeedbackItem).id === 'string' &&
          typeof (item as FeedbackItem).criado_em === 'string' &&
          typeof (item as FeedbackItem).aula === 'string' &&
          typeof (item as FeedbackItem).texto === 'string'
      );
      setFeedbacks(valid);
      setViewStatus(valid.length === 0 ? 'empty' : 'idle');
    } catch {
      setViewError(pt ? 'Erro de conexão.' : 'Connection error.');
      setViewStatus('error');
    }
  }

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    if (!ENDPOINT) return;
    setStatus('sending');

    try {
      const res = await fetch(ENDPOINT, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          aula,
          nota,
          texto: texto.trim(),
          _hp: '', // honeypot — always empty from the real form
        }),
      });
      if (res.ok || res.status === 202) {
        setStatus('success');
        setTexto('');
        setNota(null);
      } else {
        setStatus('error');
      }
    } catch {
      setStatus('error');
    }
  }

  const noEndpoint = !ENDPOINT;

  return (
    <section className="section" id="feedback-section" ref={formRef} aria-labelledby="feedback-title">
      <div className="section-head">
        <h2 id="feedback-title">{pt ? 'Feedback' : 'Feedback'}</h2>
      </div>

      <div style={{ display: 'flex', gap: '12px', flexWrap: 'wrap', marginBottom: '16px' }}>
        <button
          className={`btn ${formOpen ? 'btn--ghost' : 'btn--gold'} btn--sm`}
          onClick={toggleForm}
          aria-expanded={formOpen}
          aria-controls="feedback-form-panel"
        >
          {formOpen ? '▴ ' : '✎ '}
          {pt ? 'Feedback sobre as aulas' : 'Feedback on the lessons'}
        </button>
        <button
          className={`btn ${viewOpen ? 'btn--ghost' : 'btn--gold'} btn--sm`}
          onClick={toggleView}
          aria-expanded={viewOpen}
          aria-controls="feedback-view-panel"
        >
          {viewOpen ? '▴ ' : '☰ '}
          {pt ? 'Ver feedbacks' : 'See feedback'}
        </button>
      </div>

      {/* ---- Form ---- */}
      {formOpen && (
        <div id="feedback-form-panel" className="panel" style={{ marginBottom: '16px' }}>
          {noEndpoint ? (
            <p className="muted" style={{ margin: 0 }}>
              {pt ? '⚠ Envio ainda não configurado.' : '⚠ Submission not yet configured.'}
            </p>
          ) : status === 'success' ? (
            <div>
              <p className="gold" style={{ margin: '0 0 12px' }}>
                {pt ? '✓ Obrigado! Seu feedback aparece em ~1 minuto.' : '✓ Thank you! Your feedback appears in ~1 minute.'}
              </p>
              <button className="btn btn--ghost btn--sm" onClick={() => setStatus('idle')}>
                {pt ? 'Enviar outro' : 'Send another'}
              </button>
            </div>
          ) : (
            <form onSubmit={handleSubmit}>
              <p className="small muted" style={{ marginBottom: '12px' }}>
                {pt
                  ? '🔒 Anônimo: nenhum nome, e-mail ou IP é armazenado. O texto será público no repositório.'
                  : '🔒 Anonymous: no name, email or IP is stored. The text will be public in the repository.'}
              </p>

              <div className="field">
                <label className="label" htmlFor="fb-aula">{pt ? 'Aula' : 'Lesson'}</label>
                <select id="fb-aula" value={aula} onChange={(e) => setAula(e.target.value)}>
                  {AULAS.map((a) => <option key={a} value={a}>{a}</option>)}
                </select>
              </div>

              <div className="field">
                <label className="label" htmlFor="fb-nota">{pt ? 'Nota (opcional)' : 'Score (optional)'}</label>
                <div style={{ display: 'flex', gap: '8px', alignItems: 'center' }}>
                  {[1, 2, 3, 4, 5].map((n) => (
                    <button
                      type="button"
                      key={n}
                      className={`btn btn--sm ${nota === n ? 'btn--gold' : 'btn--ghost'}`}
                      style={{ minWidth: '40px', padding: '6px 10px' }}
                      onClick={() => setNota(nota === n ? null : n)}
                      aria-label={`${n} ${n === 1 ? (pt ? 'estrela' : 'star') : (pt ? 'estrelas' : 'stars')}`}
                      aria-pressed={nota === n}
                    >
                      {n} ★
                    </button>
                  ))}
                </div>
              </div>

              <div className="field">
                <div className="row">
                  <label className="label" htmlFor="fb-texto">{pt ? 'Texto' : 'Text'} *</label>
                  <span className="small muted">{texto.length}/{TEXT_MAX}</span>
                </div>
                <textarea
                  id="fb-texto"
                  value={texto}
                  onChange={(e) => setTexto(e.target.value.slice(0, TEXT_MAX))}
                  required
                  minLength={1}
                  maxLength={TEXT_MAX}
                  rows={4}
                  style={{
                    width: '100%',
                    fontFamily: 'var(--font-body)',
                    fontSize: '.95rem',
                    background: 'var(--navy-900)',
                    color: 'var(--steel-100)',
                    border: '1px solid var(--steel-600)',
                    padding: '10px',
                    resize: 'vertical',
                  }}
                  placeholder={pt ? 'Escreva seu feedback aqui…' : 'Write your feedback here…'}
                />
              </div>

              {/* Honeypot — hidden from real users */}
              <div style={{ position: 'absolute', left: '-9999px' }} aria-hidden="true">
                <label htmlFor="fb-hp">Leave blank</label>
                <input id="fb-hp" type="text" tabIndex={-1} autoComplete="off" name="_hp" />
              </div>

              {status === 'error' && (
                <p className="small" style={{ color: 'var(--alert-500)', margin: '0 0 8px' }}>
                  {pt ? 'Erro ao enviar. Tente novamente.' : 'Error submitting. Please try again.'}
                </p>
              )}

              <button
                type="submit"
                className="btn btn--gold btn--sm"
                disabled={status === 'sending' || texto.trim().length === 0}
              >
                {status === 'sending'
                  ? (pt ? 'Enviando…' : 'Sending…')
                  : (pt ? 'Enviar feedback' : 'Send feedback')}
              </button>
            </form>
          )}
        </div>
      )}

      {/* ---- Viewer ---- */}
      {viewOpen && (
        <div id="feedback-view-panel" className="panel">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '12px', flexWrap: 'wrap', gap: '8px' }}>
            <span className="label">
              {viewStatus === 'loading'
                ? (pt ? 'Carregando…' : 'Loading…')
                : `${feedbacks.length} feedback${feedbacks.length !== 1 ? 's' : ''}`}
            </span>
            <button className="btn btn--ghost btn--sm" onClick={fetchFeedbacks} disabled={viewStatus === 'loading'}>
              ↻ {pt ? 'Atualizar' : 'Refresh'}
            </button>
          </div>

          {viewStatus === 'error' && (
            <p className="small" style={{ color: 'var(--alert-500)' }}>{viewError}</p>
          )}

          {viewStatus === 'empty' && (
            <p className="muted">{pt ? 'Nenhum feedback ainda.' : 'No feedback yet.'}</p>
          )}

          {feedbacks.length > 0 && (
            <ul className="arrows" style={{ listStyle: 'none', padding: 0 }}>
              {feedbacks.map((fb) => (
                <li key={fb.id} style={{ marginBottom: '16px', borderBottom: '1px solid var(--steel-600)', paddingBottom: '12px' }}>
                  <div style={{ display: 'flex', gap: '12px', flexWrap: 'wrap', alignItems: 'center', marginBottom: '4px' }}>
                    <span className="chip">{fb.aula}</span>
                    <Stars nota={fb.nota ?? null} />
                    <span className="small muted">
                      {(() => {
                        try { return new Date(fb.criado_em).toLocaleDateString(pt ? 'pt-BR' : 'en-US', { year: 'numeric', month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' }); }
                        catch { return fb.criado_em; }
                      })()}
                    </span>
                  </div>
                  <p style={{ margin: 0, whiteSpace: 'pre-wrap', wordBreak: 'break-word' }}>{fb.texto}</p>
                </li>
              ))}
            </ul>
          )}
        </div>
      )}
    </section>
  );
}
