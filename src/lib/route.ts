/** Pure hash-routing helpers, extracted for testability. */

export type Tab = 'portfolio' | 'learn' | 'resume';
const TABS: Tab[] = ['portfolio', 'learn', 'resume'];

export interface Route {
  tab: Tab;
  /** Open lessons, from #learn/1 or #learn/1,2 */
  lessons: number[];
  /** If true, the feedback form was requested via #learn/feedback */
  feedback: boolean;
}

/** Parse a hash string (with or without leading '#') into a Route. */
export function parseHash(hash: string): Route {
  const raw = hash.replace(/^#/, '');
  const [head, rest = ''] = raw.split('/');
  const tab = TABS.includes(head as Tab) ? (head as Tab) : 'portfolio';
  const feedback = tab === 'learn' && rest.toLowerCase() === 'feedback';
  const lessons = feedback
    ? []
    : rest.split(',').map(Number).filter((n) => Number.isInteger(n) && n > 0);
  return { tab, lessons, feedback };
}

/** Build a hash string (without '#') from a Route. */
export function toHash(r: Route): string {
  if (r.tab === 'learn') {
    if (r.feedback) return 'learn/feedback';
    if (r.lessons.length) return `learn/${r.lessons.join(',')}`;
  }
  return r.tab;
}
