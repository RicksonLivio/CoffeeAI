// Decides the next release version for main and writes the release notes.
// Used by the release job in .github/workflows/pages.yml after a successful deploy.
//
// Rules (SemVer, tags vX.Y.Z):
//   - no v* tag yet            -> the version in package.json (1.0.0)
//   - a commit has [major]     -> major bump
//   - a commit has [minor], or its subject starts with "Lesson N" / "Aula N" -> minor bump
//   - anything else            -> patch bump
//   - the newest commit has [skip release] -> no release
//
// Usage: node scripts/release/next-version.mjs [notes-file]
// Prints "version=X.Y.Z" (or "version=") for $GITHUB_OUTPUT.

import { execFileSync } from 'node:child_process';
import { readFileSync, writeFileSync } from 'node:fs';

const SEMVER_TAG = /^v(\d+)\.(\d+)\.(\d+)$/;

export function parseTag(tag) {
  const m = SEMVER_TAG.exec(tag);
  return m ? [Number(m[1]), Number(m[2]), Number(m[3])] : null;
}

/** Highest vX.Y.Z tag in the list, or null. Other tags (e.g. before-lesson3-cnn) are ignored. */
export function latestTag(tags) {
  let best = null;
  for (const t of tags) {
    const v = parseTag(t);
    if (!v) continue;
    if (!best || v[0] > best.v[0] || (v[0] === best.v[0] && (v[1] > best.v[1] || (v[1] === best.v[1] && v[2] > best.v[2])))) {
      best = { tag: t, v };
    }
  }
  return best ? best.tag : null;
}

/** 'major' | 'minor' | 'patch' | null (skip). commits = [{ subject, body }], newest first. */
export function bumpType(commits) {
  if (commits.length === 0) return null;
  const head = `${commits[0].subject}\n${commits[0].body}`;
  if (head.includes('[skip release]')) return null;
  const text = (c) => `${c.subject}\n${c.body}`;
  if (commits.some((c) => text(c).includes('[major]'))) return 'major';
  if (commits.some((c) => text(c).includes('[minor]') || /^(Lesson|Aula) \d/.test(c.subject))) return 'minor';
  return 'patch';
}

export function nextVersion(lastTag, type, initial) {
  if (!type) return null;
  if (!lastTag) return initial;
  const [ma, mi, pa] = parseTag(lastTag);
  if (type === 'major') return `${ma + 1}.0.0`;
  if (type === 'minor') return `${ma}.${mi + 1}.0`;
  return `${ma}.${mi}.${pa + 1}`;
}

export function releaseNotes(commits, lastTag, repo) {
  const lines = commits.map((c) => `- ${c.subject} (${c.sha.slice(0, 7)})`);
  const head = lastTag ? `Changes since ${lastTag}:` : 'First tagged release of CoffeeAI.';
  const site = 'Live site: https://ricksonlivio.github.io/CoffeeAI/';
  const compare = lastTag && repo && commits.length
    ? `\n\nFull diff: https://github.com/${repo}/compare/${lastTag}...${commits[0].sha.slice(0, 7)}`
    : '';
  return `${head}\n\n${lines.join('\n')}\n\n${site}${compare}\n`;
}

function git(...args) {
  return execFileSync('git', args, { encoding: 'utf-8' }).trim();
}

/** Commits in lastTag..HEAD (or the newest 30 when there is no tag), newest first. */
function commitsSince(lastTag) {
  const SEP = '\x1f', END = '\x1e';
  const range = lastTag ? [`${lastTag}..HEAD`] : ['-n', '30', 'HEAD'];
  const out = git('log', '--no-merges', `--format=%H${SEP}%s${SEP}%b${END}`, ...range);
  return out.split(END).map((r) => r.trim()).filter(Boolean).map((r) => {
    const [sha, subject, body = ''] = r.split(SEP);
    return { sha, subject, body };
  });
}

function main() {
  const notesFile = process.argv[2];
  const initial = JSON.parse(readFileSync('package.json', 'utf-8')).version;
  const last = latestTag(git('tag', '--list').split('\n').filter(Boolean));
  const commits = commitsSince(last);
  const version = nextVersion(last, bumpType(commits), initial);
  if (version && notesFile) writeFileSync(notesFile, releaseNotes(commits, last, process.env.GITHUB_REPOSITORY));
  console.log(`version=${version ?? ''}`);
}

if (import.meta.url === `file://${process.argv[1]}`) main();
