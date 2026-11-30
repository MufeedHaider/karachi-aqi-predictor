// One question -> one answer. Mirrors ask() in src/analyst.py.
import { SYSTEM_PROMPT } from './prompt.mjs';
import { ungroundedNumbers } from './verify.mjs';
import { fallbackAnswer } from './fallback.mjs';

export const MAX_QUESTION_CHARS = 300;
export const TOTAL_BUDGET_MS = 8500;
const RETRY_MIN_MS = 3000;

const NO_TRY = ['technical', 'issue', 'unavailable', 'try again', 'error', 'kharabi', 'dobara', 'masla', 'maaf'];

export function cleanQuestion(q) {
  return String(q ?? '').replace(/[\x00-\x08\x0b-\x1f\x7f]/g, ' ').replace(/\s+/g, ' ').trim().slice(0, MAX_QUESTION_CHARS);
}

const gaveUp = (text) => {
  const t = text.trim().toLowerCase();
  return !t || (t.length < 160 && NO_TRY.some((w) => t.includes(w)));
};

export const buildPrompt = (question, facts) => `FACTS:\n${JSON.stringify(facts)}\n\nQUESTION:\n${question}`;

/** llm: { run(system, prompt, budgetMs) -> text }; may be null (no key). */
export async function ask(question, { llm, facts, budgetMs = TOTAL_BUDGET_MS, now = Date.now } = {}) {
  const start = now();
  question = cleanQuestion(question);
  const prompt = buildPrompt(question, facts);
  let attempts = 0;
  let firstBad = [];
  const remaining = () => budgetMs - (now() - start);
  const done = (text, source) => ({
    text, source, grounded: true, attempts, first_draft_ungrounded: firstBad, latency_ms: now() - start,
  });
  const fromFacts = () => done(fallbackAnswer(facts), 'facts');

  if (!question || !llm) return fromFacts();
  const call = async (extra = '') => {
    attempts += 1;
    return llm.run(SYSTEM_PROMPT, prompt + extra, Math.max(1500, remaining()));
  };

  try {
    let text = await call();
    if (gaveUp(text) && remaining() >= RETRY_MIN_MS) text = await call('\n\nAnswer using FACTS. Nothing is missing.');
    if (gaveUp(text)) return fromFacts();
    let bad = ungroundedNumbers(text, [facts]);
    firstBad = [...bad];
    if (bad.length && remaining() >= RETRY_MIN_MS) {
      text = await call('\n\nYour previous answer contained numbers, dates or times that are not in FACTS: ' +
        `${bad.join(', ')}. Answer again using only values from FACTS.`);
      bad = gaveUp(text) ? ['(no answer)'] : ungroundedNumbers(text, [facts]);
    }
    if (!bad.length) return done(text, 'llm');
  } catch {
    // fall through to the plain answer
  }
  return fromFacts(); // never show an ungrounded or empty answer
}
