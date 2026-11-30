// POST /api/chat  { "question": "..." }  ->  { answer, source, verified, ... }
// GET  /api/chat                          ->  { enabled }
//
// The Gemini key lives only here, as a Netlify environment variable. Nothing
// the browser receives contains it.

import { loadInputs } from './lib/sources.mjs';
import { gather, nowKt, label } from './lib/facts.mjs';
import { ask, cleanQuestion, MAX_QUESTION_CHARS } from './lib/ask.mjs';
import { makeGemini, DEFAULT_MODEL, FALLBACK_MODEL } from './lib/gemini.mjs';
import { makeLimiter } from './lib/limits.mjs';

const MAX_BODY_BYTES = 2048;
const env = (k) => (globalThis.Netlify && Netlify.env && Netlify.env.get(k)) ?? process.env[k];

const limiter = makeLimiter();
const answers = new Map(); // question+hour -> { at, payload }
const ANSWER_TTL_MS = 10 * 60 * 1000;
const MAX_CACHED = 200;

const headers = {
  'Content-Type': 'application/json; charset=utf-8',
  'Cache-Control': 'no-store',
  'X-Content-Type-Options': 'nosniff',
};
const reply = (status, body, extra = {}) => new Response(JSON.stringify(body), { status, headers: { ...headers, ...extra } });

function originAllowed(req) {
  const own = new URL(req.url).origin;
  const extra = (env('ALLOWED_ORIGINS') || '').split(',').map((s) => s.trim()).filter(Boolean);
  const origin = req.headers.get('origin');
  if (origin) return origin === own || extra.includes(origin);
  return req.headers.get('sec-fetch-site') === 'same-origin';
}

export default async function handler(req, context) {
  try {
    const key = env('GEMINI_API_KEY');
    if (req.method === 'GET') return reply(200, { enabled: Boolean(key) });
    if (req.method !== 'POST') return reply(405, { error: 'method_not_allowed' }, { Allow: 'GET, POST' });
    if (!originAllowed(req)) return reply(403, { error: 'forbidden' });
    if (!(req.headers.get('content-type') || '').toLowerCase().startsWith('application/json')) {
      return reply(415, { error: 'send_json' });
    }
    const raw = await req.text();
    if (new TextEncoder().encode(raw).length > MAX_BODY_BYTES) return reply(413, { error: 'too_large' });
    let body;
    try { body = JSON.parse(raw); } catch { return reply(400, { error: 'bad_json' }); }
    if (!body || typeof body.question !== 'string') return reply(400, { error: 'question_required' });
    if (body.question.length > MAX_QUESTION_CHARS * 2) return reply(400, { error: 'question_too_long' });
    const question = cleanQuestion(body.question);
    if (!question) return reply(400, { error: 'question_required' });

    const ip = (context && context.ip) || req.headers.get('x-nf-client-connection-ip') || 'unknown';
    const gate = limiter.check(ip);
    if (!gate.ok) return reply(429, { error: 'slow_down', retry_after_s: gate.retryAfterS }, { 'Retry-After': String(gate.retryAfterS) });

    const inputs = await loadInputs();
    const now = nowKt();
    const facts = gather(inputs, now);

    // Same question in the same hour on the same forecast: reuse the answer.
    const cacheKey = `${question.toLowerCase()}|${facts.forecast.based_on_measurements_up_to || ''}|${label(now)}`;
    const hit = answers.get(cacheKey);
    if (hit && Date.now() - hit.at < ANSWER_TTL_MS) return reply(200, { ...hit.payload, cached: true });

    // When the day's AI budget is spent, still answer: directly from the data.
    const useModel = Boolean(key) && limiter.takeModelCall();
    const llm = useModel
      ? makeGemini({ apiKey: key, models: [env('GEMINI_MODEL') || DEFAULT_MODEL, env('GEMINI_FALLBACK_MODEL') || FALLBACK_MODEL] })
      : null;
    const result = await ask(question, { llm, facts });

    const payload = {
      answer: result.text,
      source: result.source,                       // "llm" or "facts"
      verified: result.source === 'llm',           // every number, date and time was checked
      model_available: Boolean(key) && useModel,
      warnings: facts.warnings,
      forecast_from: facts.forecast.based_on_measurements_up_to || null,
      now_karachi: facts.now_karachi,
      latency_ms: result.latency_ms,
    };
    if (answers.size >= MAX_CACHED) answers.delete(answers.keys().next().value);
    if (result.source === 'llm' || !useModel) answers.set(cacheKey, { at: Date.now(), payload });
    return reply(200, payload);
  } catch {
    // Never leak internals.
    return reply(500, { error: 'unavailable' });
  }
}

export const config = {
  path: '/api/chat',
  rateLimit: { windowLimit: 20, windowSize: 60, aggregateBy: ['ip', 'domain'] },
};
