import test, { mock, beforeEach, afterEach } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { ROOT, firstHour, weatherPayload, geminiReply } from './helpers.mjs';
import { clearCache } from '../netlify/functions/lib/sources.mjs';
import { loadInputs, weatherUrl } from '../netlify/functions/lib/sources.mjs';

const ORIGIN = 'https://air.example.app';
const NOW_KT = () => firstHour() + 5 * 3600000;
const KEY = 'test-key-DO-NOT-LEAK-123';

let counter = 0;
const fresh = () => import(`../netlify/functions/chat.mjs?i=${counter++}`); // new limiter + cache per test

let net;     // { files: Map, weather, gemini: [], log: [] }
const realFetch = globalThis.fetch;

function installFetch() {
  net = { weatherDown: false, filesDown: false, gemini: [], log: [] };
  globalThis.fetch = async (url, init = {}) => {
    const u = String(url);
    net.log.push(u);
    if (u.includes('raw.githubusercontent.com')) {
      if (net.filesDown) return { ok: false, status: 503, text: async () => '' };
      const rel = u.split('/master/')[1];
      return { ok: true, status: 200, text: async () => readFileSync(join(ROOT, rel), 'utf8') };
    }
    if (u.includes('open-meteo.com')) {
      if (net.weatherDown) throw Object.assign(new Error('x'), { name: 'TimeoutError' });
      return { ok: true, status: 200, text: async () => JSON.stringify(weatherPayload(NOW_KT())) };
    }
    if (u.includes('generativelanguage.googleapis.com')) {
      const next = net.gemini.shift();
      if (!next) throw new Error('unexpected gemini call');
      if (typeof next === 'function') return next(init);
      return next;
    }
    throw new Error(`unexpected fetch ${u}`);
  };
}

beforeEach(() => {
  mock.timers.enable({ apis: ['Date'], now: NOW_KT() - 5 * 3600000 });
  clearCache();
  installFetch();
  process.env.GEMINI_API_KEY = KEY;
  delete process.env.ALLOWED_ORIGINS;
});
afterEach(() => {
  mock.timers.reset();
  globalThis.fetch = realFetch;
  delete process.env.GEMINI_API_KEY;
});

const post = (body, { origin = ORIGIN, type = 'application/json', extra = {} } = {}) =>
  new Request(`${ORIGIN}/api/chat`, {
    method: 'POST',
    headers: { 'content-type': type, ...(origin ? { origin } : {}), ...extra },
    body: typeof body === 'string' ? body : JSON.stringify(body),
  });
const call = async (mod, req, ip = '1.1.1.1') => {
  const res = await mod.default(req, { ip });
  return { res, body: await res.json() };
};

test('GET reports whether the assistant is configured', async () => {
  const m = await fresh();
  let { res, body } = await call(m, new Request(`${ORIGIN}/api/chat`));
  assert.equal(res.status, 200);
  assert.deepEqual(body, { enabled: true });
  delete process.env.GEMINI_API_KEY;
  ({ body } = await call(m, new Request(`${ORIGIN}/api/chat`)));
  assert.deepEqual(body, { enabled: false });
});

test('other methods are refused', async () => {
  const m = await fresh();
  for (const method of ['PUT', 'DELETE', 'PATCH']) {
    const { res } = await call(m, new Request(`${ORIGIN}/api/chat`, { method }));
    assert.equal(res.status, 405);
    assert.equal(res.headers.get('allow'), 'GET, POST');
  }
});

test('request validation', async () => {
  const m = await fresh();
  const status = async (req) => (await call(m, req)).res.status;
  assert.equal(await status(post({ question: 'hi' }, { origin: 'https://evil.example' })), 403);
  assert.equal(await status(post({ question: 'hi' }, { origin: null })), 403);
  assert.equal(await status(post({ question: 'hi' }, { origin: null, extra: { 'sec-fetch-site': 'same-origin' } })), 200);
  assert.equal(await status(post({ question: 'hi' }, { type: 'text/plain' })), 415);
  assert.equal(await status(post('{not json')), 400);
  assert.equal(await status(post({ nope: 1 })), 400);
  assert.equal(await status(post({ question: 42 })), 400);
  assert.equal(await status(post({ question: '   ' })), 400);
  assert.equal(await status(post({ question: 'x'.repeat(700) })), 400);
  assert.equal(await status(post({ question: 'x'.repeat(3000) })), 413);
});

test('an allowed extra origin works', async () => {
  const m = await fresh();
  process.env.ALLOWED_ORIGINS = 'https://friend.example, https://other.example';
  net.gemini.push(geminiReply('The air is fine.'));
  const { res } = await call(m, post({ question: 'hello' }, { origin: 'https://friend.example' }));
  assert.equal(res.status, 200);
});

test('a good answer: model reply is verified and returned', async () => {
  const m = await fresh();
  const gemini = await import('../netlify/functions/lib/facts.mjs');
  const inputs = await loadInputs();
  const facts = gemini.gather(inputs, NOW_KT());
  const p = facts.forecast.peak;
  net.gemini.push(geminiReply(`Worst at ${p.time}: PM2.5 ${p.pm2_5} µg/m³, AQI ${p.aqi}.`));
  const { res, body } = await call(m, post({ question: 'When is the air worst?' }));
  assert.equal(res.status, 200);
  assert.equal(body.source, 'llm');
  assert.equal(body.verified, true);
  assert.equal(body.model_available, true);
  assert.match(body.answer, new RegExp(String(p.pm2_5)));
  assert.ok(body.latency_ms >= 0);
  assert.ok(Array.isArray(body.warnings));
  assert.equal(res.headers.get('cache-control'), 'no-store');
  assert.equal(res.headers.get('x-content-type-options'), 'nosniff');
  assert.ok(!JSON.stringify(body).includes(KEY));
});

test('an invented number is never returned', async () => {
  const m = await fresh();
  net.gemini.push(geminiReply('It will hit 987.6 tonight.'), geminiReply('Surely 987.6.'));
  const { body } = await call(m, post({ question: 'worst?' }));
  assert.equal(body.source, 'facts');
  assert.equal(body.verified, false);
  assert.ok(!body.answer.includes('987.6'));
});

test('no key, or model down: still answers from the data', async () => {
  let m = await fresh();
  delete process.env.GEMINI_API_KEY;
  let { res, body } = await call(m, post({ question: 'how is the air?' }));
  assert.equal(res.status, 200);
  assert.equal(body.source, 'facts');
  assert.equal(body.model_available, false);

  process.env.GEMINI_API_KEY = KEY;
  m = await fresh();
  net.gemini.push({ status: 503, ok: false, json: async () => ({}) }, { status: 503, ok: false, json: async () => ({}) });
  ({ res, body } = await call(m, post({ question: 'how is the air?' })));
  assert.equal(res.status, 200);
  assert.equal(body.source, 'facts');
});

test('weather or file outage degrades, never errors', async () => {
  let m = await fresh();
  net.weatherDown = true;
  net.gemini.push(geminiReply('The air is moderate.'));
  let { res, body } = await call(m, post({ question: 'what is the weather?' }));
  assert.equal(res.status, 200);
  assert.ok(body.warnings.some((w) => /weather/i.test(w)));

  clearCache();
  m = await fresh();
  net.filesDown = true;
  ({ res, body } = await call(m, post({ question: 'forecast?' })));
  assert.equal(res.status, 200);
  assert.equal(body.source, 'facts');
  assert.ok(body.answer.length > 10);
});

test('same question in the same hour is served from the answer cache', async () => {
  const m = await fresh();
  net.gemini.push(geminiReply('The air is moderate.'));
  const a = await call(m, post({ question: 'How is the air?' }));
  const b = await call(m, post({ question: 'how is the AIR?' }));
  assert.equal(b.body.cached, true);
  assert.equal(b.body.answer, a.body.answer);
  assert.equal(net.gemini.length, 0);
});

test('rate limit: per IP, with Retry-After', async () => {
  const m = await fresh();
  const codes = [];
  for (let i = 0; i < 10; i++) {
    net.gemini.push(geminiReply('The air is moderate.'));
    const { res, body } = await call(m, post({ question: `q${i}` }), '9.9.9.9');
    codes.push(res.status);
    if (res.status === 429) {
      assert.ok(Number(res.headers.get('retry-after')) >= 1);
      assert.equal(body.error, 'slow_down');
    }
  }
  assert.equal(codes.filter((c) => c === 200).length, 8);
  assert.equal(codes.filter((c) => c === 429).length, 2);
  const other = await call(m, post({ question: 'hello' }), '8.8.8.8');
  assert.notEqual(other.res.status, 429);
});

test('an unexpected failure returns a generic 500 with no details', async () => {
  const m = await fresh();
  const req = post({ question: 'hello' });
  req.text = async () => { throw new Error(`secret ${KEY}`); };
  const { res, body } = await call(m, req);
  assert.equal(res.status, 500);
  assert.deepEqual(body, { error: 'unavailable' });
});

test('network failures everywhere still produce an answer and no leak', async () => {
  const m = await fresh();
  globalThis.fetch = async () => { throw new Error(`secret ${KEY}`); };
  const { res, body } = await call(m, post({ question: 'hello' }));
  assert.equal(res.status, 200);
  assert.equal(body.source, 'facts');
  assert.ok(!JSON.stringify(body).includes(KEY));
});

// ------------------------------------------------------------------ sources
test('sources: cache, stale fallback and timeouts', async () => {
  let t = 1_000_000;
  let calls = 0;
  let fail = false;
  const f = async (url, init) => {
    calls++;
    assert.ok(init.signal instanceof AbortSignal);
    if (fail) throw new Error('down');
    return { ok: true, status: 200, text: async () => (url.endsWith('.csv') ? 'a,b\n1,2\n' : '{"a":1}') };
  };
  const base = 'https://x.test';
  const opts = { base, fetchImpl: f, clock: () => t };
  clearCache();
  const one = await loadInputs(opts);
  assert.deepEqual(one.live, { a: 1 });
  assert.deepEqual(one.forecastRows, [{ a: '1', b: '2' }]);
  const first = calls;
  await loadInputs(opts);
  assert.equal(calls, first, 'second load within the TTL is cached');
  fail = true;
  t += 20 * 60 * 1000;
  const stale = await loadInputs(opts);
  assert.deepEqual(stale.live, { a: 1 }, 'a failure falls back to the last good copy');
  t += 7 * 3600 * 1000;
  const gone = await loadInputs(opts);
  assert.equal(gone.live, null, 'copies older than 6 h are not used');
  assert.match(weatherUrl(), /timezone=Asia%2FKarachi/);
});

test('sources: HTTP errors are treated as failures', async () => {
  clearCache();
  const f = async () => ({ ok: false, status: 404, text: async () => 'nope' });
  const r = await loadInputs({ base: 'https://y.test', fetchImpl: f });
  assert.equal(r.live, null);
  assert.equal(r.weatherPayload, null);
});
