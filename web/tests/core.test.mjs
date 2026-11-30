import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { ask, cleanQuestion, MAX_QUESTION_CHARS } from '../netlify/functions/lib/ask.mjs';
import { ungroundedNumbers } from '../netlify/functions/lib/verify.mjs';
import { fallbackAnswer } from '../netlify/functions/lib/fallback.mjs';
import { makeGemini, LLMError, API_URL } from '../netlify/functions/lib/gemini.mjs';
import { makeLimiter } from '../netlify/functions/lib/limits.mjs';
import { aqiFromPm25, category } from '../netlify/functions/lib/aqi.mjs';
import { parseCSV } from '../netlify/functions/lib/csv.mjs';
import { forecastFacts, gather, fixed } from '../netlify/functions/lib/facts.mjs';
import { ROOT, factsAt, geminiReply, status, repoInputs, firstHour } from './helpers.mjs';

// ------------------------------------------------------------------ verifier
test('the verifier agrees with the shared cases', () => {
  const cases = JSON.parse(readFileSync(join(ROOT, 'tests', 'fixtures', 'verifier_cases.json'), 'utf8'));
  assert.ok(cases.length >= 30);
  for (const c of cases) {
    assert.deepEqual(ungroundedNumbers(c.answer, [c.facts]).sort(), [...c.bad].sort(), c.name);
  }
});

// ------------------------------------------------------------------ AQI
test('AQI matches the EPA 2024 table at the band edges', () => {
  const want = [[0, 0], [9, 50], [9.1, 51], [35.4, 100], [35.5, 101], [55.4, 150], [55.5, 151], [125.4, 200],
    [125.5, 201], [225.4, 300], [325.4, 500], [900, 500]];
  for (const [pm, aqi] of want) assert.equal(aqiFromPm25(pm), aqi, `pm ${pm}`);
  assert.equal(aqiFromPm25(null), null);
  assert.equal(aqiFromPm25(-5), 0);
  assert.equal(category(133), 'Unhealthy for Sensitive Groups');
  assert.equal(category(301), 'Hazardous');
});

// ------------------------------------------------------------------ CSV
test('csv: quotes, commas, CRLF and blank lines', () => {
  const rows = parseCSV('a,b\r\n1,"x, ""y"""\r\n\r\n2,\r\n');
  assert.deepEqual(rows, [{ a: '1', b: 'x, "y"' }, { a: '2', b: '' }]);
  assert.deepEqual(parseCSV(''), []);
});

// ------------------------------------------------------------------ facts
test('facts: forecast hours, parts of day and expiry', () => {
  const { facts, now } = factsAt(5);
  assert.equal(facts.forecast.hours.length, 67);
  assert.ok(facts.forecast.peak.pm2_5 >= facts.forecast.mean_pm2_5);
  assert.equal(facts.forecast.parts_of_day.reduce((s, p) => s + p.hours_covered, 0), 67);
  const rows = repoInputs(now).forecastRows;
  const late = forecastFacts(rows, now + 9 * 86400000);
  assert.match(late.error, /expired/);
  assert.match(forecastFacts([], now).error, /no forecast/);
});

test('facts: a failed or empty weather payload is reported, not thrown', () => {
  const { now } = factsAt(0);
  for (const payload of [null, { nope: 1 }, { current: {} }]) {
    const inputs = { ...repoInputs(now), weatherPayload: payload };
    const f = gather(inputs, now);
    assert.ok(f.weather.error, JSON.stringify(payload));
    assert.ok(f.warnings.some((w) => /weather/i.test(w)), 'user is told');
    assert.deepEqual(ungroundedNumbers(fallbackAnswer(f), [f]), []);
  }
  const ok = gather(repoInputs(now), now);
  assert.equal(ok.weather.error, undefined);
  assert.equal(ok.weather.current.temperature_c, 24.6);
});

// ------------------------------------------------------------------ fallback
test('the plain answer is always grounded', () => {
  for (const h of [0, 5, 23, 40, 70, 200]) {
    const { facts } = factsAt(h);
    const text = fallbackAnswer(facts);
    assert.deepEqual(ungroundedNumbers(text, [facts]), [], `hour ${h}: ${text}`);
  }
});

// ------------------------------------------------------------------ ask
const goodAnswer = (facts) => {
  const p = facts.forecast.peak;
  return `The highest is ${p.pm2_5} µg/m³ at ${p.time}, AQI ${p.aqi} (${p.category}).`;
};
const scripted = (answers) => {
  const calls = [];
  return {
    calls,
    async run(system, prompt, budget) {
      calls.push({ system, prompt, budget });
      const out = answers.shift();
      if (out instanceof Error) throw out;
      return out;
    },
  };
};

test('ask: a grounded answer passes first time with one call', async () => {
  const { facts } = factsAt();
  const llm = scripted([goodAnswer(facts)]);
  const r = await ask('when is it worst?', { llm, facts });
  assert.equal(r.source, 'llm');
  assert.equal(r.attempts, 1);
  assert.equal(llm.calls.length, 1);
  assert.match(llm.calls[0].prompt, /QUESTION:\nwhen is it worst\?/);
  assert.match(llm.calls[0].prompt, new RegExp(facts.forecast.peak.time));
});

test('ask: an invented number is regenerated once, and the retry names it', async () => {
  const { facts } = factsAt();
  const llm = scripted(['PM2.5 will reach 187.3 tomorrow.', goodAnswer(facts)]);
  const r = await ask('how bad?', { llm, facts });
  assert.equal(r.source, 'llm');
  assert.equal(r.attempts, 2);
  assert.deepEqual(r.first_draft_ungrounded, ['187.3']);
  assert.match(llm.calls[1].prompt, /187\.3/);
});

test('ask: persistent invention falls back to the data', async () => {
  const { facts } = factsAt();
  const r = await ask('how bad?', { llm: scripted(['It will be 187.3.', 'Definitely 187.3.']), facts });
  assert.equal(r.source, 'facts');
  assert.ok(!r.text.includes('187.3'));
  assert.deepEqual(ungroundedNumbers(r.text, [facts]), []);
});

test('ask: giving up is retried once, then answered from the data', async () => {
  const { facts } = factsAt();
  let r = await ask('worst?', { llm: scripted(['Sorry, a technical issue.', goodAnswer(facts)]), facts });
  assert.equal(r.source, 'llm');
  r = await ask('worst?', { llm: scripted(['technical issue', '']), facts });
  assert.equal(r.source, 'facts');
});

test('ask: LLM errors, no key, empty question and no time left all answer from the data', async () => {
  const { facts } = factsAt();
  assert.equal((await ask('worst?', { llm: scripted([new LLMError('down')]), facts })).source, 'facts');
  assert.equal((await ask('worst?', { llm: null, facts })).source, 'facts');
  const empty = scripted([]);
  assert.equal((await ask('  \n ', { llm: empty, facts })).source, 'facts');
  assert.equal(empty.calls.length, 0);
  const slow = scripted(['It will be 187.3.']);
  const r = await ask('worst?', { llm: slow, facts, budgetMs: 2000 });
  assert.equal(r.source, 'facts');
  assert.equal(slow.calls.length, 1);
});

test('ask: the model is never given more time than is left', async () => {
  const { facts } = factsAt();
  const llm = scripted([goodAnswer(facts)]);
  await ask('worst?', { llm, facts, budgetMs: 8500 });
  assert.ok(llm.calls[0].budget <= 8500);
});

test('questions are cleaned and capped', () => {
  assert.equal(cleanQuestion('  hi\x00 there\n\n now '), 'hi there now');
  assert.equal(cleanQuestion('x'.repeat(5000)).length, MAX_QUESTION_CHARS);
  assert.equal(cleanQuestion(null), '');
});

// ------------------------------------------------------------------ Gemini
function fakeFetch(responses) {
  const calls = [];
  const queue = [...responses];
  const fn = async (url, init) => {
    calls.push({ url, init });
    const out = queue.shift();
    if (out instanceof Error) throw out;
    return out;
  };
  fn.calls = calls;
  return fn;
}

test('gemini: request shape', async () => {
  const f = fakeFetch([geminiReply('hello')]);
  const llm = makeGemini({ apiKey: 'k', models: ['m1', 'm2'], fetchImpl: f });
  assert.equal(await llm.run('SYS', 'PROMPT', 8000), 'hello');
  const { url, init } = f.calls[0];
  assert.equal(url, API_URL('m1'));
  assert.equal(init.headers['x-goog-api-key'], 'k');
  const body = JSON.parse(init.body);
  assert.equal(body.system_instruction.parts[0].text, 'SYS');
  assert.equal(body.contents[0].parts[0].text, 'PROMPT');
  assert.ok(body.generationConfig.temperature <= 0.2);
  assert.ok(init.signal instanceof AbortSignal);
});

test('gemini: 429, 5xx and timeouts move to the second model; bad key stops', async () => {
  const timeout = Object.assign(new Error('t'), { name: 'TimeoutError' });
  for (const first of [status(429), status(503), status(404), timeout]) {
    const f = fakeFetch([first, geminiReply('second')]);
    const llm = makeGemini({ apiKey: 'k', models: ['m1', 'm2'], fetchImpl: f });
    assert.equal(await llm.run('s', 'p', 8000), 'second');
    assert.equal(f.calls[1].url, API_URL('m2'));
  }
  const f = fakeFetch([status(400)]);
  await assert.rejects(makeGemini({ apiKey: 'k', models: ['m1', 'm2'], fetchImpl: f }).run('s', 'p', 8000), LLMError);
  assert.equal(f.calls.length, 1);
});

test('gemini: both models failing, truncation, blocks, empty and thought parts', async () => {
  const two = (a, b) => makeGemini({ apiKey: 'k', models: ['m1', 'm2'], fetchImpl: fakeFetch([a, b]) });
  await assert.rejects(two(status(503), status(500)).run('s', 'p', 8000), LLMError);
  await assert.rejects(two(geminiReply('cut', 'MAX_TOKENS'), geminiReply('   ')).run('s', 'p', 8000), LLMError);
  const blocked = { status: 200, json: async () => ({ promptFeedback: { blockReason: 'SAFETY' } }) };
  await assert.rejects(two(blocked, geminiReply('x')).run('s', 'p', 8000), /blocked/);
  const thought = {
    status: 200,
    json: async () => ({ candidates: [{ finishReason: 'STOP', content: { parts: [{ text: 'thinking', thought: true }, { text: 'The answer.' }] } }] }),
  };
  assert.equal(await two(thought, geminiReply('x')).run('s', 'p', 8000), 'The answer.');
  const garbled = { status: 200, json: async () => { throw new Error('bad json'); } };
  assert.equal(await two(garbled, geminiReply('fine')).run('s', 'p', 8000), 'fine');
});

test('gemini: no call is made when under 1.5 s is left', async () => {
  const f = fakeFetch([geminiReply('never')]);
  await assert.rejects(makeGemini({ apiKey: 'k', models: ['m1'], fetchImpl: f }).run('s', 'p', 1000), LLMError);
  assert.equal(f.calls.length, 0);
});

// ------------------------------------------------------------------ limits
test('limiter: per-minute, per-hour and daily model budget', () => {
  let t = Date.UTC(2026, 10, 29, 10, 0, 0);
  const lim = makeLimiter({ perMinute: 3, perHour: 5, modelCallsPerDay: 2, clock: () => t });
  assert.ok(lim.check('a').ok && lim.check('a').ok && lim.check('a').ok);
  const blocked = lim.check('a');
  assert.equal(blocked.ok, false);
  assert.ok(blocked.retryAfterS >= 1 && blocked.retryAfterS <= 60);
  assert.ok(lim.check('b').ok, 'another IP is unaffected');
  t += 61000;
  assert.ok(lim.check('a').ok && lim.check('a').ok);
  assert.equal(lim.check('a').ok, false, 'hourly cap');
  assert.ok(lim.takeModelCall() && lim.takeModelCall());
  assert.equal(lim.takeModelCall(), false);
  t += 86400000;
  assert.ok(lim.takeModelCall(), 'budget resets the next day');
});

test('first hour of the forecast is a whole Karachi hour', () => {
  assert.equal(firstHour() % 3600000, 0);
});

test('fixed(): same rounding as src/chat_facts.py on the shared cases', () => {
  const cases = JSON.parse(readFileSync(join(ROOT, 'tests', 'fixtures', 'rounding_cases.json'), 'utf8'));
  for (const [x, nd, want] of cases) assert.equal(fixed(x, nd), want, `${x} @ ${nd}`);
});
