// The "Ask about the air" box. It talks to /api/chat (a Netlify Function) and
// shows the answer as plain text. If that endpoint is not there, the section
// stays hidden and nothing else on the page changes.

const API = '/api/chat';
const TIMEOUT_MS = 20000;
const MAX_MESSAGES = 40;

const $ = (s) => document.querySelector(s);
const section = $('#ask');
const log = $('#chatLog');
const form = $('#chatForm');
const input = $('#chatInput');
const send = $('#chatSend');
const tips = $('#chatTips');
const note = $('#chatNote');
const navAsk = $('#navAsk');

const SUGGESTIONS = [
  'How is the air right now?',
  'When is the air cleanest tomorrow?',
  'What is the weather like today?',
  'Should I go for a run this evening?',
  'How accurate is this forecast?',
];

let busy = false;

function node(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text != null) n.textContent = text;
  return n;
}

// Gemini sometimes adds Markdown. Show it as plain text, never as HTML.
export function plain(text) {
  return String(text)
    .replace(/\*\*(.+?)\*\*/g, '$1')
    .replace(/__(.+?)__/g, '$1')
    .replace(/^\s*[*-]\s+/gm, '• ')
    .replace(/[`#]/g, '')
    .trim();
}

function add(item) {
  log.append(item);
  while (log.children.length > MAX_MESSAGES) log.firstElementChild.remove();
  log.scrollTop = log.scrollHeight;
  return item;
}

function bubble(kind, text) {
  const li = node('div', `msg ${kind}`);
  const paras = plain(text).split(/\n{2,}/);
  paras.forEach((p) => li.append(node('p', null, p)));
  return li;
}

function ageLabel(iso) { return iso ? `Forecast from ${iso}` : ''; }

function showAnswer(data) {
  const li = bubble('bot', data.answer);
  const meta = node('div', 'msg-meta');
  meta.append(node('span', data.verified ? 'badge' : 'badge plain', data.verified ? 'Numbers checked against the data' : 'Answered directly from the data'));
  const from = ageLabel(data.forecast_from);
  if (from) meta.append(node('span', null, from));
  li.append(meta);
  // A warning the answer already says in its own text is not repeated underneath.
  const warns = Array.isArray(data.warnings)
    ? data.warnings.filter((w) => typeof w === 'string' && !data.answer.includes(w)).slice(0, 3)
    : [];
  if (warns.length) {
    const ul = node('ul', 'msg-warn');
    warns.forEach((w) => ul.append(node('li', null, w)));
    li.append(ul);
  }
  add(li);
}

function showError(text) { add(bubble('err', text)); }

function setBusy(on) {
  busy = on;
  send.disabled = on;
  tips.querySelectorAll('button').forEach((b) => { b.disabled = on; });
  log.setAttribute('aria-busy', String(on));
}

async function ask(question) {
  if (busy) return;
  const q = question.trim();
  if (!q) return;
  setBusy(true);
  add(bubble('me', q));
  const wait = node('div', 'msg bot wait');
  const bars = node('span', 'wait-bars'); bars.setAttribute('aria-hidden', 'true');
  bars.append(node('i'), node('i'), node('i'));
  wait.append(bars, node('span', null, 'Checking the forecast and the weather…'));
  add(wait);

  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), TIMEOUT_MS);
  try {
    const r = await fetch(API, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question: q }),
      signal: ctl.signal,
      credentials: 'omit',
      referrerPolicy: 'no-referrer',
    });
    let data = null;
    try { data = await r.json(); } catch { /* handled below */ }
    wait.remove();
    if (r.status === 429) {
      const s = Number(data && data.retry_after_s) || Number(r.headers.get('Retry-After')) || 30;
      showError(`That's a lot of questions at once. Please wait about ${Math.min(Math.max(Math.round(s), 1), 600)} seconds and ask again.`);
    } else if (r.ok && data && typeof data.answer === 'string' && data.answer) {
      showAnswer(data);
    } else if (r.status === 400 || r.status === 413) {
      showError('Please ask a shorter question, in plain words.');
    } else {
      showError('The assistant is not available right now. The forecast above is still current. Please try again in a minute.');
    }
  } catch (e) {
    wait.remove();
    showError(e && e.name === 'AbortError'
      ? 'That took too long. Please try again.'
      : 'Could not reach the assistant. Check your connection and try again.');
  } finally {
    clearTimeout(timer);
    setBusy(false);
    input.focus({ preventScroll: true });
  }
}

form.addEventListener('submit', (e) => {
  e.preventDefault();
  const q = input.value;
  if (!q.trim() || busy) return;
  input.value = '';
  ask(q);
});

SUGGESTIONS.forEach((q) => {
  const b = node('button', null, q);
  b.type = 'button';
  b.addEventListener('click', () => ask(q));
  tips.append(b);
});

// Show the section only if the endpoint is really there.
(async function probe() {
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), 6000);
  try {
    const r = await fetch(API, { signal: ctl.signal, credentials: 'omit', referrerPolicy: 'no-referrer' });
    const ct = r.headers.get('content-type') || '';
    if (!r.ok || !ct.includes('application/json')) return;
    const data = await r.json();
    if (!data || typeof data.enabled !== 'boolean') return;
    if (!data.enabled) note.textContent = 'The AI writer is switched off right now, so answers come straight from the forecast and weather data in plain sentences.';
    section.hidden = false;
    navAsk.hidden = false;
  } catch { /* leave it hidden */ } finally { clearTimeout(timer); }
})();
