// Time handling. Every timestamp in the data is Karachi local time with no
// zone. Karachi has no daylight saving, so we hold each one as "Karachi clock
// read as UTC" (kt) and always format with the UTC getters.
export const HOUR = 3600e3;
export const KARACHI_OFFSET = 5 * HOUR;

export function parseKt(s) {
  // "2026-11-29 00:00:00" or "2026-11-29T00:00" -> ms
  const m = /^(\d{4})-(\d{2})-(\d{2})[ T](\d{2}):(\d{2})/.exec(String(s).trim());
  if (!m) return NaN;
  return Date.UTC(+m[1], +m[2] - 1, +m[3], +m[4], +m[5]);
}
export const nowKt = () => Date.now() + KARACHI_OFFSET;

const DAYS = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat'];
const DAYS_LONG = ['Sunday', 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday'];
const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
const MONTHS_LONG = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'];

export function clock(kt) {
  const d = new Date(kt);
  let h = d.getUTCHours();
  const m = d.getUTCMinutes();
  const ap = h >= 12 ? 'pm' : 'am';
  h = h % 12 || 12;
  return m ? `${h}:${String(m).padStart(2, '0')} ${ap}` : `${h} ${ap}`;
}
export const hourOfDay = (kt) => new Date(kt).getUTCHours();
export const dayStart = (kt) => Math.floor(kt / (24 * HOUR)) * 24 * HOUR;
export const dayShort = (kt) => DAYS[new Date(kt).getUTCDay()];
export const dayLong = (kt) => DAYS_LONG[new Date(kt).getUTCDay()];
export const dateShort = (kt) => { const d = new Date(kt); return `${d.getUTCDate()} ${MONTHS[d.getUTCMonth()]}`; };
export const dateLong = (kt) => { const d = new Date(kt); return `${d.getUTCDate()} ${MONTHS_LONG[d.getUTCMonth()]}`; };
export const stamp = (kt) => `${dayShort(kt)} ${dateShort(kt)}, ${clock(kt)}`;

export function ageText(ms) {
  const h = ms / HOUR;
  if (h < 1) return 'under an hour ago';
  if (h < 48) return `${Math.round(h)} hours ago`;
  return `${Math.round(h / 24)} days ago`;
}

// ---------- tiny CSV / JSON-lines parsing ----------
export function parseCSV(text) {
  const lines = String(text).replace(/\r/g, '').split('\n').filter((l) => l.length);
  if (!lines.length) return [];
  const split = (line) => {
    const out = []; let cur = ''; let q = false;
    for (let i = 0; i < line.length; i++) {
      const ch = line[i];
      if (q) { if (ch === '"') { if (line[i + 1] === '"') { cur += '"'; i++; } else q = false; } else cur += ch; }
      else if (ch === '"') q = true;
      else if (ch === ',') { out.push(cur); cur = ''; }
      else cur += ch;
    }
    out.push(cur);
    return out;
  };
  const head = split(lines[0]);
  return lines.slice(1).map((l) => {
    const cells = split(l); const o = {};
    head.forEach((h, i) => { o[h] = cells[i]; });
    return o;
  });
}
export const num = (v) => { if (v === '' || v == null) return null; const x = Number(v); return Number.isFinite(x) ? x : null; };

export function parseJSONL(text) {
  return String(text).split('\n').map((l) => l.trim()).filter(Boolean).map((l) => { try { return JSON.parse(l); } catch { return null; } }).filter(Boolean);
}

// ---------- number formatting ----------
export const f0 = (x) => (x == null ? '–' : Math.round(x).toString());
export const f1 = (x) => (x == null ? '–' : (Math.round(x * 10) / 10).toFixed(1));
export const pct = (x, d = 0) => (x == null ? '–' : (x * 100).toFixed(d) + '%');

// ---------- DOM helpers (never innerHTML with data) ----------
// Styles go through the CSS object model so the page needs no inline-style CSP exception.
function setStyle(e, v) {
  String(v).split(';').forEach((d) => { const i = d.indexOf(':'); if (i > 0) e.style.setProperty(d.slice(0, i).trim(), d.slice(i + 1).trim()); });
}
export function el(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === 'class') e.className = v;
    else if (k === 'text') e.textContent = v;
    else if (k === 'style') setStyle(e, v);
    else e.setAttribute(k, v === true ? '' : v);
  }
  for (const kid of kids.flat()) {
    if (kid == null || kid === false) continue;
    e.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
  }
  return e;
}
const SVGNS = 'http://www.w3.org/2000/svg';
export function svg(tag, attrs = {}, ...kids) {
  const e = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === 'text') e.textContent = v; else if (k === 'style') setStyle(e, v); else e.setAttribute(k, v);
  }
  for (const kid of kids.flat()) if (kid) e.append(kid);
  return e;
}
export const $ = (s, r = document) => r.querySelector(s);
export const $$ = (s, r = document) => [...r.querySelectorAll(s)];
export const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
export const lerp = (a, b, t) => a + (b - a) * t;
