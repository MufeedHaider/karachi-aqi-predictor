import { svg, el, clamp, HOUR, hourOfDay, dayStart, dayShort, dateShort, clock, stamp, f0, f1 } from './util.js';
import { CATS, catOf, catOfPm, aqiFromPm25 } from './aqi.js';

// Entity colours (fixed order, validated): model, CAMS, persistence.
export const C = { model: '#257de0', cams: '#f47230', pers: '#00b894', ink: '#0b1b2b', grid: '#dfe5ea', axis: '#7a8894', text: '#0b1b2b', text2: '#55646f', surface: '#ffffff' };

// ------------------------------------------------------------------ tooltip
let tipEl;
function tip() {
  if (!tipEl) { tipEl = el('div', { class: 'tip', role: 'status', 'aria-live': 'polite' }); document.body.append(tipEl); }
  return tipEl;
}
export function showTip(rows, clientX, clientY) {
  const t = tip(); t.replaceChildren(...rows); t.classList.add('on');
  const r = t.getBoundingClientRect();
  let x = clientX + 16, y = clientY - r.height - 12;
  if (x + r.width > innerWidth - 8) x = clientX - r.width - 16;
  if (x < 8) x = 8;
  if (y < 8) y = clientY + 18;
  t.style.transform = `translate(${Math.round(x)}px, ${Math.round(y)}px)`;
}
export function hideTip() { if (tipEl) tipEl.classList.remove('on'); }
const tHead = (s) => el('div', { class: 'tip-h', text: s });
const tRow = (color, label, value, sub, dash) => el('div', { class: 'tip-r' },
  el('span', { class: 'key' + (dash ? ' dash' : ''), style: `--k:${color}` }),
  el('span', { class: 'tip-v', text: value }), el('span', { class: 'tip-l', text: label }), sub ? el('span', { class: 'tip-s', text: sub }) : null);

// ------------------------------------------------------------------ helpers
function niceStep(raw) { const p = 10 ** Math.floor(Math.log10(raw)); const f = raw / p; return (f <= 1 ? 1 : f <= 2 ? 2 : f <= 2.5 ? 2.5 : f <= 5 ? 5 : 10) * p; }
function niceTicks(max, n = 5) { const step = niceStep(max / n); const out = []; for (let v = 0; v <= max + 1e-9; v += step) out.push(+v.toFixed(6)); return { ticks: out, top: out[out.length - 1] + (out[out.length - 1] < max ? step : 0) }; }

export function mount(host, draw) {
  let raf = 0; let lastW = 0;
  const run = () => { const w = Math.floor(host.clientWidth); if (w < 40) return; lastW = w; draw(w); };
  const ro = new ResizeObserver(() => { if (Math.floor(host.clientWidth) === lastW) return; cancelAnimationFrame(raf); raf = requestAnimationFrame(run); });
  ro.observe(host); run();
  return { redraw: run };
}

function frame(host, w, h, label) {
  const s = svg('svg', { viewBox: `0 0 ${w} ${h}`, width: w, height: h, role: 'img', 'aria-label': label, class: 'chart' });
  host.replaceChildren(s); return s;
}
const T = (x, y, text, o = {}) => svg('text', { x, y, text, 'text-anchor': o.anchor || 'start', 'dominant-baseline': o.base || 'auto', class: o.cls || 'ax', fill: o.fill }, null);
const line = (x1, y1, x2, y2, cls, extra = {}) => svg('line', { x1, y1, x2, y2, class: cls, ...extra });
const pathOf = (pts) => pts.map((p, i) => (i ? 'L' : 'M') + p[0].toFixed(1) + ' ' + p[1].toFixed(1)).join('');

// ------------------------------------------------------------------ 72-hour forecast chart
export function forecastChart(host, o) {
  const { forecast, ground, now, sunrise, sunset, camsLive, showCams } = o;
  if (!forecast.length) { host.textContent = 'No forecast available.'; return; }
  let pinned = null;
  const byT = new Map(ground.map((g) => [g.t, g]));
  const camsMap = new Map((camsLive || []).map((c) => [c.t, c.pm]));
  const draw = (w) => {
    const compact = w < 560; const h = compact ? 300 : 380;
    const m = { l: compact ? 38 : 44, r: compact ? 8 : 112, t: 22, b: 46 };
    const s = frame(host, w, h, `Forecast of PM2.5 for Karachi for the next ${forecast.length} hours. Open the table view for the numbers.`);
    const t0 = forecast[0].t, t1 = forecast[forecast.length - 1].t;
    const pw = w - m.l - m.r, ph = h - m.t - m.b;
    const x = (t) => m.l + ((t - t0) / (t1 - t0)) * pw;
    const meas = forecast.map((f) => byT.get(f.t)).filter(Boolean);
    const camsVals = showCams ? forecast.map((f) => camsMap.get(f.t)).filter((v) => v != null) : [];
    const maxV = Math.max(...forecast.map((f) => f.hi), ...meas.map((g) => g.pm), ...camsVals, 20) * 1.08;
    const { ticks, top } = niceTicks(maxV, compact ? 4 : 5);
    const y = (v) => m.t + ph - (v / top) * ph;

    // AQI category bands (status colours, quiet)
    let lo = 0;
    CATS.forEach((c) => {
      const hi = Math.min(c.pmHi, top); if (lo >= top) return;
      const y1 = y(hi), y0 = y(lo);
      s.append(svg('rect', { x: m.l, y: y1, width: pw, height: Math.max(0, y0 - y1), fill: c.color, opacity: 0.1 }));
      if (!compact && y0 - y1 > 15) s.append(T(m.l + pw + 8, (y0 + y1) / 2, c.band || c.short, { base: 'middle', cls: 'ax band' }));
      lo = c.pmHi;
    });
    // night shading
    for (let d = dayStart(t0) - 24 * HOUR; d <= t1 + 24 * HOUR; d += 24 * HOUR) {
      const a = d + sunset * 60000, b = d + 24 * HOUR + sunrise * 60000;
      const xa = clamp(x(a), m.l, m.l + pw), xb = clamp(x(b), m.l, m.l + pw);
      if (xb > xa) s.append(svg('rect', { x: xa, y: m.t, width: xb - xa, height: ph, fill: '#0b1b2b', opacity: 0.045 }));
    }
    // grid + y axis
    ticks.forEach((v) => { s.append(line(m.l, y(v), m.l + pw, y(v), 'grid')); s.append(T(m.l - 8, y(v), String(v), { anchor: 'end', base: 'middle' })); });
    const nowX = x(now); const unitRight = now >= t0 && now <= t1 && nowX - m.l < 130;
    s.append(unitRight ? T(m.l + pw, 10, 'µg/m³ of PM2.5', { cls: 'ax unit', anchor: 'end' }) : T(m.l, 10, 'µg/m³ of PM2.5', { cls: 'ax unit' }));
    // x axis: hour ticks + day labels
    const first = Math.ceil(t0 / (6 * HOUR)) * 6 * HOUR;
    for (let t = first; t <= t1; t += 6 * HOUR) {
      const hr = hourOfDay(t);
      s.append(line(x(t), m.t + ph, x(t), m.t + ph + 4, 'axisline'));
      if (!(compact && hr % 12)) s.append(T(x(t), m.t + ph + 16, hr === 0 ? '12 am' : clock(t), { anchor: 'middle' }));
      if (hr === 0 && t > t0 + HOUR) s.append(line(x(t), m.t, x(t), m.t + ph + 22, 'daysep'));
    }
    for (let d = dayStart(t0); d <= t1; d += 24 * HOUR) {
      const a = Math.max(d, t0), b = Math.min(d + 24 * HOUR, t1);
      if (b - a < 6 * HOUR) continue;
      s.append(T((x(a) + x(b)) / 2, m.t + ph + 36, `${dayShort(d)} ${dateShort(d)}`, { anchor: 'middle', cls: 'ax dayl' }));
    }
    // uncertainty band + forecast line
    const up = forecast.map((f) => [x(f.t), y(f.hi)]), dn = forecast.map((f) => [x(f.t), y(f.lo)]).reverse();
    s.append(svg('path', { d: pathOf([...up, ...dn]) + 'Z', fill: C.model, opacity: 0.16 }));
    if (camsVals.length) {
      const cp = forecast.filter((f) => camsMap.has(f.t)).map((f) => [x(f.t), y(camsMap.get(f.t))]);
      s.append(svg('path', { d: pathOf(cp), fill: 'none', stroke: C.cams, 'stroke-width': 2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round', 'stroke-dasharray': '5 4' }));
    }
    s.append(svg('path', { d: pathOf(forecast.map((f) => [x(f.t), y(f.pm)])), fill: 'none', stroke: C.model, 'stroke-width': 2.2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round' }));
    // measured hours
    meas.forEach((g) => {
      s.append(svg('circle', { cx: x(g.t), cy: y(g.pm), r: compact ? 3.5 : 4.5, fill: C.ink, stroke: C.surface, 'stroke-width': 2 }));
    });
    // now marker
    if (now >= t0 && now <= t1) {
      const nx = x(now);
      s.append(line(nx, m.t, nx, m.t + ph, 'nowline'));
      s.append(svg('rect', { x: nx - 17, y: m.t - 18, width: 34, height: 16, rx: 8, fill: C.ink }));
      s.append(T(nx, m.t - 10, 'Now', { anchor: 'middle', base: 'middle', cls: 'ax nowl' }));
    }
    // hover layer
    const cross = line(0, m.t, 0, m.t + ph, 'cross'); cross.style.display = 'none';
    const dotF = svg('circle', { r: 5.5, fill: C.model, stroke: C.surface, 'stroke-width': 2 }); dotF.style.display = 'none';
    s.append(cross, dotF);
    const hit = svg('rect', { x: m.l, y: m.t, width: pw, height: ph, fill: 'transparent', tabindex: 0, class: 'hit', role: 'application', 'aria-label': 'Forecast chart. Use the left and right arrow keys to read each hour.' });
    s.append(hit);
    const show = (idx, cx, cy) => {
      const f = forecast[idx]; const g = byT.get(f.t); const cv = camsMap.get(f.t);
      const px = x(f.t); cross.setAttribute('x1', px); cross.setAttribute('x2', px); cross.style.display = '';
      dotF.setAttribute('cx', px); dotF.setAttribute('cy', y(f.pm)); dotF.style.display = '';
      const rows = [tHead(stamp(f.t)), tRow(C.model, 'Forecast PM2.5', `${f0(f.pm)} µg/m³`, `80% range ${f0(f.lo)}–${f0(f.hi)}`),
        el('div', { class: 'tip-cat' }, el('span', { class: 'chip', style: `--c:${f.cat.color}` }), el('span', { text: `AQI ${f.aqi} · ${f.cat.short}` }))];
      if (cv != null) rows.push(tRow(C.cams, 'CAMS model', `${f0(cv)} µg/m³`, null, true));
      if (g) rows.push(tRow(C.ink, 'Measured by monitors', `${f0(g.pm)} µg/m³`, `${g.n ?? '?'} stations · AQI ${aqiFromPm25(g.pm)}`));
      const r = s.getBoundingClientRect();
      showTip(rows, cx ?? r.left + px * (r.width / w), cy ?? r.top + y(f.pm) * (r.height / h));
    };
    const idxAt = (clientX) => { const r = s.getBoundingClientRect(); const px = (clientX - r.left) * (w / r.width); const t = t0 + ((px - m.l) / pw) * (t1 - t0); let best = 0, bd = Infinity; forecast.forEach((f, i) => { const d = Math.abs(f.t - t); if (d < bd) { bd = d; best = i; } }); return best; };
    hit.addEventListener('pointermove', (e) => { pinned = idxAt(e.clientX); show(pinned, e.clientX, e.clientY); });
    hit.addEventListener('pointerleave', () => { cross.style.display = 'none'; dotF.style.display = 'none'; hideTip(); });
    hit.addEventListener('keydown', (e) => {
      if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return; e.preventDefault();
      let i = pinned == null ? forecast.findIndex((f) => f.t >= now) : pinned; if (i < 0) i = 0;
      pinned = clamp(i + (e.key === 'ArrowRight' ? 1 : -1), 0, forecast.length - 1); show(pinned);
    });
    hit.addEventListener('blur', () => { cross.style.display = 'none'; dotF.style.display = 'none'; hideTip(); });
  };
  return mount(host, draw);
}

// ------------------------------------------------------------------ day heat strip (hours as cells)
export function heatStrip(host, o) {
  const { forecast, ground, now } = o;
  const byT = new Map(ground.map((g) => [g.t, g]));
  const days = new Map();
  forecast.forEach((f) => { const d = dayStart(f.t); if (!days.has(d)) days.set(d, []); days.get(d).push(f); });
  const wrap = el('div', { class: 'strip' });
  const head = el('div', { class: 'strip-row strip-head' }, el('span', { class: 'strip-day' }));
  const hrs = el('div', { class: 'strip-cells' });
  for (let h = 0; h < 24; h++) hrs.append(el('span', { class: 'strip-hr', text: h % 6 === 0 ? (h === 0 ? '12a' : h === 12 ? '12p' : h < 12 ? h + 'a' : (h - 12) + 'p') : '' }));
  head.append(hrs); wrap.append(head);
  for (const [d, rows] of days) {
    const label = el('span', { class: 'strip-day' }, el('b', { text: dayShort(d) }), el('span', { text: dateShort(d) }));
    const cells = el('div', { class: 'strip-cells', role: 'img', 'aria-label': `${dayShort(d)} ${dateShort(d)}: hourly air quality category` });
    for (let h = 0; h < 24; h++) {
      const t = d + h * HOUR; const f = rows.find((r) => r.t === t); const g = byT.get(t);
      const cell = el('span', { class: 'cell' + (f || g ? '' : ' none') });
      if (f || g) {
        const useMeasured = g && t <= now; const pm = useMeasured ? g.pm : f.pm; const cat = catOfPm(pm);
        cell.style.setProperty('--c', cat.color);
        if (useMeasured) cell.classList.add('measured');
        cell.addEventListener('pointermove', (e) => {
          const rowsT = [tHead(stamp(t))];
          if (f) rowsT.push(tRow(C.model, 'Forecast', `${f0(f.pm)} µg/m³`, `AQI ${f.aqi} · ${f.cat.short}`));
          if (g) rowsT.push(tRow(C.ink, 'Measured', `${f0(g.pm)} µg/m³`, `AQI ${aqiFromPm25(g.pm)} · ${catOfPm(g.pm).short}`));
          showTip(rowsT, e.clientX, e.clientY);
        });
        cell.addEventListener('pointerleave', hideTip);
      }
      if (t <= now && t + HOUR > now) cell.classList.add('now');
      cells.append(cell);
    }
    wrap.append(el('div', { class: 'strip-row' }, label, cells));
  }
  host.replaceChildren(wrap);
}

// ------------------------------------------------------------------ line chart on a daily axis (2-3 series)
function dailyLines(host, o) {
  const { rows, series, ariaLabel, yTitle, labelEnds = true, hollowIf } = o; // rows: [{t, ...}]
  if (!rows.length) { host.textContent = 'Not enough data yet.'; return; }
  const draw = (w) => {
    const compact = w < 560; const h = compact ? 280 : 340;
    const direct = w >= 440; const m = { l: 42, r: direct ? 92 : 12, t: 16, b: 34 };
    const s = frame(host, w, h, ariaLabel);
    const t0 = rows[0].t, t1 = rows[rows.length - 1].t; const pw = w - m.l - m.r, ph = h - m.t - m.b;
    const x = (t) => m.l + (t1 === t0 ? pw / 2 : ((t - t0) / (t1 - t0)) * pw);
    const maxV = Math.max(...series.flatMap((se) => rows.map((r) => r[se.key] ?? 0)), 5) * 1.06;
    const { ticks, top } = niceTicks(maxV, 4); const y = (v) => m.t + ph - (v / top) * ph;
    ticks.forEach((v) => { s.append(line(m.l, y(v), m.l + pw, y(v), 'grid')); s.append(T(m.l - 8, y(v), String(v), { anchor: 'end', base: 'middle' })); });
    s.append(T(m.l, 8, yTitle, { cls: 'ax unit' }));
    const n = compact ? 4 : 6; const span = t1 - t0;
    for (let i = 0; i <= n; i++) { const t = t0 + (span * i) / n; const d = Math.round(t / (24 * HOUR)) * 24 * HOUR; s.append(T(x(d), m.t + ph + 20, dateShort(d), { anchor: i === 0 ? 'start' : i === n ? 'end' : 'middle' })); }
    if (o.fillBetween) {
      const [a, b] = o.fillBetween; const up = rows.map((r) => [x(r.t), y(r[a])]); const dn = rows.map((r) => [x(r.t), y(r[b])]).reverse();
      s.append(svg('path', { d: pathOf([...up, ...dn]) + 'Z', fill: C.cams, opacity: 0.1 }));
    }
    series.forEach((se) => {
      const pts = rows.filter((r) => r[se.key] != null).map((r) => [x(r.t), y(r[se.key])]);
      // A day with no value (CAMS was unavailable) leaves a gap, not a line drawn across it.
      const runs = []; let cur = [];
      rows.forEach((r) => { if (r[se.key] != null) cur.push([x(r.t), y(r[se.key])]); else if (cur.length) { runs.push(cur); cur = []; } });
      if (cur.length) runs.push(cur);
      runs.forEach((run) => {
        if (run.length === 1) s.append(svg('circle', { cx: run[0][0], cy: run[0][1], r: 3, fill: se.color }));
        else s.append(svg('path', { d: pathOf(run), fill: 'none', stroke: se.color, 'stroke-width': 2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round' }));
      });
      if (hollowIf) rows.forEach((r) => { if (r[se.key] != null && hollowIf(r) && se.key === series[0].key) s.append(svg('circle', { cx: x(r.t), cy: y(r[se.key]), r: 4, fill: C.surface, stroke: se.color, 'stroke-width': 2 })); });
      const last = pts[pts.length - 1];
      if (last) s.append(svg('circle', { cx: last[0], cy: last[1], r: 4, fill: se.color, stroke: C.surface, 'stroke-width': 2 }));
    });
    if (labelEnds && direct) {
      // direct labels at line ends, nudged apart so they never collide
      const ends = series.map((se) => { const r = [...rows].reverse().find((q) => q[se.key] != null); return { se, y: r ? y(r[se.key]) : null }; }).filter((e) => e.y != null).sort((a, b) => a.y - b.y);
      for (let i = 1; i < ends.length; i++) if (ends[i].y - ends[i - 1].y < 15) ends[i].y = ends[i - 1].y + 15;
      ends.forEach((e) => s.append(T(m.l + pw + 10, e.y, e.se.name, { base: 'middle', cls: 'ax lbl' })));
    }
    const cross = line(0, m.t, 0, m.t + ph, 'cross'); cross.style.display = 'none'; s.append(cross);
    const hit = svg('rect', { x: m.l, y: m.t, width: pw, height: ph, fill: 'transparent', class: 'hit', tabindex: 0, role: 'application', 'aria-label': ariaLabel + ' Use the arrow keys to read each day.' });
    s.append(hit); let pin = null;
    const show = (i, cx, cy) => {
      const r = rows[i]; const px = x(r.t); cross.setAttribute('x1', px); cross.setAttribute('x2', px); cross.style.display = '';
      const out = [tHead(o.tipHead(r)), ...series.filter((se) => r[se.key] != null).map((se) => tRow(se.color, se.name, o.fmt(r[se.key]), null, se.dash))];
      if (o.tipExtra) { const e = o.tipExtra(r); if (e) out.push(el('div', { class: 'tip-s', text: e })); }
      const b = s.getBoundingClientRect(); showTip(out, cx ?? b.left + px * (b.width / w), cy ?? b.top + m.t + 20);
    };
    const idxAt = (cx) => { const b = s.getBoundingClientRect(); const px = (cx - b.left) * (w / b.width); const t = t0 + ((px - m.l) / pw) * (t1 - t0); let best = 0, bd = Infinity; rows.forEach((r, i) => { const d = Math.abs(r.t - t); if (d < bd) { bd = d; best = i; } }); return best; };
    hit.addEventListener('pointermove', (e) => { pin = idxAt(e.clientX); show(pin, e.clientX, e.clientY); });
    hit.addEventListener('pointerleave', () => { cross.style.display = 'none'; hideTip(); });
    hit.addEventListener('blur', () => { cross.style.display = 'none'; hideTip(); });
    hit.addEventListener('keydown', (e) => { if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return; e.preventDefault(); pin = clamp((pin ?? rows.length - 1) + (e.key === 'ArrowRight' ? 1 : -1), 0, rows.length - 1); show(pin); });
  };
  return mount(host, draw);
}
export const scoreChart = (host, o) => dailyLines(host, o);
export const biasChart = (host, o) => dailyLines(host, o);

// ------------------------------------------------------------------ grouped bars (error by lead time)
export function leadBars(host, o) {
  const { groups, series } = o; // groups: [{name, values:{key:v}, n}]
  const draw = (w) => {
    const compact = w < 560; const h = compact ? 280 : 320;
    const m = { l: 40, r: 10, t: 22, b: 34 };
    const s = frame(host, w, h, 'Average forecast error by how far ahead the forecast looks, compared with CAMS and persistence.');
    const pw = w - m.l - m.r, ph = h - m.t - m.b;
    const maxV = Math.max(...groups.flatMap((g) => series.map((se) => g.values[se.key] ?? 0))) * 1.1;
    const { ticks, top } = niceTicks(maxV, 4); const y = (v) => m.t + ph - (v / top) * ph;
    ticks.forEach((v) => { s.append(line(m.l, y(v), m.l + pw, y(v), 'grid')); s.append(T(m.l - 8, y(v), String(v), { anchor: 'end', base: 'middle' })); });
    s.append(T(m.l, 10, 'Average error, µg/m³ (lower is better)', { cls: 'ax unit' }));
    const slot = pw / groups.length; const bw = Math.min(24, (slot - 18) / series.length - 2);
    groups.forEach((g, gi) => {
      const gx = m.l + slot * gi + slot / 2; const total = series.length * bw + (series.length - 1) * 2;
      series.forEach((se, si) => {
        const v = g.values[se.key]; if (v == null) return;
        const bx = gx - total / 2 + si * (bw + 2); const by = y(v); const bh = m.t + ph - by;
        const rr = Math.min(4, bh / 2);
        const d = `M${bx} ${m.t + ph}V${by + rr}Q${bx} ${by} ${bx + rr} ${by}H${bx + bw - rr}Q${bx + bw} ${by} ${bx + bw} ${by + rr}V${m.t + ph}Z`;
        const bar = svg('path', { d, fill: se.color, class: 'bar' });
        bar.addEventListener('pointermove', (e) => showTip([tHead(`${g.name} ahead`), tRow(se.color, se.name, `${f1(v)} µg/m³`, null, false), g.n ? el('div', { class: 'tip-s', text: `${g.n.toLocaleString('en-US')} hours scored` }) : null].filter(Boolean), e.clientX, e.clientY));
        bar.addEventListener('pointerleave', hideTip);
        s.append(bar);
        if (si === 0 && w >= 440) s.append(T(bx + bw / 2, by - 6, f1(v), { anchor: 'middle', cls: 'ax val' }));
      });
      s.append(T(gx, m.t + ph + 20, g.name, { anchor: 'middle' }));
    });
  };
  return mount(host, draw);
}

// ------------------------------------------------------------------ simple table (view-as-table)
export function tableOf(headers, rows) {
  const t = el('table', { class: 'tbl' });
  t.append(el('thead', {}, el('tr', {}, headers.map((h) => el('th', { scope: 'col', text: h })))));
  t.append(el('tbody', {}, rows.map((r) => el('tr', {}, r.map((c, i) => el(i ? 'td' : 'th', i ? {} : { scope: 'row' }, String(c)))))));
  return el('div', { class: 'tbl-wrap' }, t);
}
