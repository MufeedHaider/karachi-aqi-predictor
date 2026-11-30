import { loadAll, loadWeather, REPO_URL } from './data.js';
import { aqiFromPm25, catOf, catOfPm, CATS } from './aqi.js';
import { createScene } from './scene.js';
import { forecastChart, heatStrip, scoreChart, biasChart, leadBars, tableOf, C } from './charts.js';
import { $, el, f0, f1, pct, HOUR, nowKt, parseKt, clock, stamp, dayShort, dateShort, dayLong, dateLong, dayStart, hourOfDay, ageText } from './util.js';

const state = { data: null, source: null, snapshotBuilt: null, wx: null, camsHourly: [], sun: { sunrise: 6 * 60 + 50, sunset: 17 * 60 + 45, real: false } };

// ---------------------------------------------------------------- boot
const scene = createScene($('#scene'));
start();

async function start() {
  const [all, wx] = await Promise.all([loadAll(), loadWeather().catch(() => ({ weather: null, cams: null }))]);
  state.data = all.data; state.source = all.source; state.snapshotBuilt = all.snapshotBuilt; state.wx = wx;
  readSun(); readCamsHourly();
  render();
  setInterval(tick, 60 * 1000);
}

function readSun() {
  const d = state.wx && state.wx.weather && state.wx.weather.daily;
  if (!d || !d.sunrise || !d.sunset) return;
  const today = new Date(nowKt()).toISOString().slice(0, 10);
  let i = d.time.indexOf(today); if (i < 0) i = 0;
  const mins = (s) => { const m = /T(\d{2}):(\d{2})/.exec(s); return m ? +m[1] * 60 + +m[2] : null; };
  const a = mins(d.sunrise[i]), b = mins(d.sunset[i]);
  if (a != null && b != null) state.sun = { sunrise: a, sunset: b, real: true };
}
function readCamsHourly() {
  // Live CAMS PM2.5 forecast straight from Open-Meteo (so we never draw a carried-forward value).
  const h = state.wx && state.wx.cams && state.wx.cams.hourly;
  if (h && h.time && h.pm2_5) state.camsHourly = h.time.map((t, i) => ({ t: parseKt(t), pm: h.pm2_5[i] })).filter((r) => Number.isFinite(r.t) && r.pm != null);
}

// ---------------------------------------------------------------- derived numbers
function currentHourKt() { return Math.floor(nowKt() / HOUR) * HOUR; }
function nowForecast() {
  const f = state.data.forecast; const t = currentHourKt();
  return f.find((r) => r.t === t) || null;
}
function lastMeasured() { const g = state.data.ground; return g.length ? g[g.length - 1] : null; }
function forecastExpired() { const f = state.data.forecast; return !f.length || nowKt() > f[f.length - 1].t + HOUR; }
function biasStats() {
  const r = state.data.recent; if (!r.length) return null;
  const last = r[r.length - 1].t; const win = r.filter((x) => x.cams != null && x.t > last - 30 * 24 * HOUR);
  const g = win.reduce((a, x) => a + x.ground, 0), c = win.reduce((a, x) => a + x.cams, 0);
  if (!win.length || g <= 0) return null;
  return { below: 1 - c / g, meanG: g / win.length, meanC: c / win.length, n: win.length };
}
function degraded() { return (state.data.horizon && state.data.horizon.degraded_inputs) || []; }

// ---------------------------------------------------------------- render
let first = true;
function render() {
  renderHero(); renderWeather(); renderNotice();
  renderForecast(); renderPlan(); renderCams(); renderRecord(); renderModel(); renderStatus();
  first = false;
}

function tick() { const w = $('#when'); if (w) w.textContent = stamp(nowKt()); scene.repaint(); }

function cloudFromCode(c) { if (c == null) return 0; if (c === 0) return 0; if (c === 1) return 1; if (c === 2) return 3; return 5; }
const WMO = { 0: 'Clear sky', 1: 'Mostly clear', 2: 'Partly cloudy', 3: 'Overcast', 45: 'Fog', 48: 'Fog', 51: 'Light drizzle', 53: 'Drizzle', 55: 'Heavy drizzle', 61: 'Light rain', 63: 'Rain', 65: 'Heavy rain', 80: 'Showers', 81: 'Showers', 82: 'Heavy showers', 95: 'Thunderstorm' };
const compass = (d) => ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW'][Math.round(d / 45) % 8];

function renderHero() {
  const d = state.data; const now = nowKt(); const nf = nowForecast(); const lm = lastMeasured(); const expired = forecastExpired();
  let pm = null, basis = '';
  if (nf && !expired) { pm = nf.pm; basis = 'model'; } else if (lm && now - lm.t <= 36 * HOUR) { pm = lm.pm; basis = 'measured'; }
  const aqi = pm == null ? null : aqiFromPm25(pm); const cat = catOf(aqi);
  $('#when').textContent = stamp(now);
  $('#aqiNum').textContent = aqi == null ? 'n/a' : String(aqi); $('#aqiNum').classList.toggle('empty', aqi == null);
  $('#heroCat').textContent = cat ? cat.name : 'No recent reading';
  $('#heroAdvice').textContent = cat ? cat.advice : 'The forecast has run out and the latest monitor reading is more than a day and a half old. The nightly update will fix this.';
  const facts = $('#facts'); facts.replaceChildren();
  const add = (strong, rest) => facts.append(el('li', {}, el('b', { text: strong }), ' ', rest));
  if (basis === 'model') add(`${f0(nf.pm)} µg/m³ of PM2.5`, `is the model's estimate for this hour (80% range ${f0(nf.lo)}–${f0(nf.hi)}).`);
  else if (basis === 'measured') add(`${f0(pm)} µg/m³ of PM2.5`, 'was the last monitor reading. The forecast has expired and is waiting for tonight\'s update.');
  if (lm) { const age = now - lm.t; add(`${f0(lm.pm)} µg/m³ at ${clock(lm.t)}`, `was the last hour the monitors reported (AQI ${aqiFromPm25(lm.pm)}, ${ageText(age)}).`); }
  const bs = biasStats(); const camsNow = state.wx && state.wx.cams && state.wx.cams.current && state.wx.cams.current.pm2_5;
  if (camsNow != null && bs) add(`CAMS says ${f0(camsNow)} µg/m³ right now.`, `Over the last 30 days it read ${pct(bs.below)} lower than Karachi's monitors, so treat it as a floor.`);
  else if (bs) add('The global CAMS model', `read ${pct(bs.below)} lower than Karachi's monitors over the last 30 days.`);

  {
    const sceneAqiPm = pm == null ? 45 : pm;
    const dt = new Date(now); const nowMin = dt.getUTCHours() * 60 + dt.getUTCMinutes();
    const code = state.wx && state.wx.weather && state.wx.weather.current ? state.wx.weather.current.weather_code : null;
    scene.update({ pm: sceneAqiPm, nowMin, sunrise: state.sun.sunrise, sunset: state.sun.sunset, cloud: cloudFromCode(code) }, first, (r) => {
      const h = $('#now'); if (h.dataset.tone !== r.tone) h.dataset.tone = r.tone;
    });
  }
  if (cat) $('#heroCat').style.setProperty('--c', cat.color);
}

function renderWeather() {
  const host = $('#wx'); host.replaceChildren();
  const c = state.wx && state.wx.weather && state.wx.weather.current; if (!c) return;
  const item = (v, l) => el('div', {}, el('b', { text: v }), el('span', { text: l }));
  host.append(
    item(`${f0(c.temperature_2m)}°C`, `${WMO[c.weather_code] || 'Weather now'}, feels ${f0(c.apparent_temperature)}°`),
    item(`${f0(c.relative_humidity_2m)}%`, 'humidity'),
    item(`${f0(c.wind_speed_10m)} km/h`, `wind from ${compass(c.wind_direction_10m)}`),
    item(`${f0(c.surface_pressure)} hPa`, 'pressure'));
  if (state.sun.real) host.append(item(`${clock(Date.UTC(2000, 0, 1, 0, state.sun.sunrise))} / ${clock(Date.UTC(2000, 0, 1, 0, state.sun.sunset))}`, 'sunrise / sunset'));
}

function renderNotice() {
  const n = $('#notice'); const msgs = [];
  const anySnap = Object.values(state.source).includes('snapshot'); const missing = Object.values(state.source).includes('missing');
  if (missing) msgs.push('Some data could not be loaded, so parts of this page are empty.');
  else if (anySnap) msgs.push(`GitHub could not be reached, so some of this page shows a saved copy${state.snapshotBuilt ? ` from ${state.snapshotBuilt.slice(0, 10)}` : ''}.`);
  if (forecastExpired()) msgs.push('The forecast has run out. The nightly update will publish the next one.');
  if (!state.sun.real) msgs.push('Live sunrise and sunset were unavailable, so the sky uses an estimate.');
  n.hidden = !msgs.length; n.textContent = msgs.join(' ');
}

// ---------------------------------------------------------------- forecast section
function upcoming() { const t = currentHourKt(); const f = state.data.forecast.filter((r) => r.t >= t); return f.length ? f : state.data.forecast; }

function renderForecast() {
  const d = state.data; const f = d.forecast; if (!f.length) { $('#lede').textContent = 'No forecast has been published yet.'; return; }
  const up = upcoming(); const peak = up.reduce((a, b) => (b.pm > a.pm ? b : a)); const low = up.reduce((a, b) => (b.pm < a.pm ? b : a));
  const unh = up.filter((r) => r.aqi > 150).length, sens = up.filter((r) => r.aqi > 100).length;
  const lede = `From ${clock(up[0].t)} to ${stamp(up[up.length - 1].t)}, the model expects PM2.5 between ${f0(low.pm)} and ${f0(peak.pm)} µg/m³ (AQI ${low.aqi} to ${peak.aqi}). ` +
    `The cleanest hour is ${stamp(low.t)} and the worst is ${stamp(peak.t)}. ` +
    (unh ? `${unh} of ${up.length} hours are in the Unhealthy range (AQI above 150)${sens > unh ? `, and ${sens} are above 100` : ''}.` : sens ? `${sens} of ${up.length} hours are above AQI 100.` : 'Every hour stays at or below AQI 100.');
  $('#lede').textContent = lede;

  const deg = degraded().includes('CAMS'); const camsLive = state.camsHourly.length ? state.camsHourly : null;
  const showCams = !!camsLive; $('#legCams').hidden = !showCams;
  forecastChart($('#chartForecast'), { forecast: f, ground: d.ground, now: nowKt(), sunrise: state.sun.sunrise, sunset: state.sun.sunset, camsLive, showCams });
  const camsMap = new Map((camsLive || []).map((c) => [c.t, c.pm]));
  $('#tblForecast').replaceChildren(tableOf(['Time', 'Forecast µg/m³', '80% range', 'AQI', 'Category', 'CAMS µg/m³', 'Measured µg/m³'],
    f.map((r) => { const g = d.ground.find((x) => x.t === r.t); return [stamp(r.t), f1(r.pm), `${f0(r.lo)}–${f0(r.hi)}`, r.aqi, r.cat.short, camsMap.has(r.t) ? f1(camsMap.get(r.t)) : '–', g ? f1(g.pm) : '–']; })));
  heatStrip($('#strip'), { forecast: f, ground: d.ground, now: nowKt() });
  const key = $('#catkey'); key.replaceChildren(...CATS.slice(0, 5).map((c, i) => el('span', {}, el('i', { class: 'sw', style: `--c:${c.color}` }), `${c.short} (${i ? CATS[i - 1].max + 1 : 0}–${c.max})`)));
  const dot = el('span', {}, el('i', { class: 'sw dotkey' }), 'Dot = measured');
  key.append(dot);
}

function renderPlan() {
  const up = upcoming(); const host = $('#plan'); host.replaceChildren();
  const days = new Map(); up.forEach((r) => { const k = dayStart(r.t); if (!days.has(k)) days.set(k, []); days.get(k).push(r); });
  const win = (rows, n) => { let best = null; for (let i = 0; i + n <= rows.length; i++) { const sl = rows.slice(i, i + n); if (sl[n - 1].t - sl[0].t !== (n - 1) * HOUR) continue; const m = sl.reduce((a, b) => a + b.pm, 0) / n; if (!best || m < best.m) best = { m, t0: sl[0].t, t1: sl[n - 1].t + HOUR }; } return best; };
  for (const [d, rows] of days) {
    const mean = rows.reduce((a, b) => a + b.pm, 0) / rows.length; const mc = catOfPm(mean);
    const b = win(rows, 3); const pk = rows.reduce((a, c) => (c.pm > a.pm ? c : a));
    const row = el('div', { class: 'plan-row' },
      el('div', { class: 'plan-day' }, el('b', { text: dayLong(d) }), el('span', { text: dateLong(d) })),
      el('div', { class: 'plan-cat' }, el('span', { class: 'chip', style: `--c:${mc.color}` }), el('span', { text: `${mc.short}, average AQI ${aqiFromPm25(mean)}${d === dayStart(currentHourKt()) ? ' for the rest of the day' : ''}` })),
      el('div', { class: 'plan-best' }, b ? el('span', {}, el('b', { text: `${clock(b.t0)} to ${clock(b.t1)}` }), ` is the cleanest stretch (about ${f0(b.m)} µg/m³).`) : 'Not enough hours left today.'),
      el('div', { class: 'plan-peak' }, `Worst: ${clock(pk.t)}, ${f0(pk.pm)} µg/m³`));
    host.append(row);
  }
  $('#planNote').textContent = 'These windows come straight from the forecast. The typical miss is shown under "Has it actually been right?", so treat them as a guide, not a promise.';
}

// ---------------------------------------------------------------- CAMS bias
function renderCams() {
  const bs = biasStats(); const r = state.data.recent;
  const byDay = new Map(); r.forEach((x) => { if (x.cams == null) return; const k = dayStart(x.t); if (!byDay.has(k)) byDay.set(k, { g: 0, c: 0, n: 0 }); const o = byDay.get(k); o.g += x.ground; o.c += x.cams; o.n++; });
  const rows = [...byDay].filter(([, o]) => o.n >= 12).map(([t, o]) => ({ t, measured: o.g / o.n, cams: o.c / o.n })).sort((a, b) => a.t - b.t);
  if (bs) $('#camsStat').textContent = `Over the last 30 days the monitors averaged ${f0(bs.meanG)} µg/m³. CAMS averaged ${f0(bs.meanC)}, which is ${pct(bs.below)} lower.`;
  biasChart($('#chartBias'), { rows, ariaLabel: 'Daily average PM2.5 from Karachi monitors compared with the CAMS model over the last 30 days.', yTitle: 'µg/m³ of PM2.5', fillBetween: ['measured', 'cams'],
    series: [{ key: 'measured', name: 'Monitors', color: C.ink }, { key: 'cams', name: 'CAMS', color: C.cams }], fmt: (v) => `${f0(v)} µg/m³`, tipHead: (x) => `${dayShort(x.t)} ${dateShort(x.t)}`,
    tipExtra: (x) => `CAMS was ${pct(1 - x.cams / x.measured)} lower` });
  $('#tblBias').replaceChildren(tableOf(['Day', 'Monitors µg/m³', 'CAMS µg/m³'], rows.map((x) => [`${dayShort(x.t)} ${dateShort(x.t)}`, f1(x.measured), f1(x.cams)])));
}

// ---------------------------------------------------------------- track record
function periodText(p) { const m = /(\d{4}-\d{2}-\d{2}) to (\d{4}-\d{2}-\d{2})/.exec(p || ''); if (!m) return p || ''; return `${dateShort(parseKt(m[1] + ' 00:00'))} to ${dateShort(parseKt(m[2] + ' 00:00'))}`; }
function renderRecord() {
  const live = state.data.live; const daily = state.data.daily; const stats = $('#stats'); stats.replaceChildren();
  const add = (v, l, note) => stats.append(el('li', {}, el('b', { text: v }), el('span', { class: 'sl', text: l }), note ? el('span', { class: 'sn', text: note }) : null));
  if (live && live.overall) {
    const o = live.overall;
    add(`${f1(o.MAE)} µg/m³`, 'Typical miss across every forecast hour', `CAMS missed by ${f1(o.cams_MAE)}`);
    add(pct(o.skill_vs_cams), 'Smaller error than CAMS', `${live.days_beating_cams} nights beat it`);
    add(pct(o.skill_vs_persistence), 'Smaller error than "same as now"', `${f1(o.persistence_MAE)} µg/m³ for the guess`);
    if (live.interval_80) { const cv = live.interval_80.coverage; add(pct(cv), 'Of readings inside the 80% range', cv < 0.77 ? 'Aimed for 80%, so the range runs a little narrow' : cv > 0.83 ? 'Aimed for 80%, so the range runs a little wide' : 'Right on the 80% target'); }
    add((live.n_points || 0).toLocaleString('en-US'), 'Forecast hours scored', `${live.n_forecasts_scored} nightly forecasts, ${periodText(live.period)}`);
  }
  const mk = (run) => daily.map((r) => ({ t: r.t, model: run ? r.runMae : r.mae, cams: run ? r.runCams : r.cams, pers: run ? r.runPers : r.pers, hours: r.hours }));
  const series = [{ key: 'model', name: 'This model', color: C.model }, { key: 'cams', name: 'CAMS', color: C.cams }, { key: 'pers', name: '"Same as now"', color: C.pers }];
  let mode = 'daily';
  const draw = () => { scoreChart($('#chartScore'), { rows: mk(mode === 'running'), series, ariaLabel: 'Average forecast error for each night\'s forecast, compared with CAMS and a same-as-now guess.', yTitle: 'Average miss, µg/m³', fmt: (v) => `${f1(v)} µg/m³`, tipHead: (x) => `Forecast issued ${dayShort(x.t)} ${dateShort(x.t)}`, tipExtra: (x) => (x.hours < 72 ? `Only ${x.hours} of 72 hours measured so far` : null), hollowIf: (x) => x.hours < 72 && mode === 'daily' }); };
  draw();
  document.querySelectorAll('.seg button').forEach((b) => b.addEventListener('click', () => { mode = b.dataset.mode; document.querySelectorAll('.seg button').forEach((x) => { const on = x === b; x.classList.toggle('on', on); x.setAttribute('aria-pressed', String(on)); }); draw(); }));
  $('#tblScore').replaceChildren(tableOf(['Issued', 'Hours scored', 'Model', 'CAMS', '"Same as now"'], daily.map((r) => [`${dayShort(r.t)} ${dateShort(r.t)}`, r.hours, f1(r.mae), f1(r.cams), f1(r.pers)])));

  if (live && live.buckets) {
    const names = { '1-6h': '1–6 h', '7-12h': '7–12 h', '13-24h': '13–24 h', '25-48h': '25–48 h', '49-72h': '49–72 h' };
    const groups = Object.entries(live.buckets).map(([k, b]) => ({ name: names[k] || k, n: b.n_points, values: { model: b.MAE, cams: b.cams_MAE, pers: b.persistence_MAE } }));
    leadBars($('#chartLead'), { groups, series });
    $('#tblLead').replaceChildren(tableOf(['Hours ahead', 'Model', 'CAMS', '"Same as now"', 'Hours scored'], groups.map((g) => [g.name, f1(g.values.model), f1(g.values.cams), f1(g.values.pers), g.n.toLocaleString('en-US')])));
    const allBeat = Object.values(live.buckets).every((b) => b.MAE < b.cams_MAE && b.MAE < b.persistence_MAE);
    const sub = $('#chartLead').parentElement.querySelector('.sub');
    sub.textContent = allBeat ? 'The further ahead, the harder it gets, but the model stays ahead of both baselines at every distance.' : 'The further ahead, the harder it gets. Compare each group against the two baselines.';
  }
  const hz = state.data.horizon;
  $('#recordNote').textContent = `Winter is the hard season: PM2.5 here often triples. In the 5-fold backtest, which covers every season, the model beats CAMS by ${hz ? pct(hz.mean_skill_vs_cams) : '–'} and "same as now" by ${hz ? pct(hz.mean_skill_vs_persistence) : '–'} on average, and the live record above is the stricter test. Beating CAMS is expected, because CAMS is a coarse global model with no local correction. "Same as now" is the fairer yardstick.`;
}

// ---------------------------------------------------------------- model drivers
function renderModel() {
  const shap = state.data.shap.slice(0, 8); const host = $('#shap'); host.replaceChildren();
  if (!shap.length) return; const max = Math.max(...shap.map((s) => s.v));
  shap.forEach((s) => host.append(el('div', { class: 'shap-row' }, el('span', { class: 'shap-l', text: s.label }), el('span', { class: 'shap-t' }, el('span', { class: 'shap-b', style: `width:${(s.v / max) * 100}%` })), el('span', { class: 'shap-v', text: f1(s.v) }))));
}

// ---------------------------------------------------------------- status
function renderStatus() {
  const d = state.data; const hz = d.horizon; const host = $('#statusList'); host.replaceChildren();
  const row = (ok, title, text) => host.append(el('li', {}, el('span', { class: 'st ' + (ok === true ? 'ok' : ok === false ? 'warn' : 'info'), 'aria-hidden': 'true', text: ok === true ? '✓' : ok === false ? '!' : 'i' }), el('div', {}, el('b', { text: title }), el('span', { text }))));
  if (hz) {
    const gen = new Date(hz.generated_at); const genKt = gen.getTime() + 5 * HOUR;
    $('#statusSub').textContent = `Last nightly run finished ${stamp(genKt)} Karachi time (${ageText(nowKt() - genKt)}).`;
    row(true, 'Forecast', `Built from measurements up to ${stamp(parseKt(hz.forecast_issued_at))}. The CAMS archive the model needs lags real time, which is why "now" is an estimate.`);
    const dg = degraded();
    row(dg.length ? false : true, 'Forecast inputs', dg.length ? `The ${dg.map((x) => (x === 'CAMS' ? 'CAMS forecast' : 'weather forecast')).join(' and ')} could not be fetched at the last run, so the model carried the last observed values forward for ${dg.length > 1 ? 'those inputs' : 'that input'}. Accuracy is lower on such nights.` : 'The weather forecast and CAMS forecast were both available at the last run.');
  }
  const g = d.gate; if (g) row(g.decision === 'pass', 'Accuracy gate', g.decision === 'pass' ? 'The latest retrain passed every check (beats CAMS, beats "same as now", no regression against the live model).' : `The latest retrain was "${g.decision}". Yesterday's forecast stays live.`);
  const reg = d.registry; if (reg.length) { const pass = reg.filter((r) => r.gate === 'pass').length; row(null, 'Model registry', `${reg.length} model versions recorded; ${pass} passed the gate${reg.length - pass ? ` and ${reg.length - pass} did not` : ''}.`); }
  const dr = d.drift; if (dr) { const moved = Object.entries(dr.features || {}).filter(([, v]) => v.level && v.level !== 'stable').map(([k]) => k); row(dr.overall === 'stable', 'Input drift', `Compared with the same weeks last year: ${dr.overall}${moved.length ? `. Changed most: ${moved.slice(0, 4).map(prettyFeature).join(', ')}.` : '.'}`); }
  const live = Object.values(state.source).filter((s) => s === 'live').length; const total = Object.keys(state.source).length;
  row(live === total ? true : false, 'This page', live === total ? 'All data on this page was read live from the public repository a moment ago.' : `${live} of ${total} data files loaded live. The rest come from a saved copy.`);
}
const prettyFeature = (k) => ({ ground_pm25: 'measured PM2.5', cams_pm25: 'CAMS PM2.5', cams_gap: 'CAMS gap', wind_speed: 'wind speed', humidity: 'humidity', temperature: 'temperature', cams_pm10: 'CAMS PM10' }[k] || k);
