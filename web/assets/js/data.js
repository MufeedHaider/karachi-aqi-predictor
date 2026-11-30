import { parseKt, parseCSV, parseJSONL, num } from './util.js';
import { aqiFromPm25, catOf } from './aqi.js';

const RAW = 'https://raw.githubusercontent.com/MufeedHaider/karachi-aqi-predictor/master/';
export const REPO_URL = 'https://github.com/MufeedHaider/karachi-aqi-predictor';

const FILES = {
  forecast: 'data/forecast_72hr.csv',
  ground: 'data/ground_history.csv',
  recent: 'data/recent_history.csv',
  daily: 'models/live_daily.csv',
  live: 'models/live_results.json',
  horizon: 'models/horizon_results.json',
  shap: 'models/shap_importance.csv',
  gate: 'models/gate_report.json',
  drift: 'models/drift_report.json',
  registry: 'models/registry.jsonl',
};

async function fetchText(url, ms = 12000) {
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), ms);
  try {
    const r = await fetch(url, { signal: ctl.signal, credentials: 'omit', referrerPolicy: 'no-referrer' });
    if (!r.ok) throw new Error('HTTP ' + r.status);
    return await r.text();
  } finally { clearTimeout(timer); }
}

async function loadSnapshot() {
  try { return JSON.parse(await fetchText('data/snapshot.json', 8000)); } catch { return null; }
}

// Fetch every project file straight from the GitHub repo (the nightly job
// commits fresh copies). Any file that fails falls back to the saved snapshot.
export async function loadAll() {
  const snap = await loadSnapshot();
  const texts = {}; const source = {};
  await Promise.all(Object.entries(FILES).map(async ([key, path]) => {
    try { texts[key] = await fetchText(RAW + path); source[key] = 'live'; }
    catch {
      if (snap && snap.files && snap.files[path] != null) { texts[key] = snap.files[path]; source[key] = 'snapshot'; }
      else { texts[key] = null; source[key] = 'missing'; }
    }
  }));
  return { data: normalise(texts), source, snapshotBuilt: snap ? snap.built_at : null };
}

const tryJSON = (t) => { try { return t ? JSON.parse(t) : null; } catch { return null; } };

export function normalise(t) {
  const forecast = parseCSV(t.forecast || '').map((r) => ({
    t: parseKt(r.timestamp), h: num(r.horizon_hour), pm: num(r.pm2_5_predicted),
    lo: num(r.pm2_5_p10), hi: num(r.pm2_5_p90), aqi: num(r.aqi_predicted),
    cams: num(r.cams_pm2_5),
  })).filter((r) => Number.isFinite(r.t) && r.pm != null).sort((a, b) => a.t - b.t);
  forecast.forEach((r) => {
    if (r.aqi == null) r.aqi = aqiFromPm25(r.pm);
    r.cat = catOf(r.aqi);
    if (r.lo == null) r.lo = r.pm;
    if (r.hi == null) r.hi = r.pm;
  });

  const ground = parseCSV(t.ground || '').map((r) => ({ t: parseKt(r.timestamp), pm: num(r.pm2_5), n: num(r.n_stations) }))
    .filter((r) => Number.isFinite(r.t) && r.pm != null).sort((a, b) => a.t - b.t);

  const recent = parseCSV(t.recent || '').map((r) => ({
    t: parseKt(r.timestamp), ground: num(r.ground_pm25), cams: num(r.cams_pm25),
  })).filter((r) => Number.isFinite(r.t) && r.ground != null).sort((a, b) => a.t - b.t);

  const daily = parseCSV(t.daily || '').map((r) => ({
    t: parseKt(r.issued_from), hours: num(r.hours_scored), mae: num(r.mae), cams: num(r.cams_mae),
    pers: num(r.persistence_mae), observed: num(r.observed_mean), beat: String(r.beat_cams).toLowerCase() === 'true',
    runMae: num(r.running_mae), runCams: num(r.running_cams_mae), runPers: num(r.running_persistence_mae),
  })).filter((r) => Number.isFinite(r.t) && r.mae != null).sort((a, b) => a.t - b.t);

  const shap = parseCSV(t.shap || '').map((r) => ({ feature: r.feature, label: r.label, v: num(r.mean_shap) }))
    .filter((r) => r.v != null);

  return {
    forecast, ground, recent, daily, shap,
    live: tryJSON(t.live), horizon: tryJSON(t.horizon), gate: tryJSON(t.gate), drift: tryJSON(t.drift),
    registry: parseJSONL(t.registry || ''),
  };
}

// ---------- Open-Meteo: live weather and the CAMS model "right now" ----------
const LAT = 24.8607, LON = 67.0011;
export async function loadWeather() {
  const w = `https://api.open-meteo.com/v1/forecast?latitude=${LAT}&longitude=${LON}` +
    '&current=temperature_2m,apparent_temperature,relative_humidity_2m,wind_speed_10m,wind_direction_10m,surface_pressure,weather_code,is_day' +
    '&daily=sunrise,sunset&timezone=Asia%2FKarachi&forecast_days=3';
  const a = `https://air-quality-api.open-meteo.com/v1/air-quality?latitude=${LAT}&longitude=${LON}` +
    '&current=pm2_5,pm10&hourly=pm2_5&timezone=Asia%2FKarachi&forecast_days=4';
  const [wr, ar] = await Promise.allSettled([fetchText(w, 9000), fetchText(a, 9000)]);
  const out = { weather: null, cams: null };
  if (wr.status === 'fulfilled') out.weather = tryJSON(wr.value);
  if (ar.status === 'fulfilled') out.cams = tryJSON(ar.value);
  return out;
}
