// Loads the files and the live weather the facts are built from.
// Every fetch has a short timeout; a failure falls back to the last good copy
// (up to six hours old) so one slow request never blocks an answer.

import { parseCSV, LAT, LON, WEATHER_URL, DEFAULT_DATA_BASE } from './facts.mjs';

const FETCH_TIMEOUT_MS = 3000;
const FILE_TTL_MS = 5 * 60 * 1000;
const WEATHER_TTL_MS = 10 * 60 * 1000;
const STALE_OK_MS = 6 * 60 * 60 * 1000;

const cache = new Map(); // url -> { at, value }

export function clearCache() { cache.clear(); }

async function cached(url, ttl, parse, fetchImpl, clock) {
  const hit = cache.get(url);
  if (hit && clock() - hit.at < ttl) return hit.value;
  try {
    const resp = await fetchImpl(url, { signal: AbortSignal.timeout(FETCH_TIMEOUT_MS), headers: { Accept: '*/*' } });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const value = parse(await resp.text());
    cache.set(url, { at: clock(), value });
    return value;
  } catch {
    return hit && clock() - hit.at < STALE_OK_MS ? hit.value : null;
  }
}

const json = (t) => JSON.parse(t);

export function weatherUrl() {
  const p = new URLSearchParams({
    latitude: String(LAT), longitude: String(LON), timezone: 'Asia/Karachi', forecast_days: '4',
    wind_speed_unit: 'kmh',
    current: 'temperature_2m,apparent_temperature,relative_humidity_2m,precipitation,weather_code,cloud_cover,wind_speed_10m,wind_direction_10m,surface_pressure',
    hourly: 'temperature_2m,precipitation_probability,precipitation,weather_code,wind_speed_10m',
  });
  return `${WEATHER_URL}?${p}`;
}

export async function loadInputs({ base = DEFAULT_DATA_BASE, fetchImpl = fetch, clock = Date.now } = {}) {
  const f = (path, parse) => cached(`${base}/${path}`, FILE_TTL_MS, parse, fetchImpl, clock);
  const [forecastRows, live, horizon, gate, drift, shapRows, weatherPayload] = await Promise.all([
    f('data/forecast_72hr.csv', parseCSV),
    f('models/live_results.json', json),
    f('models/horizon_results.json', json),
    f('models/gate_report.json', json),
    f('models/drift_report.json', json),
    f('models/shap_importance.csv', parseCSV),
    cached(weatherUrl(), WEATHER_TTL_MS, json, fetchImpl, clock),
  ]);
  return { forecastRows, live, horizon, gate, drift, shapRows, weatherPayload };
}
