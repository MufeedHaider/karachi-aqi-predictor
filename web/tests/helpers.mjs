import { readFileSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { gather, parseCSV, parseKt } from '../netlify/functions/lib/facts.mjs';

export const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..', '..');
export const read = (...p) => readFileSync(join(ROOT, ...p), 'utf8');
export const readJson = (...p) => JSON.parse(read(...p));

/** An Open-Meteo reply shaped like the real one, covering four days from `nowKtMs`'s date. */
export function weatherPayload(nowKtMs) {
  const start = Math.floor(nowKtMs / 86400000) * 86400000;
  const iso = (ms) => new Date(ms).toISOString().slice(0, 16);
  const times = Array.from({ length: 96 }, (_, i) => start + i * 3600000);
  return {
    current: {
      time: iso(nowKtMs), temperature_2m: 24.6, apparent_temperature: 25.9, relative_humidity_2m: 47,
      precipitation: 0, weather_code: 1, cloud_cover: 20, wind_speed_10m: 14.3, wind_direction_10m: 315,
      surface_pressure: 1014.2,
    },
    hourly: {
      time: times.map(iso),
      temperature_2m: times.map((t) => 20 + new Date(t).getUTCHours() % 12),
      precipitation_probability: times.map(() => 10),
      precipitation: times.map(() => 0),
      weather_code: times.map(() => 1),
      wind_speed_10m: times.map((t) => 12 + new Date(t).getUTCHours() % 5),
    },
  };
}

export function repoInputs(now) {
  return {
    forecastRows: parseCSV(read('data', 'forecast_72hr.csv')),
    live: readJson('models', 'live_results.json'),
    horizon: readJson('models', 'horizon_results.json'),
    gate: readJson('models', 'gate_report.json'),
    drift: readJson('models', 'drift_report.json'),
    shapRows: parseCSV(read('models', 'shap_importance.csv')),
    weatherPayload: weatherPayload(now),
  };
}

/** Karachi time of the forecast's first hour, as kt ms. */
export function firstHour() {
  const rows = parseCSV(read('data', 'forecast_72hr.csv'));
  return rows.map((r) => parseKt(r.timestamp)).sort((a, b) => a - b)[0];
}

export const factsAt = (hoursAfterStart = 5) => {
  const now = firstHour() + hoursAfterStart * 3600000;
  return { now, facts: gather(repoInputs(now), now) };
};

/** A Gemini REST reply carrying `text`. */
export const geminiReply = (text, finish = 'STOP') => ({
  status: 200,
  json: async () => ({ candidates: [{ finishReason: finish, content: { parts: [{ text }] } }] }),
});
export const status = (code) => ({ status: code, ok: code < 400, json: async () => ({}), text: async () => '' });
