// Everything the assistant may know, gathered before it answers. A mirror of
// src/chat_facts.py: same sections, same wording, same numbers.
//
// "kt" below means Karachi clock time held as UTC milliseconds, so the UTC
// getters on a Date read Karachi's wall clock. All data files use that clock.

import { aqiFromPm25, category } from './aqi.mjs';
import { parseCSV } from './csv.mjs';

export const LAT = 24.8607;
export const LON = 67.0011;
export const WEATHER_URL = 'https://api.open-meteo.com/v1/forecast';
export const DEFAULT_DATA_BASE = 'https://raw.githubusercontent.com/MufeedHaider/karachi-aqi-predictor/master';
const HOUR = 3600 * 1000;
const STALE_AFTER_HOURS = 30;
const PARTS = [['night', 0, 6], ['morning', 6, 12], ['afternoon', 12, 18], ['evening', 18, 24]];
const DAYS = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat'];
const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
const COMPASS = ['north', 'north-east', 'east', 'south-east', 'south', 'south-west', 'west', 'north-west'];
const WMO = {
  0: 'clear sky', 1: 'mainly clear', 2: 'partly cloudy', 3: 'overcast', 45: 'fog', 48: 'rime fog',
  51: 'light drizzle', 53: 'drizzle', 55: 'heavy drizzle', 56: 'freezing drizzle', 57: 'freezing drizzle',
  61: 'light rain', 63: 'rain', 65: 'heavy rain', 66: 'freezing rain', 67: 'freezing rain',
  71: 'light snow', 73: 'snow', 75: 'heavy snow', 77: 'snow grains', 80: 'light rain showers',
  81: 'rain showers', 82: 'heavy rain showers', 85: 'snow showers', 86: 'snow showers',
  95: 'thunderstorm', 96: 'thunderstorm with hail', 99: 'thunderstorm with hail',
};

const pad = (n) => String(n).padStart(2, '0');
/**
 * Round half to even on the value as written to 9 decimals, returned as text.
 * src/chat_facts.py does exactly the same (fixed()), so both sides print the
 * same digits even when a mean is an exact tie such as 90.25 or differs from
 * the other side by a floating-point ulp.
 */
export function fixed(x, nd = 1) {
  const s = Number(x).toFixed(9);
  const neg = s.startsWith('-');
  const digits = BigInt(s.replace('-', '').replace('.', ''));
  const div = 10n ** BigInt(9 - nd);
  let q = digits / div;
  const r = digits % div;
  const half = div / 2n;
  if (r > half || (r === half && q % 2n === 1n)) q += 1n;
  let t = q.toString().padStart(nd + 1, '0');
  if (nd > 0) t = `${t.slice(0, -nd)}.${t.slice(-nd)}`;
  return neg && q !== 0n ? `-${t}` : t;
}
const round = (x, nd = 1) => (x == null || Number.isNaN(x) ? null : Number(fixed(x, nd)));
const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;

/** "2026-11-29 19:00:00" or "2026-11-29T19:00" -> kt ms. */
export function parseKt(s) {
  const m = /^(\d{4})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2})/.exec(String(s));
  return m ? Date.UTC(+m[1], +m[2] - 1, +m[3], +m[4], +m[5]) : NaN;
}
export const nowKt = (nowMs = Date.now()) => Math.floor((nowMs + 5 * HOUR) / HOUR) * HOUR;

const label = (kt) => { const d = new Date(kt); return `${DAYS[d.getUTCDay()]} ${pad(d.getUTCDate())} ${MONTHS[d.getUTCMonth()]} ${pad(d.getUTCHours())}:00`; };
const dateLabel = (kt) => { const d = new Date(kt); return `${DAYS[d.getUTCDay()]} ${pad(d.getUTCDate())} ${MONTHS[d.getUTCMonth()]}`; };
const dayStart = (kt) => Math.floor(kt / (24 * HOUR)) * 24 * HOUR;
const partOf = (hour) => (PARTS.find(([, lo, hi]) => hour >= lo && hour < hi) || PARTS[0])[0];
const hourOf = (kt) => new Date(kt).getUTCHours();
const g = (x) => String(Number(x)); // like Python's {:g} for the values in these files

/** Group rows into [date, part] buckets in time order (rows must be sorted by time). */
function byPart(rows) {
  const buckets = new Map();
  for (const r of rows) {
    const key = `${dayStart(r.kt)}|${partOf(hourOf(r.kt))}`;
    if (!buckets.has(key)) buckets.set(key, { date: dayStart(r.kt), name: partOf(hourOf(r.kt)), rows: [] });
    buckets.get(key).rows.push(r);
  }
  return [...buckets.values()];
}

// ------------------------------------------------------------------ forecast

export function forecastFacts(csvRows, now, hoursAhead = 72) {
  if (!csvRows || !csvRows.length) return { error: 'no forecast has been published' };
  const all = csvRows.map((r) => ({ ...r, kt: parseKt(r.timestamp) })).filter((r) => !Number.isNaN(r.kt))
    .sort((a, b) => a.kt - b.kt);
  const upcoming = all.filter((r) => r.kt >= now);
  if (!upcoming.length) {
    return { error: 'the latest forecast has expired; no upcoming hours', now_karachi: label(now) };
  }
  const part = upcoming.filter((r) => r.kt < now + Math.max(1, Math.trunc(hoursAhead)) * HOUR);
  const num = (r, k) => (r[k] === '' || r[k] == null ? null : Number(r[k]));
  const pm = (r) => Number(r.pm2_5_predicted);
  let peak = part[0];
  let low = part[0];
  for (const r of part) { if (pm(r) > pm(peak)) peak = r; if (pm(r) < pm(low)) low = r; }
  const anchor = all[0].kt - HOUR;
  const hasRange = 'pm2_5_p10' in part[0] && 'pm2_5_p90' in part[0];
  const cams = part.map((r) => num(r, 'cams_pm2_5')).filter((v) => v != null);
  // One repeated CAMS value is a carried-forward stand-in, not a CAMS forecast.
  const hasCams = cams.length > 0 && new Set(cams).size > 1;

  const hours = part.map((r) => {
    let text = `${label(r.kt)} | PM2.5 ${g(r.pm2_5_predicted)}`;
    if (hasRange && num(r, 'pm2_5_p10') != null && num(r, 'pm2_5_p90') != null) {
      text += ` (80% range ${g(r.pm2_5_p10)} to ${g(r.pm2_5_p90)})`;
    }
    text += ` | AQI ${parseInt(r.aqi_predicted, 10)} ${r.aqi_category}`;
    if (hasCams && num(r, 'cams_pm2_5') != null) text += ` | CAMS ${g(r.cams_pm2_5)}`;
    return text;
  });

  const parts = byPart(part).map(({ date, name, rows }) => {
    const m = mean(rows.map(pm));
    const aqi = aqiFromPm25(m);
    const row = {
      when: `${dateLabel(date)} ${name}`,
      hours_covered: rows.length,
      mean_pm2_5: round(m, 1),
      highest_pm2_5: Math.max(...rows.map(pm)),
      lowest_pm2_5: Math.min(...rows.map(pm)),
      aqi_at_mean: aqi,
      category: category(aqi),
    };
    if (hasRange) {
      row.typical_80pct_range = `${fixed(mean(rows.map((r) => Number(r.pm2_5_p10))))} to ${fixed(mean(rows.map((r) => Number(r.pm2_5_p90))))}`;
    }
    return row;
  });

  const first = part[0];
  const at = (r) => ({ time: label(r.kt), pm2_5: pm(r), aqi: parseInt(r.aqi_predicted, 10), category: r.aqi_category });
  return {
    now_karachi: label(now),
    based_on_measurements_up_to: label(anchor),
    forecast_ends: label(all.at(-1).kt),
    this_hour: at(first),
    mean_pm2_5: round(mean(part.map(pm)), 1),
    peak: at(peak),
    lowest: at(low),
    parts_of_day: parts,
    hours,
  };
}

// ------------------------------------------------------------------- weather

const compass = (deg) => COMPASS[Math.floor(((((Number(deg) % 360) + 360) % 360) / 45) + 0.5) % 8];
function mode(values) {
  const v = values.filter((x) => x != null);
  if (!v.length) return null;
  const counts = new Map();
  for (const x of v) counts.set(x, (counts.get(x) || 0) + 1);
  // most common; a tie goes to the larger code (the more notable weather)
  return [...counts.entries()].sort((a, b) => b[1] - a[1] || b[0] - a[0])[0][0];
}

export function weatherFacts(payload, now) {
  try {
    const cur = payload.current;
    const out = {
      source: 'Open-Meteo',
      current: {
        time: label(parseKt(cur.time)),
        temperature_c: round(cur.temperature_2m),
        feels_like_c: round(cur.apparent_temperature),
        humidity_pct: round(cur.relative_humidity_2m, 0),
        wind_kmh: round(cur.wind_speed_10m),
        wind_from: compass(cur.wind_direction_10m),
        pressure_hpa: round(cur.surface_pressure, 0),
        cloud_cover_pct: round(cur.cloud_cover, 0),
        rain_mm_last_hour: round(cur.precipitation),
        conditions: WMO[Math.trunc(cur.weather_code)] || 'unknown',
      },
    };
    const h = payload.hourly;
    let rows = h.time.map((t, i) => ({
      kt: parseKt(t), temp: h.temperature_2m[i], rain_prob: h.precipitation_probability[i],
      rain_mm: h.precipitation[i], code: h.weather_code[i], wind: h.wind_speed_10m[i],
    }));
    rows = rows.filter((r) => r.kt >= now && r.kt < now + 72 * HOUR).sort((a, b) => a.kt - b.kt);
    const nn = (a) => a.filter((v) => v != null && !Number.isNaN(v));
    out.parts_of_day = byPart(rows).map(({ date, name, rows: rs }) => ({
      when: `${dateLabel(date)} ${name}`,
      temperature_c: round(mean(nn(rs.map((r) => r.temp)))),
      hottest_c: round(Math.max(...nn(rs.map((r) => r.temp)))),
      highest_rain_chance_pct: round(Math.max(...nn(rs.map((r) => r.rain_prob))), 0),
      rain_mm: round(nn(rs.map((r) => r.rain_mm)).reduce((s, v) => s + v, 0)),
      strongest_wind_kmh: round(Math.max(...nn(rs.map((r) => r.wind)))),
      conditions: WMO[mode(nn(rs.map((r) => r.code)).map(Math.trunc))] || 'unknown',
    }));
    return out;
  } catch {
    return { error: 'live weather is unavailable right now' };
  }
}

// ----------------------------------------------------------- accuracy, status

export const liveFacts = (live) => live || { error: 'no live track record yet' };

export function backtestFacts(res) {
  if (!res) return { error: 'no backtest results' };
  const intervals = res.intervals || {};
  const byLead = {};
  const heads = Object.keys(res.horizons || {}).sort((a, b) => Number(a) - Number(b));
  for (const h of heads) {
    const m = res.horizons[h];
    const row = {};
    for (const k of ['MAE', 'cams_MAE', 'skill_vs_cams', 'skill_vs_persistence', 'R2']) if (k in m) row[k] = m[k];
    if (intervals[h] && intervals[h].coverage != null) row.range_80_coverage = intervals[h].coverage;
    byLead[`${h}h`] = row;
  }
  return {
    evaluation: res.evaluation,
    mean_skill_vs_cams: res.mean_skill_vs_cams,
    mean_skill_vs_persistence: res.mean_skill_vs_persistence,
    by_lead_time: byLead,
  };
}

export function driversFacts(shapRows) {
  if (!shapRows || !shapRows.length) return { error: 'no SHAP results' };
  const top = shapRows.slice(0, 8).map((r) => ({
    feature: r.feature, label: r.label,
    mean_shap: round(Number(r.mean_shap), 2), horizon_hours: Number(r.horizon_hours),
  }));
  return { model: '24-hour XGBoost', top_features: top };
}

export function statusFacts(res, gate, drift, now) {
  res = res || {}; gate = gate || {}; drift = drift || {};
  const issued = res.forecast_issued_at ? parseKt(res.forecast_issued_at) : NaN;
  return {
    forecast_built_from_measurements_up_to: Number.isNaN(issued) ? null : label(issued),
    hours_since_that_measurement: Number.isNaN(issued) ? null : round((now - issued) / HOUR, 1),
    degraded_inputs: res.degraded_inputs || [],
    accuracy_gate: gate.decision ?? null,
    input_drift: drift.overall ?? null,
    drifted_inputs: Object.entries(drift.features || {}).filter(([, v]) => v.level === 'major').map(([k]) => k),
  };
}

export function warningsFor(forecast, weather, status) {
  const out = [];
  const degraded = status.degraded_inputs || [];
  if (degraded.length) {
    out.push(`Tonight's forecast was built without fresh ${degraded.join(' and ')} forecast data ` +
      '(last observed values were carried forward), so it is less reliable than usual.');
  }
  const age = status.hours_since_that_measurement;
  if (age != null && age > STALE_AFTER_HOURS) {
    out.push('The forecast has not been refreshed by the nightly update; it may be out of date.');
  }
  if (forecast.error) out.push('There is no usable air-quality forecast right now.');
  if (weather.error) out.push('Live weather could not be loaded for this answer.');
  return out;
}

/** inputs: { forecastRows, live, horizon, gate, drift, shapRows, weatherPayload } (any may be null) */
export function gather(inputs, now) {
  const forecast = forecastFacts(inputs.forecastRows, now);
  const weather = inputs.weatherPayload ? weatherFacts(inputs.weatherPayload, now)
    : { error: 'live weather is unavailable right now' };
  const status = statusFacts(inputs.horizon, inputs.gate, inputs.drift, now);
  return {
    now_karachi: label(now),
    location: 'Karachi, Pakistan (all times are Karachi local time)',
    warnings: warningsFor(forecast, weather, status),
    forecast,
    weather,
    live_accuracy: liveFacts(inputs.live),
    backtest_accuracy: backtestFacts(inputs.horizon),
    forecast_drivers: driversFacts(inputs.shapRows),
    status,
  };
}

export { parseCSV, label };
