// The answer built straight from the facts, used whenever the language model
// cannot be. Plain code: instant, and it cannot say anything the data does not.
// Mirrors fallback_answer() in src/analyst.py.

const ADVICE = {
  Good: 'Air quality is good; outdoor activity is fine.',
  Moderate: 'Air quality is acceptable; unusually sensitive people may want to limit long outdoor effort.',
  'Unhealthy for Sensitive Groups': 'Sensitive groups should take extra care and limit long outdoor effort.',
  Unhealthy: 'Everyone should reduce prolonged outdoor exertion; sensitive groups should stay indoors where they can.',
  'Very Unhealthy': 'Avoid outdoor exertion; sensitive groups should stay indoors.',
  Hazardous: 'Stay indoors and avoid all outdoor exertion.',
};

const g = (x) => String(Number(x));

export function fallbackAnswer(facts) {
  const lines = [];
  const cur = (facts.weather || {}).current;
  if (cur) {
    lines.push(`Weather in Karachi at ${cur.time}: ${cur.temperature_c} °C (feels like ${cur.feels_like_c} °C), ` +
      `humidity ${g(cur.humidity_pct)}%, wind ${cur.wind_kmh} km/h from the ${cur.wind_from}, ${cur.conditions}.`);
  }
  const fc = facts.forecast || {};
  if (fc.this_hour) {
    const { this_hour: h, peak, lowest: low } = fc;
    lines.push(`Air quality forecast for ${h.time}: PM2.5 ${g(h.pm2_5)} µg/m³, AQI ${h.aqi} (${h.category}). ` +
      `Over the next 72 hours the highest is ${g(peak.pm2_5)} µg/m³ at ${peak.time} (AQI ${peak.aqi}, ${peak.category}) ` +
      `and the lowest is ${g(low.pm2_5)} µg/m³ at ${low.time}.`);
    if (ADVICE[h.category]) lines.push(ADVICE[h.category]);
  } else {
    lines.push(fc.error || 'There is no air-quality forecast available right now.');
  }
  if ((facts.warnings || []).length) lines.push(facts.warnings[0]);
  return lines.join('\n\n');
}
