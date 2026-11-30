// US EPA AQI for PM2.5 (breakpoints effective 6 May 2024).
// Mirrors src/aqi.py in the Python project: upper bounds only, so no gaps.
const BANDS = [
  [9.0, 0, 50],
  [35.4, 51, 100],
  [55.4, 101, 150],
  [125.4, 151, 200],
  [225.4, 201, 300],
  [325.4, 301, 500],
];

export function aqiFromPm25(pm) {
  if (pm == null || Number.isNaN(pm)) return null;
  let c = Math.max(0, Number(pm));
  let lo = 0;
  for (const [hi, aLo, aHi] of BANDS) {
    if (c <= hi) {
      const span = hi - lo;
      return span <= 0 ? aLo : Math.round(((aHi - aLo) / span) * (c - lo) + aLo);
    }
    lo = hi;
  }
  return 500;
}

// Category identity: label + colour + the PM2.5 range it covers.
export const CATS = [
  { id: 'good', max: 50, name: 'Good', short: 'Good', color: '#2f9e6b', pmHi: 9.0,
    advice: 'Air quality is good. Safe for all outdoor activity.' },
  { id: 'moderate', max: 100, name: 'Moderate', short: 'Moderate', color: '#d9b20f', pmHi: 35.4,
    advice: 'Acceptable. Unusually sensitive people should limit long exertion outdoors.' },
  { id: 'usg', max: 150, name: 'Unhealthy for sensitive groups', short: 'Unhealthy (sensitive)', band: 'Sensitive groups', color: '#ee8a1f', pmHi: 55.4,
    advice: 'Children, older adults and people with asthma or heart or lung conditions should limit long outdoor exertion.' },
  { id: 'unhealthy', max: 200, name: 'Unhealthy', short: 'Unhealthy', color: '#d23f3f', pmHi: 125.4,
    advice: 'Everyone should cut down on long outdoor exertion. Sensitive groups should stay indoors.' },
  { id: 'veryunhealthy', max: 300, name: 'Very unhealthy', short: 'Very unhealthy', color: '#8a3aa0', pmHi: 225.4,
    advice: 'Health alert. Everyone should avoid outdoor exertion.' },
  { id: 'hazardous', max: 1e9, name: 'Hazardous', short: 'Hazardous', color: '#6a1b34', pmHi: 1e9,
    advice: 'Health emergency. Stay indoors with windows closed.' },
];

export function catOf(aqi) {
  if (aqi == null) return null;
  return CATS.find((c) => aqi <= c.max) || CATS[CATS.length - 1];
}
export function catOfPm(pm) { return catOf(aqiFromPm25(pm)); }
