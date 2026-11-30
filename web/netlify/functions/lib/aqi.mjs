// US EPA AQI for PM2.5 (breakpoints effective 6 May 2024), mirroring src/aqi.py:
// upper bounds only, so no value can fall between bands.
const BANDS = [
  [9.0, 0, 50],
  [35.4, 51, 100],
  [55.4, 101, 150],
  [125.4, 151, 200],
  [225.4, 201, 300],
  [325.4, 301, 500],
];

// Python's round() sends exact halves to the even neighbour; Math.round does not.
function roundHalfEven(x) {
  const r = Math.round(x);
  return Math.abs(x % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
}

export function aqiFromPm25(pm) {
  if (pm == null || Number.isNaN(Number(pm))) return null;
  const c = Math.max(0, Number(pm));
  let lo = 0;
  for (const [hi, aLo, aHi] of BANDS) {
    if (c <= hi) {
      const span = hi - lo;
      return span <= 0 ? aLo : roundHalfEven(((aHi - aLo) / span) * (c - lo) + aLo);
    }
    lo = hi;
  }
  return 500;
}

// Names exactly as src/aqi.py spells them, because the facts the model reads
// and the answers it writes use these words.
const CATEGORIES = [
  [50, 'Good'],
  [100, 'Moderate'],
  [150, 'Unhealthy for Sensitive Groups'],
  [200, 'Unhealthy'],
  [300, 'Very Unhealthy'],
  [1e9, 'Hazardous'],
];

export function category(aqi) {
  if (aqi == null) return null;
  return (CATEGORIES.find(([max]) => aqi <= max) || CATEGORIES.at(-1))[1];
}
