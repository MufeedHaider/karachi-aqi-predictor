// The number, date and time checker. A line-for-line mirror of the grounding
// section of src/analyst.py: tests/fixtures/verifier_cases.json is run against
// both implementations, so a change in one that is not made in the other fails.

const MONTH = '(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|' +
  'Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)';
const B = '(?<![A-Za-z0-9_])';
const E = '(?![A-Za-z0-9_])';
const SP = '[ \\t\\n\\r\\u00a0]+';

const ISO = new RegExp(B + '[0-9]{4}-[0-9]{2}-[0-9]{2}(?:[T ][0-9]{2}:[0-9]{2}(?::[0-9]{2}(?:\\.[0-9]+)?)?' +
  '(?:Z|[+-][0-9]{2}:?[0-9]{2})?)?', 'g');
const DATE_DM = new RegExp(B + '([0-9]{1,2})(?:st|nd|rd|th)?' + SP + '(' + MONTH + ')' + E, 'g');
const DATE_MD = new RegExp(B + '(' + MONTH + ')\\.?' + SP + '([0-9]{1,2})(?:st|nd|rd|th)?' + E + '(?!:)', 'g');
const TIME = new RegExp(B + '([01]?[0-9]|2[0-3]):([0-5][0-9])' + E, 'g');
const NUMBER = /(?<![A-Za-z0-9_.])-?[0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?/g;
const OTHER_DIGITS = /[٠-٩۰-۹०-९０-９]+/g;

export const TRIVIAL = new Set([...Array(13).keys()].map(String).concat(['24', '48', '72', '80', '100']));

const isYear = (token) => /^20[2-3][0-9]$/.test(token);
const sub = (re, text) => text.replace(re, ' ');
const all = (re, text) => [...text.matchAll(re)];

function findDates(text) {
  text = sub(ISO, text);
  const found = all(DATE_DM, text).map((m) => [m[0], Number(m[1]), m[2].slice(0, 3)]);
  text = sub(DATE_DM, text);
  return found.concat(all(DATE_MD, text).map((m) => [m[0], Number(m[2]), m[1].slice(0, 3)]));
}

function findTimes(text) {
  text = sub(ISO, text);
  return all(TIME, text).map((m) => [m[0], Number(m[1]), Number(m[2])]);
}

export function withoutDatesAndTimes(text) {
  for (const re of [ISO, DATE_DM, DATE_MD, TIME]) text = sub(re, text);
  return text;
}

export function numbersIn(obj) {
  const text = withoutDatesAndTimes(JSON.stringify(obj));
  return new Set(all(NUMBER, text).map((m) => parseFloat(m[0].replace(/,/g, ''))));
}

// Numbers, dates and times in `answer` that the facts do not contain.
export function ungroundedNumbers(answer, factsList) {
  const values = new Set();
  const factsDates = new Set();
  const factsTimes = new Set();
  for (const out of factsList) {
    for (const v of numbersIn(out)) values.add(v);
    const text = JSON.stringify(out);
    for (const [, d, m] of findDates(text)) factsDates.add(`${d} ${m}`);
    for (const [, h, mi] of findTimes(text)) factsTimes.add(`${h}:${mi}`);
  }

  const bad = [];
  for (const [word, d, m] of findDates(answer)) if (!factsDates.has(`${d} ${m}`)) bad.push(word);
  for (const [word, h, mi] of findTimes(answer)) if (!factsTimes.has(`${h}:${mi}`)) bad.push(word);
  bad.push(...(answer.match(OTHER_DIGITS) || []));

  const rest = withoutDatesAndTimes(answer);
  for (const m of all(NUMBER, rest)) {
    const token = m[0];
    if (TRIVIAL.has(token) || isYear(token)) continue;
    const x = parseFloat(token.replace(/,/g, ''));
    const decimals = token.includes('.') ? token.split('.')[1].length : 0;
    const tolerance = 0.5 * 10 ** -decimals + 1e-9;
    const after = rest.slice(m.index + token.length, m.index + token.length + 2).trimStart();
    const pct = after.startsWith('%');
    let ok = false;
    for (const v of values) {
      if (Math.abs(v - x) <= tolerance || (pct && Math.abs(v * 100 - x) <= tolerance)) { ok = true; break; }
    }
    if (!ok) bad.push(token);
  }
  return bad;
}
