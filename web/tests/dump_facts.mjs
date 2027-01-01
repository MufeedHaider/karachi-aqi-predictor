// Prints the facts the website's function would build from the data files under a root,
// for a given Karachi time and weather payload. Used by tests/test_web_parity.py to
// check the JavaScript and Python implementations agree.
//   node dump_facts.mjs <data root> <now as "YYYY-MM-DD HH:MM"> <weather.json>
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { gather, parseCSV, parseKt } from '../netlify/functions/lib/facts.mjs';

const [root, nowStr, weatherPath] = process.argv.slice(2);
const read = (...p) => readFileSync(join(root, ...p), 'utf8');
const readJson = (...p) => { try { return JSON.parse(read(...p)); } catch { return null; } };
const inputs = {
  forecastRows: parseCSV(read('data', 'forecast_72hr.csv')),
  live: readJson('models', 'live_results.json'),
  horizon: readJson('models', 'horizon_results.json'),
  gate: readJson('models', 'gate_report.json'),
  drift: readJson('models', 'drift_report.json'),
  shapRows: parseCSV(read('models', 'shap_importance.csv')),
  weatherPayload: weatherPath === '-' ? null : JSON.parse(readFileSync(weatherPath, 'utf8')),
};
process.stdout.write(JSON.stringify(gather(inputs, parseKt(nowStr))));
