# Karachi AQI Predictor

[![Tests](https://github.com/MufeedHaider/karachi-aqi-predictor/actions/workflows/tests.yml/badge.svg)](https://github.com/MufeedHaider/karachi-aqi-predictor/actions/workflows/tests.yml)
[![Nightly retrain](https://github.com/MufeedHaider/karachi-aqi-predictor/actions/workflows/retrain.yml/badge.svg)](https://github.com/MufeedHaider/karachi-aqi-predictor/actions/workflows/retrain.yml)
[![Live app](https://img.shields.io/badge/live-dashboard-ff4b4b?logo=streamlit&logoColor=white)](https://karachi-aqi-predictor-8pjtbx9mwerlftrzvp3ckg.streamlit.app)
![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python)

**[→ Live website](https://karachi-aqi-predictor.netlify.app/)** (fast public site with the chat assistant) · **[▶ Demo video, 1.5 min](https://youtu.be/HC7QEVO6hUE)**

[![Demo video](https://img.youtube.com/vi/HC7QEVO6hUE/maxresdefault.jpg)](https://youtu.be/HC7QEVO6hUE)

Forecasts Karachi's **measured** PM2.5 and AQI 1–72 hours ahead, retrains itself
every night, scores every forecast it publishes against what the monitors later
measured, and answers questions about the forecast in English, Urdu or Roman
Urdu through a Gemini assistant that is not allowed to invent numbers.

**[→ Live dashboard](https://karachi-aqi-predictor-8pjtbx9mwerlftrzvp3ckg.streamlit.app)**:
the *Scoreboard* page shows each day's forecast next to what actually happened.
The `web/` folder is a faster public website with the same assistant (see below).

## Results

<!-- RESULTS:START -->
| | |
|---|---|
| **Live forecasts scored** | 116 forecasts, 8,241 hours (2026-09-04 to 2026-12-29) |
| **Live error (MAE)** | 13.64 µg/m³: **38% lower than persistence**, 48% lower than the CAMS forecast |
| **Forecasts that beat CAMS** | 108 of 112 |
| **Backtest** (5-fold rolling origin) | 26% lower MAE than persistence, 31% than seasonal naive, 52% than CAMS |
| **80% prediction range** | held the measured value 73%–82% of the time in backtest, 71% over 6,369 live hours |
| **Assistant eval** (39 questions) | 100% of final answers fully grounded, 100% used the right facts or declined correctly; verifier caught invented numbers in 1 first drafts |
| **Verifier stress test** | caught 420 of 492 seeded wrong numbers (85%); blocked 0 of 500 correct ones |
| **Unattended** | retrained every night for 25 nights in a row (since 04 Dec 2026) |
| **Tests** | 159, run before every retrain and on every push |

<sub>Updated automatically by the nightly job · 2026-12-29</sub>
<!-- RESULTS:END -->

Persistence ("PM2.5 stays as it is now") is the honest headline baseline.
CAMS is ECMWF's operational forecast, and the live comparison uses the CAMS
forecast published at the same time; but CAMS is a 45 km global model with no
local bias correction, so beating it is expected rather than remarkable.

## How it works

```
OpenAQ (10 Karachi ground monitors)      Open-Meteo (weather + CAMS forecasts)
                  └────────────────┬─────────────────┘
                     48 features, nothing from the future
                                   ↓
           72 XGBoost models, one per lead hour, each predicting the change
                                   ↓
     rolling-origin backtest → accuracy gate → forecast + 80% range → Streamlit
                                   ↓
     next nights: forecast scored against measurements → live scoreboard
```

- **Target is measured PM2.5, not CAMS.** CAMS reads 37% low over Karachi across
  the year and 2.4× low in December. It is used as an input instead, together
  with how far it currently sits from the monitors, and the model learns to
  correct it. SHAP confirms the top two drivers are *measured minus CAMS (now)*
  and *CAMS forecast for the target hour*.
- **72 direct models.** Model *h* predicts *t+h* from what is known at *t*. A
  recursive version fed its own output back and produced a flat line.
- **Predict the change, not the level.** Tree models cannot extrapolate a
  near-identity mapping, so they predict ΔPM2.5 and add it to the current reading.

## Evaluation and what was fixed

The current version came out of an audit of an earlier one that reported a
near-perfect R². That score was leakage: two features (`pm2_5[t]/pm10[t]` and
`wind_speed[t]/pm2_5[t]`) let the same-hour target be rebuilt by division.

| Problem found | Fix |
|---|---|
| Target leakage through two ratio features | Label moved to *t+h*; leakage tests, including one that reproduces the old bug |
| Trained to imitate CAMS, which misses Karachi's winter | Target is measured PM2.5; CAMS became an input and a benchmark |
| One 80/20 split put the whole test set in summer | 5-fold rolling-origin backtest, every season tested |
| Recursive forecast came out flat | 72 direct per-horizon models with real forecast inputs |
| Interpolation and full-data outlier caps peeked at the future | Forward-fill only; caps from training rows only |
| A dead monitor feed shown as live | `src/freshness.py` rejects stale readings |
| Gaps in the AQI breakpoints, two EPA standards in use | One AQI module with a sweep test |

Backtests use analysed weather and CAMS rather than the forecasts that existed
at the time, so they are slightly optimistic. The live scoreboard removes that
caveat.

## Forecast assistant

One question costs one Gemini call. The code first gathers every fact an answer
could need: the 72-hour forecast (by hour and by part of day), live weather for
Karachi from Open-Meteo, the live and backtest accuracy, the main drivers and
the system status. Gemini only writes the answer from that list.

A verifier then checks every number, date and time in the answer against the
list, matching the precision the answer used. An answer with a value that is not
in the list is regenerated once. If it still fails, or Gemini is slow or
unavailable, the user gets a plain answer written directly from the data, so
there is always an answer, and it is always grounded. Time limits are fixed
(about 8 s on the website, 20 s in the dashboard) and a rate-limited model is
never waited on.

- **Where it runs:** `src/analyst.py` (Streamlit dashboard) and
  `web/netlify/functions/` (website). The two are kept identical by
  `tests/test_web_parity.py`, which runs both on the same inputs.
- **Eval:** 39 questions in `evals/analyst_eval.jsonl` (English, Urdu, Roman Urdu,
  weather, out-of-scope, prompt injection, false premises), run nightly when a
  Gemini key is configured.
- **Verifier stress test:** `src/verifier_benchmark.py` writes answers from real
  facts, nudges one number by 2–50%, and counts how many the verifier blocks.
  Misses are collisions, where the wrong number happens to equal another real
  value in the same data.
- **Not included:** a live "right now" PM2.5 reading. The assistant uses the
  forecast for the current hour plus live weather, and says so.

## Website

`web/` is a static site plus one serverless function (`/api/chat`). It reads the
nightly files straight from this repository, so a retrain updates the site
without a redeploy.

1. Netlify: new site from this repository, **Base directory** `web`.
2. Environment variable `GEMINI_API_KEY` (never in the repository). Optional:
   `GEMINI_MODEL`, `GEMINI_FALLBACK_MODEL`, `ALLOWED_ORIGINS`.
3. `web/netlify.toml` skips deploys when nothing inside `web/` changed, so the
   nightly data commits do not use deploy credits.

Without a key the chat box still answers, in plain sentences straight from the data.
Tests: `node --test web/tests/*.test.mjs`.

## Production safeguards

| | |
|---|---|
| **Accuracy gate** | A retrain that is worse than the live model does not publish |
| **Model registry** | `models/registry.jsonl`: one line per nightly version, with metrics and gate result |
| **80% prediction ranges** | Conformalised quantile regression, coverage checked in backtest and live |
| **Drift page** | This week's inputs against the same weeks last year |
| **Tests** | Run on every push (`tests.yml`) and before every retrain (`retrain.yml`) |

## Run it

```bash
pip install -r requirements.txt
python -m pytest tests -q
node --test web/tests/*.test.mjs        # website function (Node 20+)
streamlit run dashboard/app.py          # uses the committed data/ and models/
```

With Docker:

```bash
docker build -t karachi-aqi .                         # dashboard image
docker run -p 8501:8501 karachi-aqi                   # → http://localhost:8501

docker build --target pipeline -t karachi-aqi-pipeline .
docker run -e OPENAQ_API_KEY=... karachi-aqi-pipeline # tests, then the full nightly pipeline
```

The full pipeline needs a free [OpenAQ key](https://explore.openaq.org/register)
in `.env` as `OPENAQ_API_KEY`. The assistant needs `GEMINI_API_KEY`.

## Limitations

- One year of data and one winter so far; the live record covers September onward.
- Ground monitors are low-cost optical sensors (city median of about 6 per hour).
- Forecasts go live about 5 hours after their latest measurement, because the
  CAMS archive the pipeline needs lags real time.
- The verifier checks numbers, dates and times, not wording: an answer can be
  grounded and still phrased poorly, and a number spelled out in words ("forty")
  is not checked.
- If Open-Meteo's CAMS data is unavailable when a forecast is made, that forecast
  is flagged, shows no CAMS value, and is left out of the comparison with CAMS.

## License

MIT
