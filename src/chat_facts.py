"""
Everything the chat assistant is allowed to know, gathered before it answers.

The first version let the model decide which of five tools to call, one round
trip at a time. That was slow (each trip is a network call), and it sometimes
skipped the tools and answered "technical issue" without looking. Now the
facts are collected up front, in plain code, and the model makes one call with
all of them in front of it. It cannot get a number from anywhere else: every
number in its answer is checked against these facts afterwards (analyst.py).

Sections:
  forecast   the 72-hour PM2.5 / AQI forecast, hour by hour and by part of day
  weather    live weather now and the next three days (Open-Meteo)
  live       how accurate published forecasts have actually been
  backtest   rolling-origin backtest accuracy by lead time
  drivers    what the 24-hour model leans on (SHAP)
  status     data age, degraded inputs, accuracy gate, input drift

Pure functions of their inputs (a clock and some files), so tests can pin both.
"""

from __future__ import annotations

import json
import os
from decimal import ROUND_HALF_EVEN, Decimal

import pandas as pd

from aqi import aqi_from_pm25, category

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.path.join(ROOT, "data")
MODELS = os.path.join(ROOT, "models")

LAT, LON = 24.8607, 67.0011
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"
WEATHER_TIMEOUT_S = 4

# Parts of the Karachi day, as [start, end) clock hours. Night hours belong to
# the calendar date they fall on.
PARTS = [("night", 0, 6), ("morning", 6, 12), ("afternoon", 12, 18), ("evening", 18, 24)]

# A forecast older than this has not been refreshed by the nightly job.
STALE_AFTER_HOURS = 30

WMO = {
    0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast",
    45: "fog", 48: "rime fog", 51: "light drizzle", 53: "drizzle", 55: "heavy drizzle",
    56: "freezing drizzle", 57: "freezing drizzle", 61: "light rain", 63: "rain",
    65: "heavy rain", 66: "freezing rain", 67: "freezing rain", 71: "light snow",
    73: "snow", 75: "heavy snow", 77: "snow grains", 80: "light rain showers",
    81: "rain showers", 82: "heavy rain showers", 85: "snow showers", 86: "snow showers",
    95: "thunderstorm", 96: "thunderstorm with hail", 99: "thunderstorm with hail",
}

COMPASS = ["north", "north-east", "east", "south-east", "south", "south-west",
           "west", "north-west"]


def _label(ts) -> str:
    return f"{ts:%a %d %b %H:00}"


def _date_label(ts) -> str:
    return f"{ts:%a %d %b}"


def _part_of(hour: int) -> str:
    for name, lo, hi in PARTS:
        if lo <= hour < hi:
            return name
    return "night"


def _read_json(name):
    path = os.path.join(MODELS, name)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def _forecast_frame():
    path = os.path.join(DATA, "forecast_72hr.csv")
    return pd.read_csv(path, parse_dates=["timestamp"]) if os.path.exists(path) else None


def fixed(x, nd=1) -> str:
    """Round half to even on the value as written to 9 decimals, and return text.

    The website does exactly the same thing in JavaScript (lib/facts.mjs), so
    both sides print the same digits even when a mean lands on an exact tie such
    as 90.25 or differs from the other side by a floating-point ulp."""
    q = Decimal(f"{float(x):.9f}").quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_EVEN)
    if q == 0:
        q = abs(q)
    return format(q, "f")


def _num(x, nd=1):
    return None if x is None or pd.isna(x) else float(fixed(x, nd))


# ------------------------------------------------------------------ forecast

def forecast_facts(now: pd.Timestamp, hours_ahead: int = 72) -> dict:
    """PM2.5 and AQI forecast from the current hour onward, in Karachi time."""
    fc = _forecast_frame()
    if fc is None:
        return {"error": "no forecast has been published"}
    upcoming = fc[fc["timestamp"] >= now]
    if upcoming.empty:
        return {"error": "the latest forecast has expired; no upcoming hours",
                "now_karachi": _label(now)}
    part = upcoming[upcoming["timestamp"] < now + pd.Timedelta(hours=max(1, int(hours_ahead)))]
    peak = part.loc[part["pm2_5_predicted"].idxmax()]
    low = part.loc[part["pm2_5_predicted"].idxmin()]
    anchor = fc["timestamp"].min() - pd.Timedelta(hours=1)
    has_range = {"pm2_5_p10", "pm2_5_p90"} <= set(part.columns)
    # A CAMS column holding one repeated value is a carried-forward stand-in
    # (older forecast files), not a CAMS forecast: leave it out.
    has_cams = ("cams_pm2_5" in part.columns and part["cams_pm2_5"].notna().any()
                and part["cams_pm2_5"].nunique() > 1)

    hours = []
    for _, r in part.iterrows():
        text = f"{_label(r['timestamp'])} | PM2.5 {r['pm2_5_predicted']:g}"
        if has_range and pd.notna(r["pm2_5_p10"]) and pd.notna(r["pm2_5_p90"]):
            text += f" (80% range {r['pm2_5_p10']:g} to {r['pm2_5_p90']:g})"
        text += f" | AQI {int(r['aqi_predicted'])} {r['aqi_category']}"
        if has_cams and pd.notna(r["cams_pm2_5"]):
            text += f" | CAMS {r['cams_pm2_5']:g}"
        hours.append(text)

    periods = []
    keyed = part.assign(_date=part["timestamp"].dt.normalize(),
                        _part=part["timestamp"].dt.hour.map(_part_of))
    for (date, name), grp in keyed.groupby(["_date", "_part"], sort=False):
        mean = float(grp["pm2_5_predicted"].mean())
        aqi = aqi_from_pm25(mean)
        row = {
            "when": f"{_date_label(date)} {name}",
            "hours_covered": int(len(grp)),
            "mean_pm2_5": _num(mean, 1),
            "highest_pm2_5": float(grp["pm2_5_predicted"].max()),
            "lowest_pm2_5": float(grp["pm2_5_predicted"].min()),
            "aqi_at_mean": int(aqi),
            "category": category(aqi),
        }
        if has_range:
            row["typical_80pct_range"] = (
                f"{fixed(grp['pm2_5_p10'].mean())} to {fixed(grp['pm2_5_p90'].mean())}")
        periods.append(row)

    first = part.iloc[0]
    return {
        "now_karachi": _label(now),
        "based_on_measurements_up_to": _label(anchor),
        "forecast_ends": _label(fc["timestamp"].max()),
        "this_hour": {"time": _label(first["timestamp"]),
                      "pm2_5": float(first["pm2_5_predicted"]),
                      "aqi": int(first["aqi_predicted"]),
                      "category": first["aqi_category"]},
        "mean_pm2_5": _num(part["pm2_5_predicted"].mean(), 1),
        "peak": {"time": _label(peak["timestamp"]), "pm2_5": float(peak["pm2_5_predicted"]),
                 "aqi": int(peak["aqi_predicted"]), "category": peak["aqi_category"]},
        "lowest": {"time": _label(low["timestamp"]), "pm2_5": float(low["pm2_5_predicted"]),
                   "aqi": int(low["aqi_predicted"]), "category": low["aqi_category"]},
        "parts_of_day": periods,
        "hours": hours,
    }


# ------------------------------------------------------------------- weather

def _compass(deg) -> str:
    return COMPASS[int((float(deg) % 360) / 45 + 0.5) % 8]


def _mode(values):
    """Most common value; a tie goes to the larger code (the more notable weather)."""
    values = [v for v in values if v is not None]
    return max(set(values), key=lambda v: (values.count(v), v)) if values else None


def weather_facts(now: pd.Timestamp, payload: dict | None = None) -> dict:
    """Live weather and the coming days, from Open-Meteo (no key needed).

    `payload` lets tests supply a response; otherwise it is fetched with a short
    timeout, because a slow weather call must not hold up an air-quality answer.
    """
    if payload is None:
        try:
            import requests

            resp = requests.get(WEATHER_URL, params={
                "latitude": LAT, "longitude": LON, "timezone": "Asia/Karachi",
                "forecast_days": 4, "wind_speed_unit": "kmh",
                "current": ("temperature_2m,apparent_temperature,relative_humidity_2m,"
                            "precipitation,weather_code,cloud_cover,wind_speed_10m,"
                            "wind_direction_10m,surface_pressure"),
                "hourly": ("temperature_2m,precipitation_probability,precipitation,"
                           "weather_code,wind_speed_10m"),
            }, timeout=WEATHER_TIMEOUT_S)
            resp.raise_for_status()
            payload = resp.json()
        except Exception:
            return {"error": "live weather is unavailable right now"}

    try:
        cur = payload["current"]
        out = {
            "source": "Open-Meteo",
            "current": {
                "time": _label(pd.Timestamp(cur["time"])),
                "temperature_c": _num(cur["temperature_2m"]),
                "feels_like_c": _num(cur["apparent_temperature"]),
                "humidity_pct": _num(cur["relative_humidity_2m"], 0),
                "wind_kmh": _num(cur["wind_speed_10m"]),
                "wind_from": _compass(cur["wind_direction_10m"]),
                "pressure_hpa": _num(cur["surface_pressure"], 0),
                "cloud_cover_pct": _num(cur["cloud_cover"], 0),
                "rain_mm_last_hour": _num(cur["precipitation"]),
                "conditions": WMO.get(int(cur["weather_code"]), "unknown"),
            },
        }
        h = payload["hourly"]
        frame = pd.DataFrame({
            "timestamp": pd.to_datetime(h["time"]),
            "temp": h["temperature_2m"], "rain_prob": h["precipitation_probability"],
            "rain_mm": h["precipitation"], "code": h["weather_code"],
            "wind": h["wind_speed_10m"],
        })
    except (KeyError, TypeError, ValueError):
        return {"error": "live weather is unavailable right now"}

    frame = frame[(frame["timestamp"] >= now)
                  & (frame["timestamp"] < now + pd.Timedelta(hours=72))]
    frame["_date"] = frame["timestamp"].dt.normalize()
    frame["_part"] = frame["timestamp"].dt.hour.map(_part_of)
    parts = []
    for (date, name), grp in frame.groupby(["_date", "_part"], sort=False):
        parts.append({
            "when": f"{_date_label(date)} {name}",
            "temperature_c": _num(grp["temp"].mean()),
            "hottest_c": _num(grp["temp"].max()),
            "highest_rain_chance_pct": _num(grp["rain_prob"].max(), 0),
            "rain_mm": _num(grp["rain_mm"].sum()),
            "strongest_wind_kmh": _num(grp["wind"].max()),
            "conditions": WMO.get(_mode(list(grp["code"].dropna().astype(int))), "unknown"),
        })
    out["parts_of_day"] = parts
    return out


# ----------------------------------------------------------- accuracy, status

def live_facts() -> dict:
    live = _read_json("live_results.json")
    return live or {"error": "no live track record yet"}


def backtest_facts() -> dict:
    res = _read_json("horizon_results.json")
    if not res:
        return {"error": "no backtest results"}
    intervals = res.get("intervals") or {}
    by_lead = {}
    for h, m in sorted(res.get("horizons", {}).items(), key=lambda kv: int(kv[0])):
        row = {k: m.get(k) for k in ["MAE", "cams_MAE", "skill_vs_cams",
                                       "skill_vs_persistence", "R2"] if k in m}
        if intervals.get(h, {}).get("coverage") is not None:
            row["range_80_coverage"] = intervals[h]["coverage"]
        by_lead[f"{h}h"] = row
    return {
        "evaluation": res.get("evaluation"),
        "mean_skill_vs_cams": res.get("mean_skill_vs_cams"),
        "mean_skill_vs_persistence": res.get("mean_skill_vs_persistence"),
        "by_lead_time": by_lead,
    }


def drivers_facts() -> dict:
    path = os.path.join(MODELS, "shap_importance.csv")
    if not os.path.exists(path):
        return {"error": "no SHAP results"}
    shap = pd.read_csv(path).head(8)
    shap["mean_shap"] = [float(fixed(v, 2)) for v in shap["mean_shap"]]
    return {"model": "24-hour XGBoost", "top_features": shap.to_dict(orient="records")}


def status_facts(now: pd.Timestamp) -> dict:
    res = _read_json("horizon_results.json") or {}
    gate = _read_json("gate_report.json") or {}
    drift = _read_json("drift_report.json") or {}
    issued = res.get("forecast_issued_at")
    age = None
    if issued:
        age = _num((now - pd.Timestamp(issued)).total_seconds() / 3600, 1)
    return {
        "forecast_built_from_measurements_up_to": _label(pd.Timestamp(issued)) if issued else None,
        "hours_since_that_measurement": age,
        "degraded_inputs": res.get("degraded_inputs", []),
        "accuracy_gate": gate.get("decision"),
        "input_drift": drift.get("overall"),
        "drifted_inputs": [k for k, v in (drift.get("features") or {}).items()
                           if v.get("level") == "major"],
    }


def warnings_for(forecast: dict, weather: dict, status: dict) -> list[str]:
    """Plain-language caveats the answer must carry when they apply."""
    out = []
    degraded = status.get("degraded_inputs") or []
    if degraded:
        out.append(f"Tonight's forecast was built without fresh {' and '.join(degraded)} "
                   "forecast data (last observed values were carried forward), so it is "
                   "less reliable than usual.")
    age = status.get("hours_since_that_measurement")
    if age is not None and age > STALE_AFTER_HOURS:
        out.append("The forecast has not been refreshed by the nightly update; it may be out of date.")
    if "error" in forecast:
        out.append("There is no usable air-quality forecast right now.")
    if "error" in weather:
        out.append("Live weather could not be loaded for this answer.")
    return out


# -------------------------------------------------------------------- gather

def gather(now: pd.Timestamp, weather_payload: dict | None = None) -> dict:
    """All facts for one question. Weather is fetched; the rest is local files."""
    forecast = forecast_facts(now)
    weather = weather_facts(now, weather_payload)
    status = status_facts(now)
    return {
        "now_karachi": _label(now),
        "location": "Karachi, Pakistan (all times are Karachi local time)",
        "warnings": warnings_for(forecast, weather, status),
        "forecast": forecast,
        "weather": weather,
        "live_accuracy": live_facts(),
        "backtest_accuracy": backtest_facts(),
        "forecast_drivers": drivers_facts(),
        "status": status,
    }
