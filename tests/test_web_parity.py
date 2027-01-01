"""The website's JavaScript must build the same facts, the same plain answer and
the same verdicts as the Python analyst. Skipped where Node is not installed."""

import json
import os
import random
import shutil
import subprocess
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import analyst  # noqa: E402
import chat_facts  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
WEB = os.path.join(ROOT, "web")
NODE = shutil.which("node")
# the same frozen files conftest.py gives the Python side
SNAPSHOT = os.path.join(ROOT, "tests", "fixtures", "snapshot")

pytestmark = pytest.mark.skipif(not NODE or not os.path.isdir(WEB), reason="needs Node and web/")


def run_node(script, *args, stdin=None):
    out = subprocess.run([NODE, os.path.join(WEB, script), *args], input=stdin,
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    return out.stdout


def weather(now):
    times = pd.date_range(now.floor("D"), periods=96, freq="h")
    return {
        "current": {"time": f"{now:%Y-%m-%dT%H:00}", "temperature_2m": 24.6,
                    "apparent_temperature": 25.9, "relative_humidity_2m": 47,
                    "precipitation": 0, "weather_code": 1, "cloud_cover": 20,
                    "wind_speed_10m": 14.3, "wind_direction_10m": 315,
                    "surface_pressure": 1014.2},
        "hourly": {"time": [f"{t:%Y-%m-%dT%H:00}" for t in times],
                   "temperature_2m": [20 + (t.hour % 12) + 0.3 * (t.day % 3) for t in times],
                   "precipitation_probability": [(t.hour * 7) % 60 for t in times],
                   "precipitation": [0.2 if t.hour == 15 else 0.0 for t in times],
                   "weather_code": [[0, 1, 2, 3, 61][t.hour % 5] for t in times],
                   "wind_speed_10m": [12 + (t.hour % 5) * 1.5 for t in times]},
    }


def same(a, b, path="facts"):
    """Deep equality with a tolerance for floats."""
    if isinstance(a, dict):
        assert isinstance(b, dict) and set(a) == set(b), (path, set(a) ^ set(b))
        for k in a:
            same(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list):
        assert isinstance(b, list) and len(a) == len(b), (path, len(a), len(b))
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{path}[{i}]")
    elif isinstance(a, (int, float)) and not isinstance(a, bool) and isinstance(b, (int, float)):
        assert abs(a - b) < 1e-6, (path, a, b)
    else:
        assert a == b, (path, a, b)


@pytest.mark.parametrize("hours", [0, 7, 30, 71, 80])
def test_js_and_python_build_the_same_facts(tmp_path, hours):
    first = chat_facts._forecast_frame()["timestamp"].min()
    now = first + pd.Timedelta(hours=hours)
    payload = weather(now)
    path = tmp_path / "weather.json"
    path.write_text(json.dumps(payload))

    py = chat_facts.gather(now, weather_payload=payload)
    js = json.loads(run_node("tests/dump_facts.mjs", SNAPSHOT, f"{now:%Y-%m-%d %H:%M}", str(path)))
    same(json.loads(json.dumps(py, default=str)), js)


def test_js_and_python_agree_when_weather_is_down(tmp_path):
    now = chat_facts._forecast_frame()["timestamp"].min()
    py = chat_facts.gather(now, weather_payload={"oops": 1})
    js = json.loads(run_node("tests/dump_facts.mjs", SNAPSHOT, f"{now:%Y-%m-%d %H:%M}", "-"))
    same(json.loads(json.dumps(py, default=str)), js)


def test_js_and_python_write_the_same_plain_answer(tmp_path):
    now = chat_facts._forecast_frame()["timestamp"].min() + pd.Timedelta(hours=5)
    facts = chat_facts.gather(now, weather_payload=weather(now))
    script = (
        "import {fallbackAnswer} from './netlify/functions/lib/fallback.mjs';"
        "let s='';for await (const c of process.stdin) s+=c;"
        "process.stdout.write(fallbackAnswer(JSON.parse(s)));")
    p = tmp_path / "f.mjs"
    p.write_text(script)
    shutil.copy(p, os.path.join(WEB, "_tmp_fallback.mjs"))
    try:
        out = run_node("_tmp_fallback.mjs", stdin=json.dumps(facts, default=str))
    finally:
        os.remove(os.path.join(WEB, "_tmp_fallback.mjs"))
    assert out == analyst.fallback_answer(json.loads(json.dumps(facts, default=str)))


def test_the_system_prompt_is_identical_in_both():
    with open(os.path.join(WEB, "netlify", "functions", "lib", "prompt.mjs"), encoding="utf-8") as f:
        js = f.read().split("`")[1]
    assert js == analyst.SYSTEM_PROMPT


def test_js_and_python_verifiers_agree_on_random_answers(tmp_path):
    """Beyond the shared fixture: thousands of generated answers against real facts."""
    first = chat_facts._forecast_frame()["timestamp"].min()
    facts = chat_facts.gather(first, weather_payload=weather(first))
    facts = json.loads(json.dumps(facts, default=str))
    rng = random.Random(11)
    values = sorted({round(v, 1) for v in analyst.numbers_in(facts) if 0 < abs(v) < 5000})
    dates = ["29 Nov", "30 Nov", "1 Dec", "2 Dec", "Dec 1", "Nov 30", "3 Dec", "12 Feb", "5th Dec"]
    times = ["00:00", "07:00", "7:00", "19:00", "23:59", "12:30", "02:00", "24:00"]
    words = ["PM2.5", "AQI", "about", "µg/m³", "tonight", "از", "ہوا", "—", "May", "Sep", "Mar"]
    answers = []
    for _ in range(1500):
        parts = []
        for _ in range(rng.randint(1, 6)):
            kind = rng.random()
            if kind < 0.4:
                v = rng.choice(values)
                v = v * rng.choice([1, 1, 1.02, 0.97, 1.3])
                parts.append(rng.choice([f"{v:.1f}", f"{v:.0f}", f"{v:g}", f"{v / 100:.3f}%"]))
            elif kind < 0.55:
                parts.append(rng.choice(dates))
            elif kind < 0.7:
                parts.append(rng.choice(times))
            else:
                parts.append(rng.choice(words))
        answers.append(rng.choice(["", "Mon ", "On "]) + " ".join(parts) + rng.choice(["", ".", " %"]))
    script = (
        "import {ungroundedNumbers} from './netlify/functions/lib/verify.mjs';"
        "let s='';for await (const c of process.stdin) s+=c;"
        "const {facts,answers}=JSON.parse(s);"
        "process.stdout.write(JSON.stringify(answers.map(a=>ungroundedNumbers(a,[facts]))));")
    tmp = os.path.join(WEB, "_tmp_verify.mjs")
    with open(tmp, "w") as f:
        f.write(script)
    try:
        out = run_node("_tmp_verify.mjs", stdin=json.dumps({"facts": facts, "answers": answers}))
    finally:
        os.remove(tmp)
    js = json.loads(out)
    mismatches = [(a, analyst.ungrounded_numbers(a, [facts]), j) for a, j in zip(answers, js)
                  if sorted(analyst.ungrounded_numbers(a, [facts])) != sorted(j)]
    assert not mismatches, mismatches[:5]
