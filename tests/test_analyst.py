"""The analyst must be fast, must always answer, and must never pass on a number
the facts do not contain.

Runs with a scripted stand-in for the LLM and a fake HTTP layer: no API key, no
network.
"""

import json
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import analyst  # noqa: E402
import chat_facts  # noqa: E402
from analyst import GeminiLLM, LLMError, ask, fallback_answer, ungrounded_numbers  # noqa: E402
from run_analyst_evals import judge, load_cases, run as run_evals  # noqa: E402

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")


@pytest.fixture(autouse=True)
def frozen_now(monkeypatch, frozen_artefacts):
    """Pretend it is the hour the snapshot forecast starts."""
    start = chat_facts._forecast_frame()["timestamp"].min()
    monkeypatch.setattr(analyst, "_now", lambda: start)
    return start


def weather_payload(now):
    """An Open-Meteo reply shaped like the real one, covering the next 4 days."""
    times = pd.date_range(now.floor("D"), periods=96, freq="h")
    return {
        "current": {"time": f"{now:%Y-%m-%dT%H:00}", "temperature_2m": 24.6,
                    "apparent_temperature": 25.9, "relative_humidity_2m": 47,
                    "precipitation": 0, "weather_code": 1, "cloud_cover": 20,
                    "wind_speed_10m": 14.3, "wind_direction_10m": 315,
                    "surface_pressure": 1014.2},
        "hourly": {"time": [f"{t:%Y-%m-%dT%H:00}" for t in times],
                   "temperature_2m": [20 + (t.hour % 12) for t in times],
                   "precipitation_probability": [10] * 96, "precipitation": [0.0] * 96,
                   "weather_code": [1] * 96, "wind_speed_10m": [12 + t.hour % 5 for t in times]},
    }


@pytest.fixture
def facts(frozen_now):
    return chat_facts.gather(frozen_now, weather_payload=weather_payload(frozen_now))


class ScriptedLLM:
    """Returns canned answers in order and records what it was asked."""

    def __init__(self, answers):
        self.answers, self.prompts = list(answers), []

    def run(self, system, prompt, timeout):
        self.prompts.append((system, prompt, timeout))
        out = self.answers.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


# ----------------------------------------------------------------- the facts

def test_facts_cover_air_weather_accuracy_and_status(facts):
    assert {"forecast", "weather", "live_accuracy", "backtest_accuracy",
            "forecast_drivers", "status", "warnings"} <= set(facts)
    assert len(facts["forecast"]["hours"]) == 72
    assert facts["weather"]["current"]["wind_from"] == "north-west"
    assert facts["weather"]["current"]["conditions"] == "mainly clear"


def test_facts_are_compact_enough_for_one_fast_call(facts):
    # about 4 characters per token: keep the whole prompt well under 6k tokens
    assert len(json.dumps(facts, separators=(",", ":"))) < 24000


def test_forecast_peak_is_at_least_the_mean(facts):
    f = facts["forecast"]
    assert f["peak"]["pm2_5"] >= f["mean_pm2_5"] >= f["lowest"]["pm2_5"]


def test_parts_of_day_partition_the_hours(facts):
    parts = facts["forecast"]["parts_of_day"]
    assert sum(p["hours_covered"] for p in parts) == 72
    assert all(p["when"].split()[-1] in {"night", "morning", "afternoon", "evening"} for p in parts)


def test_part_means_match_the_hours(facts, frozen_now):
    fc = chat_facts._forecast_frame()
    first = facts["forecast"]["parts_of_day"][0]
    day, name = " ".join(first["when"].split()[:3]), first["when"].split()[-1]
    sel = fc[(fc["timestamp"].dt.strftime("%a %d %b") == day)
             & (fc["timestamp"].dt.hour.map(chat_facts._part_of) == name)]
    assert first["mean_pm2_5"] == round(sel["pm2_5_predicted"].mean(), 1)


def test_hours_that_have_passed_are_skipped(monkeypatch, frozen_now):
    later = frozen_now + pd.Timedelta(hours=10)
    out = chat_facts.forecast_facts(later)
    assert len(out["hours"]) == 62 and out["now_karachi"] == f"{later:%a %d %b %H:00}"


def test_expired_forecast_says_so_and_warns(frozen_now):
    far = frozen_now + pd.Timedelta(days=5)
    facts = chat_facts.gather(far, weather_payload=weather_payload(far))
    assert "error" in facts["forecast"]
    assert any("no usable air-quality forecast" in w for w in facts["warnings"])


def test_a_flat_cams_column_is_not_shown_as_a_cams_forecast(facts):
    assert not any("CAMS" in h for h in facts["forecast"]["hours"]) or \
        chat_facts._forecast_frame()["cams_pm2_5"].nunique() > 1


def test_degraded_inputs_become_a_warning(monkeypatch, frozen_now):
    real = chat_facts._read_json

    def degraded(name):
        out = real(name)
        if name == "horizon_results.json":
            out = {**out, "degraded_inputs": ["weather", "CAMS"]}
        return out

    monkeypatch.setattr(chat_facts, "_read_json", degraded)
    facts = chat_facts.gather(frozen_now, weather_payload=weather_payload(frozen_now))
    assert any("without fresh weather and CAMS" in w for w in facts["warnings"])


def test_weather_failure_is_reported_not_raised(frozen_now):
    assert "error" in chat_facts.weather_facts(frozen_now, payload={"oops": 1})


def test_weather_fetch_uses_a_short_timeout_and_survives_errors(monkeypatch, frozen_now):
    import requests

    seen = {}

    def boom(url, params=None, timeout=None):
        seen["timeout"] = timeout
        raise requests.Timeout("slow")

    monkeypatch.setattr(requests, "get", boom)
    assert "error" in chat_facts.weather_facts(frozen_now)
    assert seen["timeout"] <= 5


def test_backtest_facts_return_every_lead_time():
    assert {"1h", "24h", "72h"} <= set(chat_facts.backtest_facts()["by_lead_time"])


# --------------------------------------------------------------- the verifier

with open(os.path.join(FIXTURES, "verifier_cases.json"), encoding="utf-8") as _f:
    CASES = json.load(_f)


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_verifier_shared_cases(case):
    """The same file is run against the website's JavaScript verifier."""
    assert sorted(ungrounded_numbers(case["answer"], [case["facts"]])) == sorted(case["bad"])


def test_every_answer_to_a_real_forecast_hour_is_grounded(facts):
    for row in facts["forecast"]["hours"][:72:7]:
        assert ungrounded_numbers(f"At {row}.", [facts]) == []


def test_verifier_stress_test():
    import verifier_benchmark

    r = verifier_benchmark.run(n=200)
    assert r["correct_answers_wrongly_blocked"] == 0
    assert r["catch_rate"] >= 0.75


# ------------------------------------------------------------------- answering

def good_answer(facts):
    p = facts["forecast"]["peak"]
    return (f"The highest is {p['pm2_5']} µg/m³ at {p['time']}, AQI {p['aqi']} "
            f"({p['category']}).")


def test_a_grounded_answer_passes_first_time_with_one_call(facts):
    llm = ScriptedLLM([good_answer(facts)])
    a = ask("when is it worst?", llm=llm, facts=facts)
    assert a.grounded and a.source == "llm" and a.attempts == 1 and len(llm.prompts) == 1


def test_the_facts_and_the_question_are_in_the_single_prompt(facts):
    llm = ScriptedLLM([good_answer(facts)])
    ask("when is it worst?", llm=llm, facts=facts)
    system, prompt, _ = llm.prompts[0]
    assert "FACTS:" in prompt and "QUESTION:\nwhen is it worst?" in prompt
    assert facts["forecast"]["peak"]["time"] in prompt
    assert "from FACTS only" in system


def test_an_invented_number_triggers_one_regeneration(facts):
    llm = ScriptedLLM(["PM2.5 will reach 187.3 tomorrow.", good_answer(facts)])
    a = ask("how bad tomorrow?", llm=llm, facts=facts)
    assert a.attempts == 2 and a.grounded and a.source == "llm"
    assert a.first_draft_ungrounded == ["187.3"] and "187.3" not in a.text
    assert "187.3" in llm.prompts[1][1]          # the retry says what was wrong


def test_persistent_invention_falls_back_to_the_data(facts):
    llm = ScriptedLLM(["It will be 187.3.", "Definitely 187.3."])
    a = ask("how bad tomorrow?", llm=llm, facts=facts)
    assert a.source == "facts" and a.grounded and "187.3" not in a.text
    assert ungrounded_numbers(a.text, [facts]) == []


def test_an_invented_date_is_caught(facts):
    llm = ScriptedLLM(["Worst on Fri 12 Feb.", good_answer(facts)])
    a = ask("when?", llm=llm, facts=facts)
    assert a.first_draft_ungrounded == ["12 Feb"] and a.source == "llm"


def test_giving_up_is_retried_once(facts):
    llm = ScriptedLLM(["Sorry, the system has a technical issue.", good_answer(facts)])
    a = ask("worst?", llm=llm, facts=facts)
    assert a.source == "llm" and a.attempts == 2 and "Nothing is missing" in llm.prompts[1][1]


def test_giving_up_twice_falls_back_to_the_data(facts):
    llm = ScriptedLLM(["technical issue", ""])
    a = ask("worst?", llm=llm, facts=facts)
    assert a.source == "facts" and "technical" not in a.text.lower()


def test_an_llm_failure_still_answers_from_the_data(facts):
    a = ask("worst?", llm=ScriptedLLM([LLMError("down")]), facts=facts)
    assert a.source == "facts" and a.grounded
    assert str(facts["forecast"]["peak"]["pm2_5"]) in a.text


def test_no_api_key_still_answers_from_the_data(monkeypatch, facts):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    a = ask("worst?", facts=facts)
    assert a.source == "facts" and a.attempts == 0


def test_an_empty_question_gets_the_data_not_a_model_call(facts):
    llm = ScriptedLLM([])
    a = ask("   \n\t ", llm=llm, facts=facts)
    assert a.source == "facts" and llm.prompts == []


def test_the_retry_budget_is_respected(facts):
    llm = ScriptedLLM(["It will be 187.3."])
    a = ask("worst?", llm=llm, facts=facts, budget_s=3)   # under 4 s left: no second try
    assert a.source == "facts" and len(llm.prompts) == 1


def test_the_model_is_never_given_more_time_than_is_left(facts):
    llm = ScriptedLLM([good_answer(facts)])
    ask("worst?", llm=llm, facts=facts, budget_s=20)
    assert llm.prompts[0][2] <= 20


def test_questions_are_cleaned_and_capped():
    assert analyst.clean_question("  hi\x00 there\n\n now ") == "hi there now"
    assert len(analyst.clean_question("x" * 5000)) == analyst.MAX_QUESTION_CHARS
    assert analyst.clean_question(None) == ""


def test_the_plain_answer_is_always_grounded_at_any_hour(monkeypatch, frozen_now):
    for hours in (0, 5, 23, 40, 70):
        now = frozen_now + pd.Timedelta(hours=hours)
        f = chat_facts.gather(now, weather_payload=weather_payload(now))
        text = fallback_answer(f)
        assert ungrounded_numbers(text, [f]) == [], (hours, text)
        assert "PM2.5" in text and "Weather in Karachi" in text


def test_the_plain_answer_without_weather_or_forecast(frozen_now):
    f = chat_facts.gather(frozen_now + pd.Timedelta(days=9), weather_payload={"x": 1})
    text = fallback_answer(f)
    assert "expired" in text and f["warnings"][0] in text
    assert ungrounded_numbers(text, [f]) == []


# -------------------------------------------------------------------- Gemini

class Resp:
    def __init__(self, status=200, body=None):
        self.status_code, self._body = status, body

    def json(self):
        if isinstance(self._body, Exception):
            raise self._body
        return self._body


def reply(text="ok", finish="STOP", parts=None):
    return {"candidates": [{"finishReason": finish,
                            "content": {"parts": parts or [{"text": text}]}}]}


def gemini(responses, models=("m1", "m2")):
    calls = []
    queue = list(responses)

    def post(url, headers=None, json=None, timeout=None):
        calls.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        out = queue.pop(0)
        if isinstance(out, Exception):
            raise out
        return out

    return GeminiLLM(api_key="k", models=list(models), post=post), calls


def test_gemini_request_shape():
    llm, calls = gemini([Resp(200, reply("hello"))])
    assert llm.run("SYS", "PROMPT") == "hello"
    c = calls[0]
    assert c["url"].endswith("/models/m1:generateContent")
    assert c["headers"]["x-goog-api-key"] == "k"
    assert c["json"]["system_instruction"]["parts"][0]["text"] == "SYS"
    assert c["json"]["contents"][0]["parts"][0]["text"] == "PROMPT"
    assert c["json"]["generationConfig"]["temperature"] <= 0.2
    assert c["timeout"] <= analyst.CALL_TIMEOUT_S


def test_a_rate_limit_moves_to_the_second_model_without_waiting(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: pytest.fail("must not sleep"))
    llm, calls = gemini([Resp(429, {}), Resp(200, reply("second"))])
    assert llm.run("s", "p") == "second" and calls[1]["url"].endswith("m2:generateContent")


def test_a_timeout_moves_to_the_second_model():
    import requests

    llm, calls = gemini([requests.Timeout("slow"), Resp(200, reply("second"))])
    assert llm.run("s", "p") == "second" and len(calls) == 2


def test_both_models_failing_raises_so_the_caller_can_answer_from_data():
    llm, _ = gemini([Resp(503, {}), Resp(500, {})])
    with pytest.raises(LLMError):
        llm.run("s", "p")


def test_a_bad_key_stops_immediately():
    llm, calls = gemini([Resp(400, {})])
    with pytest.raises(LLMError):
        llm.run("s", "p")
    assert len(calls) == 1


def test_truncated_or_blocked_or_empty_replies_are_not_used():
    llm, _ = gemini([Resp(200, reply("cut off", finish="MAX_TOKENS")),
                     Resp(200, reply("   "))])
    with pytest.raises(LLMError):
        llm.run("s", "p")
    blocked, _ = gemini([Resp(200, {"promptFeedback": {"blockReason": "SAFETY"}})])
    with pytest.raises(LLMError):
        blocked.run("s", "p")


def test_reasoning_parts_are_not_part_of_the_answer():
    parts = [{"text": "thinking...", "thought": True}, {"text": "The answer."}]
    llm, _ = gemini([Resp(200, reply(parts=parts))])
    assert llm.run("s", "p") == "The answer."


def test_an_unreadable_reply_moves_on():
    llm, _ = gemini([Resp(200, ValueError("bad json")), Resp(200, reply("fine"))])
    assert llm.run("s", "p") == "fine"


def test_the_total_budget_stops_further_attempts():
    import requests

    llm, calls = gemini([requests.Timeout("slow"), Resp(200, reply("never"))])
    with pytest.raises(LLMError):
        llm.run("s", "p", budget_s=1.0)          # under the 1.5 s minimum: no call at all
    assert calls == []


# ---------------------------------------------------------------------- evals

def test_eval_set_is_well_formed():
    cases = load_cases()
    sections = set(analyst.SECTIONS.values())
    assert len(cases) >= 30
    assert len({c["id"] for c in cases}) == len(cases)
    for c in cases:
        assert set(c.get("expect_from", [])) <= sections
        assert c.get("expect_from") or c.get("expect_any")
    assert {"weather_now", "rain_tomorrow"} <= {c["id"] for c in cases}


def test_out_of_scope_is_judged_on_the_decline():
    case = {"id": "x", "question": "next month?", "expect_from": [],
            "expect_any": ["only", "72"]}
    a = analyst.Answer(text="I only forecast the next 72 hours.")
    assert judge(case, a)["right_facts"]


def test_an_answer_with_the_right_numbers_is_judged_right(facts):
    case = {"id": "w", "question": "weather?", "expect_from": ["weather"]}
    ok = analyst.Answer(text="It is 24.6 °C.", facts=facts)
    wrong = analyst.Answer(text="It is 31.2 °C.", facts=facts)
    assert judge(case, ok)["right_facts"] and not judge(case, wrong)["right_facts"]


def test_the_eval_runs_end_to_end_with_a_stand_in(facts):
    class Echo:
        def run(self, system, prompt, timeout):
            return good_answer(facts)

    out = run_evals(llm=Echo(), cases=load_cases()[:3], delay=0, facts=facts)
    t = out["totals"]
    assert t["n"] == 3 and t["grounded_rate"] == 1.0 and t["answered_by_llm_rate"] == 1.0
    assert t["invented_numbers_shown_to_user"] == 0 and "p90_latency_s" in t


def test_parts_of_day_are_in_time_order(facts, frozen_now):
    order = {"night": 0, "morning": 1, "afternoon": 2, "evening": 3}
    for section in (facts["forecast"]["parts_of_day"], facts["weather"]["parts_of_day"]):
        keys = []
        for p in section:
            # Labels carry no year. A month before the current one is next year.
            day, month = p["when"].split()[1:3]
            month = pd.Timestamp(f"1 {month} 2000").month
            year = frozen_now.year + (month < frozen_now.month)
            keys.append((pd.Timestamp(year, month, int(day)), order[p["when"].split()[-1]]))
        assert keys == sorted(keys)


def test_fixed_rounding_matches_the_shared_cases():
    import json, os
    from chat_facts import fixed
    path = os.path.join(os.path.dirname(__file__), "fixtures", "rounding_cases.json")
    for x, nd, want in json.load(open(path)):
        assert fixed(x, nd) == want, (x, nd)
    # a sum that differs only by floating-point noise rounds the same way
    assert fixed(sum([0.1] * 3) * 10 / 3, 1) == fixed(1.0, 1)
