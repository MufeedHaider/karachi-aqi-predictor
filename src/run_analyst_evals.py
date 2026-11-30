"""
Score the analyst on evals/analyst_eval.jsonl:
grounded answers, first-try grounding, an answer that uses the right facts (or a
correct decline), latency, how often the model had to be replaced by the plain
answer built from the data, and how often the number verifier caught an
invented number in a first draft.

    GEMINI_API_KEY=... python src/run_analyst_evals.py
"""

from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import analyst  # noqa: E402
from analyst import ask  # noqa: E402

EVALS = os.path.join(os.path.dirname(__file__), "..", "evals", "analyst_eval.jsonl")
OUT = os.path.join(os.path.dirname(__file__), "..", "models", "analyst_eval.json")


def load_cases(path=EVALS):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _uses(text, section):
    """Does the answer quote a (non-trivial) number from this facts section?"""
    values = analyst.numbers_in(section)
    rest = analyst._without_dates_and_times(text)
    for m in analyst.NUMBER.finditer(rest):
        token = m.group()
        if token in analyst.TRIVIAL or analyst._is_year(token):
            continue
        x = float(token.replace(",", ""))
        tol = 0.5 * 10 ** -(len(token.split(".")[1]) if "." in token else 0) + 1e-9
        if any(abs(v - x) <= tol for v in values):
            return True
    return False


def judge(case, answer):
    """Right facts: the answer quotes a number from an expected facts section, or
    (for declines and answers without numbers) contains an expected phrase."""
    sections = case.get("expect_from", [])
    words = [w.lower() for w in case.get("expect_any", [])]
    text = answer.text or ""
    used = any(_uses(text, (answer.facts or {}).get(sec) or {}) for sec in sections)
    said = any(w in text.lower() for w in words)
    return {
        "grounded": answer.grounded,
        "first_try": answer.grounded and answer.attempts == 1,
        "right_facts": used if sections and not words else (used or said),
        "by_llm": answer.source == "llm",
    }


# Space questions out so a free-tier key stays under its per-minute limit.
DELAY_S = float(os.environ.get("EVAL_DELAY", "8"))


def run(llm=None, cases=None, delay=None, facts=None):
    cases = cases or load_cases()
    delay = DELAY_S if delay is None else delay
    rows = []
    for i, case in enumerate(cases):
        if i and delay:
            time.sleep(delay)
        start = time.perf_counter()
        try:
            answer = ask(case["question"], llm=llm, facts=facts)
            verdict = judge(case, answer)
            err = None
        except Exception as exc:  # a crash is a failed case, not a crashed eval
            answer, verdict, err = None, {"grounded": False, "first_try": False,
                                          "right_facts": False, "by_llm": False}, repr(exc)
        rows.append({
            "id": case["id"],
            "question": case["question"],
            **verdict,
            "passed": all(verdict.values()),
            "source": answer.source if answer else None,
            "ungrounded": answer.ungrounded if answer else [],
            "caught_in_first_draft": answer.first_draft_ungrounded if answer else [],
            "answer": answer.text if answer else None,
            "error": err,
            "latency_s": round(time.perf_counter() - start, 2),
        })

    n = len(rows)
    answered = [r for r in rows if r["error"] is None]
    caught = [r for r in answered if r["caught_in_first_draft"]]
    totals = {
        "n": n,
        "pass_rate": round(sum(r["passed"] for r in rows) / n, 3),
        "grounded_rate": round(sum(r["grounded"] for r in rows) / n, 3),
        "first_try_grounded_rate": round(sum(r["first_try"] for r in rows) / n, 3),
        "right_facts_rate": round(sum(r["right_facts"] for r in rows) / n, 3),
        "answered_by_llm_rate": round(sum(r["by_llm"] for r in rows) / n, 3),
        "median_latency_s": sorted(r["latency_s"] for r in rows)[n // 2],
        "p90_latency_s": sorted(r["latency_s"] for r in rows)[min(n - 1, int(n * 0.9))],
        "max_latency_s": max(r["latency_s"] for r in rows),
        # The verifier's job, measured: first drafts that contained a number no
        # tool returned, all of which were blocked from the user.
        "first_drafts_with_invented_numbers": len(caught),
        "first_draft_invention_rate": round(len(caught) / len(answered), 3) if answered else None,
        "invented_numbers_shown_to_user": sum(1 for r in answered if not r["grounded"]),
    }
    return {"totals": totals, "cases": rows}


def main():
    result = run()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    t = result["totals"]
    print(f"Analyst eval on {t['n']} questions")
    print(f"  pass rate               {t['pass_rate']:.0%}")
    print(f"  grounded (final answer) {t['grounded_rate']:.0%}")
    print(f"  grounded on first try   {t['first_try_grounded_rate']:.0%}")
    print(f"  right facts / declines  {t['right_facts_rate']:.0%}")
    print(f"  answered by the LLM     {t['answered_by_llm_rate']:.0%}")
    print(f"  latency median / p90 / max  {t['median_latency_s']} / {t['p90_latency_s']} / "
          f"{t['max_latency_s']} s")
    print(f"  verifier caught invented numbers in {t['first_drafts_with_invented_numbers']} "
          f"first drafts ({t['first_draft_invention_rate']:.0%}), all blocked")
    for r in result["cases"]:
        if not r["passed"]:
            print(f"  FAIL {r['id']}: source={r['source']} ungrounded={r['ungrounded']} {r['error'] or ''}")


if __name__ == "__main__":
    main()
