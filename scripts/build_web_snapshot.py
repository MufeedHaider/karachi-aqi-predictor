"""Rebuild web/data/snapshot.json: the fallback copy the website shows if
GitHub is unreachable. Run from anywhere:  python scripts/build_web_snapshot.py"""
import datetime
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = [
    "data/forecast_72hr.csv", "data/ground_history.csv", "data/recent_history.csv",
    "models/live_daily.csv", "models/live_results.json", "models/horizon_results.json",
    "models/shap_importance.csv", "models/gate_report.json", "models/drift_report.json",
    "models/registry.jsonl",
]

files = {}
for p in FILES:
    t = (ROOT / p).read_text(encoding="utf-8")
    if p == "data/ground_history.csv":  # last 30 days only
        lines = t.strip().split("\n")
        t = "\n".join([lines[0]] + lines[-24 * 30:]) + "\n"
    if p == "models/drift_report.json":
        d = json.loads(t)
        for v in d.get("features", {}).values():
            v.pop("hist", None)
        t = json.dumps(d)
    files[p] = t

out = {"built_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "files": files}
target = ROOT / "web" / "data" / "snapshot.json"
target.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
print("snapshot", round(target.stat().st_size / 1024), "KB")
