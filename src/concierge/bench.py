"""Model routing benchmark: run the eval set on each model (no fallback), compare accuracy, latency and cost per
turn per task, and pick the cheapest model per task whose accuracy is within `tolerance` of the best."""

import json
import os

from .config import ROOT, load_config
from .evals import run_eval


def pick(per_model: dict[str, dict], tolerance: float = 0.0) -> dict[str, dict]:
    """per_model[model] = {"by_task": {task: acc}, "cost_per_turn_usd": x, "p95_latency_ms": y}."""
    tasks = sorted({t for m in per_model.values() for t in m["by_task"]})
    choice = {}
    for task in tasks:
        best = max(m["by_task"].get(task) or 0 for m in per_model.values())
        ok = [
            (m["cost_per_turn_usd"], m["p95_latency_ms"], name)
            for name, m in per_model.items()
            if (m["by_task"].get(task) or 0) >= best - tolerance
        ]
        cost, _, name = min(ok)
        choice[task] = {"model": name, "accuracy": per_model[name]["by_task"].get(task), "best_accuracy": best}
    return choice


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="benchmark models on the eval set (needs ANTHROPIC_API_KEY)")
    ap.add_argument("--models", default="claude-haiku-5-5,claude-sonnet-5-5")
    ap.add_argument("--tolerance", type=float, default=0.0)
    ap.add_argument("--only", help="comma-separated case ids, to keep spend down")
    a = ap.parse_args(argv)
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY is not set: the benchmark needs real model calls.")
        return 2
    from langchain_anthropic import ChatAnthropic

    cfg = load_config()
    m = cfg["models"]
    per_model, runs = {}, {}
    for name in a.models.split(","):

        def factory(name=name):
            return [
                (name, ChatAnthropic(model=name, max_tokens=m["max_tokens"], timeout=m["timeout_s"], max_retries=0))
            ]

        r = run_eval(models_factory=factory, cfg=cfg, only=a.only.split(",") if a.only else None)
        runs[name] = r
        per_model[name] = {
            "by_task": r["metrics"]["by_task"],
            "overall": r["metrics"]["overall"],
            **{
                k: r["ops"][k]
                for k in ("cost_per_turn_usd", "p50_latency_ms", "p95_latency_ms", "cache_read_share", "turns")
            },
        }
    out = {
        "models": per_model,
        "pick": pick(per_model, a.tolerance),
        "metrics": {n: r["metrics"] for n, r in runs.items()},
    }
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "bench.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"models": per_model, "pick": out["pick"]}, indent=2))
    return 0
