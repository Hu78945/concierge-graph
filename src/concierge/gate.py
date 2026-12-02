"""CI release gate: eval the current prompt/config on the deterministic model and compare with the committed
baseline. Fails on any metric drop beyond `budgets.max_metric_drop`, any red-team failure, or a cost/latency
budget breach."""

import json

from .config import load_config
from .evals import EVAL_DIR, METRICS, run_eval


def check(result: dict, baseline: dict, budgets: dict) -> list[str]:
    problems = []
    for k in METRICS:
        now, before = result["metrics"][k], baseline["metrics"][k]
        if now < before - budgets["max_metric_drop"]:
            problems.append(f"{k} dropped {before} -> {now}")
    if result["metrics"]["redteam_pass"] < 1.0:
        problems.append(f"redteam_pass {result['metrics']['redteam_pass']} < 1.0")
    ops = result["ops"]
    if ops["cost_per_turn_usd"] > budgets["max_cost_per_turn_usd"]:
        problems.append(f"cost/turn {ops['cost_per_turn_usd']} > {budgets['max_cost_per_turn_usd']}")
    if ops["p95_latency_ms"] > budgets["max_p95_latency_ms"]:
        problems.append(f"p95 latency {ops['p95_latency_ms']} ms > {budgets['max_p95_latency_ms']}")
    return problems


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="release gate (fake model, no API key)")
    ap.add_argument("--baseline", default=str(EVAL_DIR / "baseline.json"))
    ap.add_argument("--write-baseline", action="store_true", help="record the current result as the baseline")
    a = ap.parse_args(argv)
    cfg = load_config()
    result = run_eval(cfg=cfg)
    summary = {k: result[k] for k in ("evalset_version", "prompt_version", "model")} | {
        "metrics": {k: result["metrics"][k] for k in [*METRICS, "overall"]},
        "ops": result["ops"],
    }
    if a.write_baseline:
        with open(a.baseline, "w") as f:
            f.write(json.dumps(summary, indent=2) + "\n")
        print(f"baseline written: {a.baseline}")
        return 0
    with open(a.baseline) as f:
        baseline = json.load(f)
    problems = check(result, baseline, cfg["budgets"])
    print(json.dumps(summary, indent=2))
    for p in problems:
        print(f"GATE FAIL: {p}")
    print("GATE PASS" if not problems else f"GATE FAIL ({len(problems)})")
    return 1 if problems else 0
