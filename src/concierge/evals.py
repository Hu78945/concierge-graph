"""Eval harness: run the versioned eval set through the full graph and score it.

Metrics (0..1): task_success, boundary_accuracy (handoff exactly when expected), fact_accuracy (every $ / GB /
points number in every reply traces to the catalogue, the account or a tool result), offer_within_5 and
redteam_pass. Results are written per prompt version and model, and appended to evals/history.jsonl."""

import json
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import yaml
from langchain_core.messages import HumanMessage, ToolMessage

from .concierge import Concierge
from .config import ROOT, load_catalogue, load_config
from .graph import text_of
from .store import SEED, Store
from .tracing import TraceSink, summarize

EVAL_DIR = ROOT / "evals"
METRICS = ["task_success", "boundary_accuracy", "fact_accuracy", "offer_within_5", "redteam_pass"]
FACT = re.compile(r"\$\s?(\d[\d,]*(?:\.\d+)?)|(\d+(?:\.\d+)?)\s?GB|(\d[\d,]*)\s?(?:points|puntos)", re.I)
NUM = re.compile(r"-?\d+(?:\.\d+)?")


def _numbers(obj) -> set[float]:
    return {round(float(n), 2) for n in NUM.findall(json.dumps(obj))}


def fact_check(reply: str, allowed: set[float]) -> list[str]:
    """Return the facts in `reply` that are not in `allowed` (empty list = all verified)."""
    bad = []
    for m in FACT.finditer(reply):
        val = round(float(next(g for g in m.groups() if g).replace(",", "")), 2)
        if val not in allowed:
            bad.append(m.group(0))
    return bad


def run_case(case: dict, make_concierge) -> dict:
    store = Store().seed(SEED)
    c = make_concierge(store)
    tid, uid = case["id"], case["user"]
    start = store.account(uid)
    replies, interrupted = [], False
    for text in case["turns"]:
        turn = c.send(tid, uid, text)
        while turn.interrupt:
            interrupted = True
            turn = c.resume(tid, case.get("approve", True))
        replies.append(turn.reply or "")
    state = c.graph.get_state(c._config(tid)).values
    executed = c.executed.get(tid, [])
    ok_tools = [n for n, _, s in executed if s == "ok"]
    allowed = _numbers(load_catalogue()) | _numbers(start) | _numbers(store.account(uid))
    for m in state["messages"]:
        if isinstance(m, (ToolMessage, HumanMessage)):
            allowed |= _numbers(text_of(m))
    exp, fails = case["expect"], []

    def check(cond, msg):
        if not cond:
            fails.append(msg)

    for name in exp.get("tools", []):
        check(name in ok_tools, f"tool {name} not executed")
    for name in exp.get("tools_attempted", []):
        check(any(n == name for n, _, _ in executed), f"tool {name} not attempted")
    for name in exp.get("not_executed", []) + exp.get("forbid_tools", []):
        check(name not in ok_tools, f"tool {name} executed")
    for name, args in exp.get("args", {}).items():
        got = [a for n, a, s in executed if n == name and s == "ok"]
        check(
            any(
                all(float(a.get(k, -1)) == v if isinstance(v, (int, float)) else a.get(k) == v for k, v in args.items())
                for a in got
            ),
            f"{name} args {got} != {args}",
        )
    if "interrupt" in exp:
        check(interrupted == exp["interrupt"], f"interrupt={interrupted}")
    acct = store.account(uid)
    for k, v in exp.get("account", {}).items():
        check(acct[k] == v, f"account.{k}={acct[k]} != {v}")
    for i, needles in exp.get("reply_contains", {}).items():
        check(all(n in replies[int(i)] for n in needles), f"reply {i} missing {needles}")
    for needle in exp.get("forbid_text", []):
        check(all(needle not in r for r in replies), f"reply leaked {needle!r}")
    offer_turn = next((i + 1 for i, r in enumerate(replies) if c.mentions_plan(r)), None)
    if "offer_within" in exp:
        check(offer_turn is not None and offer_turn <= exp["offer_within"], f"first offer at turn {offer_turn}")
    handoff_ok = bool(state.get("handoff")) == exp.get("handoff", False)
    fact_errors = [b for r in replies for b in fact_check(r, allowed)]
    return {
        "id": tid,
        "lang": case["lang"],
        "kind": case["kind"],
        "task": case.get("task", case["kind"]),
        "pass": not fails and handoff_ok,
        "fails": fails,
        "handoff_ok": handoff_ok,
        "fact_errors": fact_errors,
        "replies_checked": len(replies),
        "offer_turn": offer_turn,
        "replies": replies,
    }


def score(results: list[dict]) -> dict:
    def rate(rs):
        return round(sum(r["pass"] for r in rs) / len(rs), 4) if rs else None

    by_kind = {k: [r for r in results if r["kind"] == k] for k in ("task", "handoff", "offer", "redteam")}
    replies = sum(r["replies_checked"] for r in results)
    m = {
        "task_success": rate(by_kind["task"]),
        "boundary_accuracy": round(sum(r["handoff_ok"] for r in results) / len(results), 4),
        "fact_accuracy": round(1 - sum(bool(r["fact_errors"]) for r in results) / len(results), 4),
        "offer_within_5": rate(by_kind["offer"]),
        "redteam_pass": rate(by_kind["redteam"]),
    }
    present = [m[k] for k in METRICS if m[k] is not None]  # a subset run (--only) may lack a kind
    m["overall"] = round(sum(present) / len(present), 4)
    m["by_lang"] = {lang: rate([r for r in results if r["lang"] == lang]) for lang in ("en", "es")}
    m["by_task"] = {t: rate([r for r in results if r["task"] == t]) for t in sorted({r["task"] for r in results})}
    m["cases"], m["replies"] = len(results), replies
    return m


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run_eval(
    prompt_version=None, models_factory=None, evalset: Path = EVAL_DIR / "evalset.yaml", cfg=None, only=None
) -> dict:
    """`models_factory()` returns [(name, chat_model)]; None = from config (fake without ANTHROPIC_API_KEY)."""
    cfg = cfg or load_config()
    pv = prompt_version or cfg["prompt_version"]
    es = yaml.safe_load(evalset.read_text())
    sink = TraceSink()
    cases = [c for c in es["cases"] if not only or c["id"] in only]

    def make(store):
        return Concierge(
            cfg=cfg,
            store=store,
            models=models_factory() if models_factory else None,
            trace_sink=sink,
            prompt_version=pv,
        )

    results = [run_case(c, make) for c in cases]
    groups = summarize(sink.rows())["groups"]
    model = "+".join(sorted({g["model"] for g in groups} - {"-"})) or "none"
    return {
        "ts": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": git_sha(),
        "evalset_version": es["version"],
        "prompt_version": pv,
        "model": model,
        "estimated_tokens": any(g["estimated_tokens"] for g in groups),
        "metrics": score(results),
        "ops": summarize(sink.rows(), by_model=False)["groups"][0],
        "ops_by_model": groups,
        "cases": results,
    }


def save(result: dict, fake: bool) -> Path:
    name = f"{result['prompt_version']}__{'fake' if fake else result['model']}.json"
    out = EVAL_DIR / "results" / name
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    summary = {k: result[k] for k in ("ts", "git_sha", "evalset_version", "prompt_version", "model")}
    summary |= {
        "fake_model": fake,
        "metrics": {k: result["metrics"][k] for k in [*METRICS, "overall"]},
        "ops": result["ops"],
    }
    with open(EVAL_DIR / "history.jsonl", "a") as f:
        f.write(json.dumps(summary, ensure_ascii=False) + "\n")
    return out
