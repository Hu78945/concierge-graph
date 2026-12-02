"""Per-turn trace records in SQLite, plus the latency/cost report over them."""

import json
import sqlite3
import statistics

COLUMNS = [
    "ts",
    "thread_id",
    "user_hash",
    "turn",
    "prompt_version",
    "catalogue_version",
    "model",
    "llm_calls",
    "fallback_used",
    "retries",
    "input_tokens",
    "output_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
    "tool_cache_hits",
    "latency_ms",
    "cost_usd",
    "estimated_tokens",
    "outcome",
]


class TraceSink:
    def __init__(self, path: str = ":memory:"):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute(f"create table if not exists traces({', '.join(COLUMNS)})")

    def write(self, row: dict) -> None:
        self.db.execute(f"insert into traces values({','.join('?' * len(COLUMNS))})", [row[c] for c in COLUMNS])
        self.db.commit()

    def rows(self) -> list[dict]:
        cur = self.db.execute(f"select {', '.join(COLUMNS)} from traces")
        return [dict(zip(COLUMNS, r, strict=True)) for r in cur]


def pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[p - 1]


def summarize(rows: list[dict], by_model: bool = True) -> dict:
    """Group by prompt version (+ model): turns, p50/p95 latency, mean cost per turn, token and cache totals.
    Turns answered without a model call (refusals, kill switch) have model "-"."""
    groups: dict[tuple, list] = {}
    for r in rows:
        groups.setdefault((r["prompt_version"], (r["model"] or "-") if by_model else "all"), []).append(r)
    out = []
    for (pv, model), rs in sorted(groups.items()):
        lat = [r["latency_ms"] for r in rs]
        inp = sum(r["input_tokens"] for r in rs)
        out.append(
            {
                "prompt_version": pv,
                "model": model,
                "turns": len(rs),
                "p50_latency_ms": round(pct(lat, 50), 1),
                "p95_latency_ms": round(pct(lat, 95), 1),
                "cost_per_turn_usd": round(sum(r["cost_usd"] for r in rs) / len(rs), 6),
                "input_tokens": inp,
                "output_tokens": sum(r["output_tokens"] for r in rs),
                "cache_read_share": round(sum(r["cache_read_tokens"] for r in rs) / inp, 3) if inp else 0.0,
                "tool_cache_hits": sum(r["tool_cache_hits"] for r in rs),
                "fallback_turns": sum(bool(r["fallback_used"]) for r in rs),
                "estimated_tokens": any(bool(r["estimated_tokens"]) for r in rs),
            }
        )
    return {"groups": out}


def main(argv=None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description="p50/p95 latency and cost per turn from a trace database")
    ap.add_argument("db")
    a = ap.parse_args(argv)
    print(json.dumps(summarize(TraceSink(a.db).rows()), indent=2))
