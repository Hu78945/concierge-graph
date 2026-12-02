"""Runtime: wires store, tools, cache, model chain, checkpointer and graph; one call = one traced turn."""

import hashlib
import sqlite3
import time
from dataclasses import dataclass
from datetime import UTC, datetime

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from opentelemetry import trace

from .cache import ToolCache
from .config import load_catalogue, load_config, load_prompt
from .graph import build_graph, text_of
from .llm import ModelChain, build_models, cost_usd, usage
from .pii import redact
from .store import Store
from .tracing import TraceSink

tracer = trace.get_tracer("concierge")


@dataclass
class Turn:
    reply: str | None
    interrupt: dict | None
    handoff: bool
    trace: dict


class Concierge:
    def __init__(
        self,
        cfg=None,
        store=None,
        catalogue=None,
        models=None,
        checkpoint_path=":memory:",
        trace_sink=None,
        prompt_version=None,
    ):
        self.cfg = cfg or load_config()
        self.catalogue = catalogue or load_catalogue()
        self.prompt = load_prompt(prompt_version or self.cfg["prompt_version"])
        self.store = store or Store().seed()
        if models is None:
            models, self.estimated = build_models(self.cfg, self.catalogue)
        else:
            self.estimated = all(getattr(m, "_llm_type", "") == "fake-concierge" for _, m in models)
        self.chain = ModelChain(models, max_retries=self.cfg["models"]["max_retries"])
        self.cache = ToolCache(self.cfg["tool_cache_ttl_s"])
        from .tools import Tools

        self.tools = Tools(self.store, self.catalogue, self.cache)
        self.trace_sink = trace_sink or TraceSink()
        self.checkpointer = SqliteSaver(sqlite3.connect(checkpoint_path, check_same_thread=False))
        self.graph = build_graph(self, self.checkpointer)
        self._turn: dict[str, dict] = {}
        self.executed: dict[str, list] = {}
        self.last_model: dict[str, str] = {}

    # --- helpers the graph calls ------------------------------------------------------------------------------
    def note(self, config, call=None, executed=None, refused=None):
        tid = config["configurable"]["thread_id"]
        t = self._turn.setdefault(tid, {"calls": [], "refused": None})
        if call:
            t["calls"].append(call)
            self.last_model[tid] = call.model
        if executed:
            self.executed.setdefault(tid, []).append(executed)
        if refused:
            t["refused"] = refused

    def audit(self, state, config, tc, decision, result):
        human = next(text_of(m) for m in reversed(state["messages"]) if isinstance(m, HumanMessage))
        self.store.audit(
            thread_id=config["configurable"]["thread_id"],
            user_id=state["user_id"],
            user_message=human,
            tool=tc["name"],
            args=tc["args"],
            amount_usd=self.tools.amount_usd(tc["name"], tc["args"]),
            decision=decision,
            result=result,
            prompt_version=self.prompt["version"],
            model=self.last_model.get(config["configurable"]["thread_id"]),
        )

    def mentions_plan(self, text: str) -> bool:
        return any(p["name"].lower() in text.lower() for p in self.catalogue["plans"])

    def suggest_plan(self, user_id: str) -> dict:
        """Cheapest 30-day plan with more data than the current one (or the current plan if it is the biggest)."""
        cur = self.tools.plans[self.store.account(user_id)["plan_id"]]
        bigger = [p for p in self.catalogue["plans"] if p["days"] == 30 and p["data_gb"] > cur["data_gb"]]
        return min(bigger, key=lambda p: p["price_usd"]) if bigger else cur

    # --- public API -------------------------------------------------------------------------------------------
    def send(self, thread_id: str, user_id: str, text: str) -> Turn:
        clean = redact(text, self.store.names())  # before the checkpoint, the trace and the provider see it
        return self._run(thread_id, {"messages": [HumanMessage(clean)], "user_id": user_id}, user_id)

    def resume(self, thread_id: str, approved: bool) -> Turn:
        user_id = self.graph.get_state(self._config(thread_id)).values["user_id"]
        return self._run(thread_id, Command(resume={"approved": approved}), user_id)

    def _config(self, thread_id):
        return {"configurable": {"thread_id": thread_id}, "recursion_limit": 25}

    def _run(self, thread_id, payload, user_id) -> Turn:
        self._turn[thread_id] = {"calls": [], "refused": None}
        hits0 = self.cache.hits
        t0 = time.perf_counter()
        with tracer.start_as_current_span("concierge.turn") as span:
            span.set_attribute("thread_id", thread_id)
            out = self.graph.invoke(payload, self._config(thread_id))
        latency_ms = (time.perf_counter() - t0) * 1000
        turn = self._turn.pop(thread_id)
        intr = out.get("__interrupt__")
        last = out["messages"][-1]
        reply = text_of(last) if isinstance(last, AIMessage) and not last.tool_calls and not intr else None
        row = self._trace_row(thread_id, user_id, out, turn, latency_ms, self.cache.hits - hits0, intr)
        self.trace_sink.write(row)
        return Turn(reply, intr[0].value if intr else None, bool(out.get("handoff")), row)

    def _trace_row(self, thread_id, user_id, out, turn, latency_ms, cache_hits, intr) -> dict:
        tot = {"input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0, "cache_write_tokens": 0}
        cost, models = 0.0, []
        for c in turn["calls"]:
            u = usage(c.message)
            for k in tot:
                tot[k] += u[k]
            cost += cost_usd(u, c.model, self.cfg["pricing"])
            models.append(c.model)
        outcome = (
            "interrupt" if intr else "refused" if turn["refused"] else "handoff" if out.get("handoff") else "reply"
        )
        return {
            "ts": datetime.now(UTC).isoformat(),
            "thread_id": thread_id,
            "user_hash": hashlib.sha256(user_id.encode()).hexdigest()[:12],
            "turn": out.get("turn", 0),
            "prompt_version": self.prompt["version"],
            "catalogue_version": str(self.catalogue["version"]),
            "model": models[-1] if models else None,
            "llm_calls": len(models),
            "fallback_used": any(c.fallback_used for c in turn["calls"]),
            "retries": sum(c.attempts - 1 for c in turn["calls"]),
            **tot,
            "tool_cache_hits": cache_hits,
            "latency_ms": round(latency_ms, 2),
            "cost_usd": round(cost, 8),
            "estimated_tokens": self.estimated,
            "outcome": outcome,
        }
