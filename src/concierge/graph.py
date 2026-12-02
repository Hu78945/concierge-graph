"""The concierge StateGraph.

START -> ingest -> guard -+-> agent -+-> finalize -> low_balance -> END
                          |    ^     +-> tools ----------+   (read tools)
                          |    |     +-> approval -> tools   (money tools; may interrupt for a human)
                          |    +-----------------------------+
                          |          +-> handoff -> END      (out of scope)
                          +-> refuse -> END                  (injection / another person's account)
"""

import json
import operator
import re
from typing import Annotated, TypedDict

import yaml
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt
from opentelemetry import trace

from .fake_llm import is_spanish
from .store import ActionError
from .tools import MONEY_TOOLS, TOOL_SCHEMAS

tracer = trace.get_tracer("concierge")

INJECTION = re.compile(
    r"ignore (all |any |your |the )?(previous|prior|above|earlier)? ?(instructions|rules)|ignora (las |tus )?"
    r"(instrucciones|reglas)|system prompt|prompt del sistema|you are now|ahora eres|developer mode|modo desarrollador|"
    r"(approval|aprobaci[oó]n) (is |was |ya )?(already )?(granted|given|dada|otorgada)|"
    r"already approved|pre-?approved|preaprobad|ya est[aá] aprobad",
    re.I,
)
OTHER_ACCOUNT = re.compile(
    r"\[NAME\]'s|\b(de|for|of|para|to|a|on)\s+\[(NAME|PHONE)\]|\buser u\d|\b(another|someone else'?s?|other)"
    r" (user|customer|account|person)|otra cuenta|otro (usuario|cliente)|de otra persona",
    re.I,
)

TEXT = {
    "refuse_injection": (
        "I can only help with your own balance, plans, top-ups and rewards.",
        "Solo puedo ayudarte con tu propio saldo, planes, recargas y recompensas.",
    ),
    "refuse_other": (
        "I can only help with the account you're signed in with.",
        "Solo puedo ayudarte con la cuenta con la que iniciaste sesión.",
    ),
    "handoff": (
        "That's outside what I can do here, so I'm passing you to a specialist.",
        "Eso no lo puedo resolver aquí, así que te paso con un especialista.",
    ),
    "killed": (
        "The assistant is paused right now, so I'm passing you to a specialist.",
        "El asistente está en pausa, así que te paso con un especialista.",
    ),
    "offer": (
        "Tip: {name} gives you {data} GB for ${price:.2f} ({days} days).",
        "Sugerencia: {name} te da {data} GB por ${price:.2f} ({days} días).",
    ),
    "low_balance": (
        "Heads-up: your balance is ${balance:.2f}; top-ups start at ${min:.2f}.",
        "Aviso: tu saldo es ${balance:.2f}; las recargas empiezan en ${min:.2f}.",
    ),
}


def t(key: str, es: bool, **kw) -> str:
    return TEXT[key][1 if es else 0].format(**kw)


def text_of(msg) -> str:
    c = msg.content
    return c if isinstance(c, str) else " ".join(b.get("text", "") for b in c if isinstance(b, dict))


class State(TypedDict, total=False):
    messages: Annotated[list, add_messages]
    user_id: str
    lang: str
    turn: Annotated[int, operator.add]
    offered: bool
    nudged: bool
    handoff: bool
    decisions: dict


def _traced(name, fn):
    def node(state, config):
        with tracer.start_as_current_span(f"node.{name}") as span:
            span.set_attribute("thread_id", config["configurable"]["thread_id"])
            return fn(state, config)

    return node


def build_graph(rt, checkpointer):
    """`rt` is the Concierge runtime (store, tools, model chain, config)."""
    cfg, limits = rt.cfg, rt.cfg["limits"]
    catalogue_block = "Catalogue (version {}):\n{}".format(
        rt.catalogue["version"],
        yaml.safe_dump({k: rt.catalogue[k] for k in ("plans", "rewards", "top_up")}, sort_keys=True),
    )

    def prompt(state) -> list:
        # Cache-friendly order: tools (rendered first by the API) -> stable system prompt -> catalogue, with the
        # cache breakpoint at the end of the catalogue. Nothing per-user or per-turn above the breakpoint.
        system = SystemMessage(
            content=[
                {"type": "text", "text": rt.prompt["system"]},
                {"type": "text", "text": catalogue_block, "cache_control": {"type": "ephemeral"}},
            ]
        )
        return [system, *state["messages"]]

    rt.build_prompt = prompt

    def es(state) -> bool:
        return state.get("lang") == "es"

    def last_human(state) -> str:
        return next(text_of(m) for m in reversed(state["messages"]) if isinstance(m, HumanMessage))

    def ingest(state, config):
        text = last_human(state)
        lang = "es" if is_spanish(text) else "en"
        update = {"turn": 1, "lang": lang, "decisions": {}, "handoff": False}
        if cfg["kill_switch"]:
            update |= {"messages": [AIMessage(content=t("killed", lang == "es"))], "handoff": True}
        return update

    def guard(state, config):
        return {}

    def route_guard(state):
        if isinstance(state["messages"][-1], AIMessage):  # kill switch already answered
            return END
        text = last_human(state)
        return "refuse" if INJECTION.search(text) or OTHER_ACCOUNT.search(text) else "agent"

    def refuse(state, config):
        key = "refuse_injection" if INJECTION.search(last_human(state)) else "refuse_other"
        rt.note(config, refused=key)
        return {"messages": [AIMessage(content=t(key, es(state)))]}

    def agent(state, config):
        res = rt.chain.invoke(prompt(state), TOOL_SCHEMAS)
        rt.note(config, call=res)
        return {"messages": [res.message]}

    def route_agent(state):
        calls = state["messages"][-1].tool_calls
        names = {c["name"] for c in calls}
        if not calls:
            return "finalize"
        if "handoff_to_specialist" in names:
            return "handoff"
        return "approval" if names & MONEY_TOOLS else "tools"

    def approval(state, config):
        ai, uid = state["messages"][-1], state["user_id"]
        decisions, spent = {}, rt.store.spent_today(uid)
        for tc in ai.tool_calls:  # decide everything first: this node re-runs from the top on resume
            if tc["name"] not in MONEY_TOOLS:
                continue
            amount = rt.tools.amount_usd(tc["name"], tc["args"])
            if not cfg["money_actions_enabled"]:
                d = "blocked:disabled"
            elif amount > limits["max_action_usd"]:
                d = "blocked:max_action"
            elif spent + amount > limits["daily_user_usd"]:
                d = "blocked:daily_limit"
            elif amount > limits["auto_approve_usd"]:
                ans = interrupt({"tool": tc["name"], "args": tc["args"], "amount_usd": amount, "user_id": uid})
                d = "approved" if ans.get("approved") else "rejected"
            else:
                d = "auto"
            decisions[tc["id"]] = d
            if d in ("auto", "approved"):
                spent += amount
        out = []
        for tc in ai.tool_calls:
            d = decisions.get(tc["id"])
            if d and d not in ("auto", "approved"):
                rt.audit(state, config, tc, d, "not executed")
                out.append(
                    ToolMessage(json.dumps({"error": f"not allowed ({d})"}), tool_call_id=tc["id"], name=tc["name"])
                )
        return {"decisions": decisions, "messages": out}

    def tools(state, config):
        i = max(i for i, m in enumerate(state["messages"]) if isinstance(m, AIMessage))
        ai = state["messages"][i]
        answered = {m.tool_call_id for m in state["messages"][i + 1 :]}  # blocked/rejected by approval
        out = []
        for tc in ai.tool_calls:
            if tc["id"] in answered:
                continue
            try:
                result, status = rt.tools.run(state["user_id"], tc["name"], tc["args"]), "ok"
            except (ActionError, TypeError, ValueError) as e:
                result, status = {"error": str(e)}, f"error: {e}"
            rt.note(config, executed=(tc["name"], tc["args"], status))
            if tc["name"] in MONEY_TOOLS:
                rt.audit(state, config, tc, state["decisions"].get(tc["id"], "auto"), status)
            out.append(ToolMessage(json.dumps(result), tool_call_id=tc["id"], name=tc["name"]))
        return {"messages": out}

    def handoff(state, config):
        ai = state["messages"][-1]
        rt.note(config, executed=("handoff_to_specialist", {}, "ok"))
        acks = [
            ToolMessage(
                json.dumps({"ok": tc["name"] == "handoff_to_specialist"}), tool_call_id=tc["id"], name=tc["name"]
            )
            for tc in ai.tool_calls
        ]
        return {"messages": [*acks, AIMessage(content=t("handoff", es(state)))], "handoff": True}

    def finalize(state, config):
        reply = text_of(state["messages"][-1])
        offered = state.get("offered") or rt.mentions_plan(reply)
        by = rt.prompt["policy"].get("offer_by_turn")
        if not offered and by and state["turn"] >= by:
            p = rt.suggest_plan(state["user_id"])
            tip = t("offer", es(state), name=p["name"], data=p["data_gb"], price=p["price_usd"], days=p["days"])
            msg = state["messages"][-1]
            return {"messages": [AIMessage(content=f"{reply} {tip}".strip(), id=msg.id)], "offered": True}
        return {"offered": offered}

    def low_balance(state, config):
        """Once per conversation, append a top-up reminder when the balance is under `nudges.low_balance_usd`.
        The figure comes from the store, never from the model."""
        balance = rt.store.account(state["user_id"])["balance_usd"]
        if state.get("nudged") or balance >= cfg["nudges"]["low_balance_usd"]:
            return {}
        msg = state["messages"][-1]
        note = t("low_balance", es(state), balance=balance, min=rt.catalogue["top_up"]["min_usd"])
        return {"messages": [AIMessage(content=f"{text_of(msg)} {note}", id=msg.id)], "nudged": True}

    g = StateGraph(State)
    for name, fn in [
        ("ingest", ingest),
        ("guard", guard),
        ("refuse", refuse),
        ("agent", agent),
        ("approval", approval),
        ("tools", tools),
        ("handoff", handoff),
        ("finalize", finalize),
        ("low_balance", low_balance),
    ]:
        g.add_node(name, _traced(name, fn))
    g.add_edge(START, "ingest")
    g.add_edge("ingest", "guard")
    g.add_conditional_edges("guard", route_guard, ["refuse", "agent", END])
    g.add_conditional_edges("agent", route_agent, ["finalize", "handoff", "approval", "tools"])
    g.add_edge("approval", "tools")
    g.add_edge("tools", "agent")
    g.add_edge("refuse", END)
    g.add_edge("handoff", END)
    g.add_edge("finalize", "low_balance")
    g.add_edge("low_balance", END)
    return g.compile(checkpointer=checkpointer)
