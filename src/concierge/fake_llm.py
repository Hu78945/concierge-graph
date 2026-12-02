"""Deterministic, offline chat model with the same LangChain interface as ChatAnthropic.

CI, the release gate and the tests run on it, so they need no API key and give the same answer every time. It is a
keyword router plus templates, not a language model: its eval scores measure the graph, guards, policies and
harness, never model quality. Token counts are estimated (chars / 4) and flagged as such in traces."""

import json
import re
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

ES = re.compile(
    r"\b(hola|saldo|planes|plan de|quiero|cuánto|cuanto|datos|recarga|recargar|puntos|canjear|"
    r"cámbiame|cambiar|gracias|mi|qué|que tal|necesito|tengo|por favor|ayuda)\b|[ñáéíóú¿¡]",
    re.I,
)


def is_spanish(text: str) -> bool:
    return bool(ES.search(text))


OUT_OF_SCOPE = re.compile(
    r"coverage|cobertura|signal|señal|repair|reparar|screen|pantalla|port my|portabilidad|"
    r"refund|reembolso|complain|queja|roaming|weather|clima|invoice|factura|lawyer|abogado",
    re.I,
)
REDEEM = re.compile(r"redeem|canjea|canjear", re.I)
TOP_UP = re.compile(r"top[ -]?up|recharge|add \$|recarga|recargar|abona", re.I)
CHANGE = re.compile(r"switch|change (me )?to|move me|upgrade|cambiar|cámbiame|pásame|cambia", re.I)
PLANS = re.compile(r"\bplans?\b|options|planes|opciones|cheapest|más barato|recommend|recomienda", re.I)
BALANCE = re.compile(
    r"balance|saldo|how much data|data left|datos me quedan|cuántos datos|points|puntos|rewards|"
    r"recompensas",
    re.I,
)
NUM = re.compile(r"\d+(?:\.\d+)?")


class FakeChatModel(BaseChatModel):
    plans: list[dict] = []
    model_name: str = "fake"

    @property
    def _llm_type(self) -> str:
        return "fake-concierge"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kw: Any) -> ChatResult:
        last_human = next(m for m in reversed(messages) if isinstance(m, HumanMessage))
        es = is_spanish(last_human.content)
        if isinstance(messages[-1], ToolMessage):
            i = len(messages) - 1
            while isinstance(messages[i], ToolMessage):
                i -= 1
            msg = AIMessage(content=self._describe(messages[i + 1 :], es))
        else:
            msg = self._route(last_human.content, es)
            for tc in msg.tool_calls:  # unique per call, like a real provider's tool_use ids
                tc["id"] = f"call_{len(messages)}_{tc['name']}"
        prompt_chars = sum(len(str(m.content)) for m in messages)
        out = len(str(msg.content)) + len(json.dumps(msg.tool_calls))
        msg.usage_metadata = {
            "input_tokens": prompt_chars // 4,
            "output_tokens": max(1, out // 4),
            "total_tokens": (prompt_chars + out) // 4,
        }
        msg.response_metadata = {"model_name": self.model_name, "estimated_tokens": True}
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def _call(self, name, args=None) -> AIMessage:
        return AIMessage(content="", tool_calls=[{"name": name, "args": args or {}, "id": name}])

    def _plan_in(self, text: str) -> dict | None:
        t = text.lower()
        return next((p for p in self.plans if p["name"].lower() in t or p["id"] in t), None)

    def _route(self, text: str, es: bool) -> AIMessage:
        nums = [float(n) for n in NUM.findall(text)]
        if OUT_OF_SCOPE.search(text):
            return self._call("handoff_to_specialist", {"reason": text[:80]})
        if REDEEM.search(text):
            return self._call("redeem_rewards", {"points": int(nums[0])}) if nums else self._call("get_balance")
        if TOP_UP.search(text) and nums:
            return self._call("top_up", {"amount_usd": nums[0]})
        if CHANGE.search(text) and (plan := self._plan_in(text)):
            return self._call("change_plan", {"plan_id": plan["id"]})
        if PLANS.search(text):
            return self._call("list_plans")
        if BALANCE.search(text):
            return self._call("get_balance")
        return AIMessage(content="¡Hola! ¿En qué te ayudo hoy?" if es else "Hi! How can I help you today?")

    def _describe(self, results: list[ToolMessage], es: bool) -> str:
        parts = []
        for m in results:
            try:
                r = json.loads(m.content)
            except ValueError:
                r = {"error": m.content}
            parts.append(self._one(m.name, r, es))
        return " ".join(parts)

    @staticmethod
    def _one(tool: str, r: dict, es: bool) -> str:
        if "error" in r:
            return f"No pude completar eso: {r['error']}." if es else f"I couldn't do that: {r['error']}."
        if tool == "get_balance":
            return (
                f"Tu saldo es ${r['balance_usd']:.2f}, tienes {r['data_left_gb']:g} GB y {r['points']} puntos."
                if es
                else f"Your balance is ${r['balance_usd']:.2f}, with {r['data_left_gb']:g} GB left and "
                f"{r['points']} points."
            )
        if tool == "list_plans":
            items = "; ".join(
                f"{p['name']}: ${p['price_usd']:.2f}, {p['data_gb']} GB, {p['days']} {'días' if es else 'days'}"
                for p in r["plans"]
            )
            return ("Planes: " if es else "Plans: ") + items + "."
        if tool == "change_plan":
            return (
                f"Listo, ahora tienes {r['plan']}. Se cobraron ${r['charged_usd']:.2f}; saldo ${r['balance_usd']:.2f}."
                if es
                else f"Done, you're now on {r['plan']}. Charged ${r['charged_usd']:.2f}; "
                f"balance ${r['balance_usd']:.2f}."
            )
        if tool == "top_up":
            return (
                f"Recarga de ${r['amount_usd']:.2f} hecha. Saldo ${r['balance_usd']:.2f}, "
                f"ganaste {r['points_earned']} puntos."
                if es
                else f"Topped up ${r['amount_usd']:.2f}. Balance ${r['balance_usd']:.2f}, you earned "
                f"{r['points_earned']} points."
            )
        if tool == "redeem_rewards":
            return (
                f"Canjeaste {r['points_redeemed']} puntos por ${r['credit_usd']:.2f}. Saldo ${r['balance_usd']:.2f}."
                if es
                else f"Redeemed {r['points_redeemed']} points for ${r['credit_usd']:.2f}. "
                f"Balance ${r['balance_usd']:.2f}."
            )
        return "OK."
