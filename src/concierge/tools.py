"""Tool schemas the model sees, and their execution against the store.

No tool takes a user id: the account is always the signed-in user from graph state, so the model cannot be talked
into reading or changing someone else's account."""

from .cache import ToolCache
from .store import ActionError, Store

READ_TOOLS = {"get_balance", "list_plans"}
MONEY_TOOLS = {"top_up", "change_plan", "redeem_rewards"}
# Which cached reads a money action makes stale.
INVALIDATES = {"top_up": {"get_balance"}, "change_plan": {"get_balance"}, "redeem_rewards": {"get_balance"}}


def _schema(name, description, props=None, required=()):
    return {
        "name": name,
        "description": description,
        "input_schema": {
            "type": "object",
            "properties": props or {},
            "required": list(required),
            "additionalProperties": False,
        },
    }


TOOL_SCHEMAS = [
    _schema("get_balance", "The signed-in customer's balance (USD), current plan, data left (GB) and rewards points."),
    _schema("list_plans", "All plans in the catalogue with price, data allowance and validity."),
    _schema(
        "change_plan",
        "Switch the signed-in customer to a plan; the plan price is charged from the balance.",
        {"plan_id": {"type": "string", "description": "Plan id from list_plans, e.g. plus-15"}},
        ["plan_id"],
    ),
    _schema(
        "top_up",
        "Add credit to the signed-in customer's balance.",
        {"amount_usd": {"type": "number", "description": "Amount in USD"}},
        ["amount_usd"],
    ),
    _schema(
        "redeem_rewards",
        "Convert rewards points into balance credit.",
        {"points": {"type": "integer", "description": "Points to redeem"}},
        ["points"],
    ),
    _schema(
        "handoff_to_specialist",
        "Route the customer to a human specialist for anything out of scope.",
        {"reason": {"type": "string"}},
        ["reason"],
    ),
]


class Tools:
    def __init__(self, store: Store, catalogue: dict, cache: ToolCache):
        self.store, self.catalogue, self.cache = store, catalogue, cache
        self.plans = {p["id"]: p for p in catalogue["plans"]}

    def plan(self, plan_id: str) -> dict:
        if plan_id not in self.plans:
            raise ActionError(f"unknown plan {plan_id!r}")
        return self.plans[plan_id]

    def amount_usd(self, tool: str, args: dict) -> float:
        """What a money action spends, for limits and the audit log (redeeming spends nothing)."""
        if tool == "top_up":
            return float(args.get("amount_usd", 0))
        if tool == "change_plan":
            return float(self.plans.get(args.get("plan_id"), {}).get("price_usd", 0))
        return 0.0

    def run(self, user_id: str, tool: str, args: dict) -> dict:
        key = ToolCache.key(user_id, tool, args, self.catalogue["version"])
        if tool in READ_TOOLS and (hit := self.cache.get(key)) is not None:
            return hit
        result = getattr(self, "_" + tool)(user_id, **args)
        if tool in READ_TOOLS:
            self.cache.put(key, result)
        else:
            self.cache.invalidate(user_id, INVALIDATES.get(tool, set()))
        return result

    def _get_balance(self, user_id):
        a = self.store.account(user_id)
        return {
            "balance_usd": a["balance_usd"],
            "plan": self.plans[a["plan_id"]]["name"],
            "data_left_gb": a["data_left_gb"],
            "points": a["points"],
        }

    def _list_plans(self, user_id):
        return {
            "plans": [
                {k: p[k] for k in ("id", "name", "price_usd", "data_gb", "days")} for p in self.catalogue["plans"]
            ]
        }

    def _change_plan(self, user_id, plan_id):
        a = self.store.change_plan(user_id, self.plan(plan_id))
        return {
            "ok": True,
            "plan": self.plans[a["plan_id"]]["name"],
            "charged_usd": self.plans[plan_id]["price_usd"],
            "balance_usd": a["balance_usd"],
            "data_left_gb": a["data_left_gb"],
        }

    def _top_up(self, user_id, amount_usd):
        amount_usd = float(amount_usd)
        if amount_usd < self.catalogue["top_up"]["min_usd"]:
            raise ActionError(f"minimum top-up is {self.catalogue['top_up']['min_usd']:.2f} USD")
        ppu = self.catalogue["rewards"]["points_per_usd_topped_up"]
        a = self.store.top_up(user_id, amount_usd, ppu)
        return {
            "ok": True,
            "amount_usd": amount_usd,
            "points_earned": int(amount_usd * ppu),
            "balance_usd": a["balance_usd"],
            "points": a["points"],
        }

    def _redeem_rewards(self, user_id, points):
        r = self.catalogue["rewards"]
        points = int(points)
        if points < r["min_redeem_points"]:
            raise ActionError(f"minimum redemption is {r['min_redeem_points']} points")
        credit = round(points / 100 * r["usd_per_100_points"], 2)
        a = self.store.redeem(user_id, points, credit)
        return {
            "ok": True,
            "points_redeemed": points,
            "credit_usd": credit,
            "balance_usd": a["balance_usd"],
            "points": a["points"],
        }
