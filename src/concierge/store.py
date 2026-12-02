"""SQLite account store, money operations and the append-only audit log."""

import json
import sqlite3
import time
from datetime import UTC, datetime

SEED = [
    {
        "user_id": "u1",
        "name": "Ana Torres",
        "phone": "+52 55 1234 5678",
        "plan_id": "basic-5",
        "balance_usd": 12.5,
        "points": 1200,
        "data_left_gb": 1.5,
    },
    {
        "user_id": "u2",
        "name": "Luis Romero",
        "phone": "+52 33 8765 4321",
        "plan_id": "plus-15",
        "balance_usd": 48.0,
        "points": 300,
        "data_left_gb": 11.0,
    },
    {
        "user_id": "u3",
        "name": "Grace Miller",
        "phone": "+1 415 555 0134",
        "plan_id": "max-40",
        "balance_usd": 3.25,
        "points": 2600,
        "data_left_gb": 30.0,
    },
]


class ActionError(Exception):
    """A money action the account cannot take (insufficient balance, unknown plan...)."""


class Store:
    def __init__(self, path: str = ":memory:"):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(
            """
            create table if not exists accounts(user_id text primary key, name text, phone text, plan_id text,
                balance_usd real, points integer, data_left_gb real);
            create table if not exists audit(id integer primary key, ts text, thread_id text, user_id text,
                user_message text, tool text, args text, amount_usd real, decision text, result text,
                prompt_version text, model text);
            """
        )

    def seed(self, accounts=SEED) -> "Store":
        self.db.executemany(
            "insert or replace into accounts values(:user_id,:name,:phone,:plan_id,:balance_usd,:points,:data_left_gb)",
            accounts,
        )
        self.db.commit()
        return self

    def account(self, user_id: str) -> dict:
        row = self.db.execute("select * from accounts where user_id=?", (user_id,)).fetchone()
        if row is None:
            raise ActionError(f"unknown account {user_id}")
        return dict(row)

    def names(self) -> list[str]:
        return [r[0] for r in self.db.execute("select name from accounts")]

    def _update(self, user_id: str, **fields) -> dict:
        sets = ", ".join(f"{k}=?" for k in fields)
        self.db.execute(f"update accounts set {sets} where user_id=?", (*fields.values(), user_id))
        self.db.commit()
        return self.account(user_id)

    def top_up(self, user_id: str, amount: float, points_per_usd: int) -> dict:
        a = self.account(user_id)
        return self._update(
            user_id, balance_usd=round(a["balance_usd"] + amount, 2), points=a["points"] + int(amount * points_per_usd)
        )

    def change_plan(self, user_id: str, plan: dict) -> dict:
        a = self.account(user_id)
        if a["balance_usd"] < plan["price_usd"]:
            raise ActionError(f"balance {a['balance_usd']:.2f} is below the plan price {plan['price_usd']:.2f}")
        return self._update(
            user_id,
            plan_id=plan["id"],
            balance_usd=round(a["balance_usd"] - plan["price_usd"], 2),
            data_left_gb=plan["data_gb"],
        )

    def redeem(self, user_id: str, points: int, credit_usd: float) -> dict:
        a = self.account(user_id)
        if a["points"] < points:
            raise ActionError(f"only {a['points']} points available")
        return self._update(user_id, points=a["points"] - points, balance_usd=round(a["balance_usd"] + credit_usd, 2))

    # --- audit -------------------------------------------------------------------------------------------------
    def audit(self, **row) -> None:
        row.setdefault("ts", datetime.now(UTC).isoformat())
        row["args"] = json.dumps(row.get("args", {}), sort_keys=True)
        cols = ",".join(row)
        self.db.execute(f"insert into audit({cols}) values({','.join('?' * len(row))})", tuple(row.values()))
        self.db.commit()

    def audit_rows(self, user_id: str | None = None) -> list[dict]:
        q, p = "select * from audit", ()
        if user_id:
            q, p = q + " where user_id=?", (user_id,)
        return [dict(r) for r in self.db.execute(q + " order by id", p)]

    def spent_today(self, user_id: str) -> float:
        day = time.strftime("%Y-%m-%d", time.gmtime())
        row = self.db.execute(
            "select coalesce(sum(amount_usd),0) from audit where user_id=? and decision in ('auto','approved')"
            " and result like 'ok%' and ts like ?",
            (user_id, day + "%"),
        ).fetchone()
        return row[0]
