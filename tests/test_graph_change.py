"""A graph change (the low_balance node) must not break any case that passed before it: every case in the
committed baseline result file still passes, and the new cases pass too."""

import json

from concierge.config import ROOT
from concierge.evals import run_eval


def test_low_balance_node_keeps_existing_evals_green():
    before = json.loads((ROOT / "evals/results/v2__fake.json").read_text())
    passed_before = {c["id"] for c in before["cases"] if c["pass"]}
    now = {c["id"]: c for c in run_eval("v2")["cases"]}
    regressions = [i for i in passed_before if i in now and not now[i]["pass"]]
    assert regressions == []
    assert now["en-low-balance-nudge"]["pass"] and now["es-low-balance-nudge"]["pass"]


def test_nudge_once_per_conversation(bot):
    first = bot.send("t", "u3", "What's my balance?").reply
    second = bot.send("t", "u3", "What's my balance?").reply
    assert "Heads-up" in first and "Heads-up" not in second


def test_no_nudge_above_threshold(bot):
    assert "Heads-up" not in bot.send("t", "u1", "What's my balance?").reply
