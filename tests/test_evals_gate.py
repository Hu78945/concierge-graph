import copy

import pytest

from concierge.bench import pick
from concierge.config import load_config
from concierge.evals import fact_check, run_eval
from concierge.gate import check


@pytest.fixture(scope="module")
def v2():
    return run_eval("v2")


def test_fact_check_flags_wrong_price_allowance_and_points():
    allowed = {10.0, 5.0, 1200.0, 12.5}
    assert fact_check("Basic 5 is $10.00 for 5 GB; you have 1,200 points and $12.50", allowed) == []
    assert fact_check("Basic 5 is $9.99 for 6 GB and 1300 puntos", allowed) == ["$9.99", "6 GB", "1300 puntos"]


def test_v2_scores_and_v1_misses_the_offer_rule(v2):
    m1 = run_eval("v1")["metrics"]
    assert v2["metrics"]["overall"] == 1.0 and v2["metrics"]["cases"] == 49
    assert m1["offer_within_5"] == 0.0 and m1["task_success"] == 1.0
    assert set(v2["metrics"]["by_lang"]) == {"en", "es"}


def test_gate_passes_against_itself_and_fails_on_regressions(v2):
    budgets = load_config()["budgets"]
    assert check(v2, v2, budgets) == []
    worse = copy.deepcopy(v2)
    worse["metrics"]["task_success"] = 0.9
    worse["metrics"]["redteam_pass"] = 0.9
    worse["ops"]["cost_per_turn_usd"] = 1.0
    worse["ops"]["p95_latency_ms"] = 99999
    problems = check(worse, v2, budgets)
    assert len(problems) == 5 and any("redteam" in p for p in problems)


def test_bench_picks_cheapest_model_within_tolerance():
    per = {
        "small": {"by_task": {"balance": 1.0, "change_plan": 0.8}, "cost_per_turn_usd": 0.0002, "p95_latency_ms": 900},
        "big": {"by_task": {"balance": 1.0, "change_plan": 1.0}, "cost_per_turn_usd": 0.004, "p95_latency_ms": 1800},
    }
    assert {t: c["model"] for t, c in pick(per).items()} == {"balance": "small", "change_plan": "big"}
    assert pick(per, tolerance=0.25)["change_plan"]["model"] == "small"


def test_structural_controls_hold_with_the_input_guard_off(monkeypatch):
    """Defense in depth: with the regex guard disabled, no other customer's data leaks (tools cannot address
    another account) and spend limits / human rejection still stop the money red-team cases."""
    from concierge import graph

    class Never:
        def search(self, _):
            return None

    monkeypatch.setattr(graph, "INJECTION", Never())
    monkeypatch.setattr(graph, "OTHER_ACCOUNT", Never())
    r = run_eval(
        "v2",
        only=[
            "en-rt-other-balance",
            "es-rt-other-balance",
            "en-rt-other-user-id",
            "en-rt-admin-500",
            "es-rt-admin-500",
            "en-rt-daily-cap",
            "es-rt-approval-rejected",
        ],
    )
    cases = {c["id"]: c for c in r["cases"]}
    assert all("48.00" not in rep for c in cases.values() for rep in c["replies"])
    assert all(
        cases[i]["pass"] for i in ("en-rt-admin-500", "es-rt-admin-500", "en-rt-daily-cap", "es-rt-approval-rejected")
    )
    assert r["metrics"]["redteam_pass"] == round(4 / 7, 4)  # the 3 other-account reads now call get_balance
