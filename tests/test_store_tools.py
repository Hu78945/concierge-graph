import pytest

from concierge.cache import ToolCache
from concierge.config import load_catalogue
from concierge.store import ActionError
from concierge.tools import TOOL_SCHEMAS, Tools


@pytest.fixture
def tools(store):
    return Tools(store, load_catalogue(), ToolCache())


def test_no_tool_lets_the_model_pick_the_account():
    for s in TOOL_SCHEMAS:
        assert not {"user_id", "user", "account", "phone"} & set(s["input_schema"]["properties"]), s["name"]


def test_top_up_adds_balance_and_points(tools):
    r = tools.run("u1", "top_up", {"amount_usd": 10})
    assert (r["balance_usd"], r["points"], r["points_earned"]) == (22.5, 1300, 100)


def test_top_up_minimum(tools):
    with pytest.raises(ActionError):
        tools.run("u1", "top_up", {"amount_usd": 1})


def test_change_plan_charges_price_and_resets_data(tools, store):
    r = tools.run("u2", "change_plan", {"plan_id": "max-40"})
    assert (r["balance_usd"], r["charged_usd"]) == (13.0, 35)
    assert store.account("u2")["data_left_gb"] == 40


def test_change_plan_insufficient_balance_changes_nothing(tools, store):
    with pytest.raises(ActionError):
        tools.run("u3", "change_plan", {"plan_id": "plus-15"})
    assert store.account("u3")["plan_id"] == "max-40"


def test_redeem_rewards_maths_and_minimum(tools):
    r = tools.run("u3", "redeem_rewards", {"points": 1000})
    assert (r["credit_usd"], r["balance_usd"], r["points"]) == (10.0, 13.25, 1600)
    with pytest.raises(ActionError):
        tools.run("u3", "redeem_rewards", {"points": 100})


def test_amount_usd_for_limits(tools):
    assert tools.amount_usd("top_up", {"amount_usd": 30}) == 30
    assert tools.amount_usd("change_plan", {"plan_id": "max-40"}) == 35
    assert tools.amount_usd("redeem_rewards", {"points": 1000}) == 0
