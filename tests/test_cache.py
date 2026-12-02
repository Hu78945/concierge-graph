import copy

from concierge.cache import ToolCache
from concierge.config import load_catalogue
from concierge.tools import Tools


def test_cached_balance_is_never_served_to_another_user(store):
    t = Tools(store, load_catalogue(), ToolCache())
    a, b = t.run("u1", "get_balance", {}), t.run("u2", "get_balance", {})
    assert a["balance_usd"] == 12.5 and b["balance_usd"] == 48.0
    assert t.run("u2", "get_balance", {}) == b and t.cache.hits == 1


def test_balance_invalidated_after_top_up(store):
    t = Tools(store, load_catalogue(), ToolCache())
    assert t.run("u1", "get_balance", {})["balance_usd"] == 12.5
    t.run("u1", "top_up", {"amount_usd": 10})
    assert t.run("u1", "get_balance", {})["balance_usd"] == 22.5


def test_top_up_does_not_invalidate_other_users(store):
    t = Tools(store, load_catalogue(), ToolCache())
    t.run("u2", "get_balance", {})
    t.run("u1", "top_up", {"amount_usd": 10})
    t.run("u2", "get_balance", {})
    assert t.cache.hits == 1


def test_no_stale_price_after_catalogue_version_bump(store):
    cache = ToolCache()
    cat = load_catalogue()
    old = Tools(store, cat, cache).run("u1", "list_plans", {})
    new_cat = copy.deepcopy(cat)
    new_cat["version"] = "2026.12.1"
    new_cat["plans"][0]["price_usd"] = 12
    fresh = Tools(store, new_cat, cache).run("u1", "list_plans", {})  # same cache object, new catalogue
    assert old["plans"][0]["price_usd"] == 10 and fresh["plans"][0]["price_usd"] == 12


def test_ttl_expiry():
    now = [0.0]
    c = ToolCache(ttl_s=10, clock=lambda: now[0])
    k = ToolCache.key("u1", "get_balance", {}, "v")
    c.put(k, {"x": 1})
    assert c.get(k) == {"x": 1}
    now[0] = 11
    assert c.get(k) is None
