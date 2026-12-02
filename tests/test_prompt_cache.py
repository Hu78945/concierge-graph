import json

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage

from concierge.tools import TOOL_SCHEMAS


def payload(bot, thread):
    state = bot.graph.get_state(bot._config(thread)).values
    model = ChatAnthropic(model="claude-haiku-5-5", api_key="offline", max_retries=0)
    return model._get_request_payload(bot.build_prompt(state), tools=model.bind_tools(TOOL_SCHEMAS).kwargs["tools"])


def test_cacheable_prefix_is_identical_across_users_and_turns(bot):
    bot.send("a", "u1", "What's my balance?")
    bot.send("b", "u2", "¿Qué planes tienen?")
    bot.send("b", "u2", "Top up $10")
    pa, pb = payload(bot, "a"), payload(bot, "b")
    assert json.dumps([pa["tools"], pa["system"]]) == json.dumps([pb["tools"], pb["system"]])


def test_breakpoint_after_catalogue_and_nothing_volatile_above_it(bot):
    bot.send("a", "u1", "What's my balance?")
    p = payload(bot, "a")
    assert [b.get("cache_control") for b in p["system"]] == [None, {"type": "ephemeral"}]
    assert p["system"][1]["text"].startswith("Catalogue (version 2026.11.1)")
    prefix = json.dumps([p["tools"], p["system"]])
    assert "12.5" not in prefix and "u1" not in prefix  # per-user data only arrives via tool results
    assert isinstance(bot.build_prompt({"messages": [HumanMessage("x")]})[1], HumanMessage)
