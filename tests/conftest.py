import pytest

from concierge.store import Store


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """Every test runs on the deterministic fake model, with no key and the shipped config."""
    for var in ("ANTHROPIC_API_KEY", "CONCIERGE_KILL_SWITCH", "CONCIERGE_MONEY_ACTIONS", "CONCIERGE_PROMPT_VERSION"):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def store():
    return Store().seed()


@pytest.fixture
def bot(store):
    from concierge.concierge import Concierge

    return Concierge(store=store)
