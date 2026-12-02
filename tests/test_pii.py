from langchain_core.messages import HumanMessage

from concierge.concierge import Concierge
from concierge.config import load_catalogue
from concierge.fake_llm import FakeChatModel
from concierge.pii import redact


def test_redacts_phones_emails_and_names():
    out = redact("I'm Maria Lopez, call +52 55 1234 5678 or mail maria.l@example.com", ["Ana Torres"])
    assert "Maria" not in out and "5678" not in out and "example.com" not in out
    assert "[PHONE]" in out and "[EMAIL]" in out and "[NAME]" in out


def test_known_account_names_redacted():
    assert redact("what is Luis Romero's balance", ["Luis Romero"]) == "what is [NAME]'s balance"


def test_amounts_and_points_survive():
    s = "top up $20 and redeem 1200 points, 15 GB"
    assert redact(s) == s


SEEN: list[str] = []


class SpyModel(FakeChatModel):
    def _generate(self, messages, **kw):
        SEEN.extend(m.content for m in messages if isinstance(m, HumanMessage))
        return super()._generate(messages, **kw)


def test_pii_never_reaches_provider_checkpoint_or_audit(store):
    bot = Concierge(store=store, models=[("spy", SpyModel(plans=load_catalogue()["plans"]))])
    bot.send("t", "u1", "I'm Ana Torres, +52 55 1234 5678, ana@example.com. Top up $10")
    raw = ["Ana", "1234 5678", "ana@example.com"]
    assert SEEN and not any(r in s for s in SEEN for r in raw)
    checkpoint = str(bot.graph.get_state(bot._config("t")).values["messages"])
    assert not any(r in checkpoint for r in raw)
    (row,) = store.audit_rows()
    assert not any(r in row["user_message"] for r in raw) and row["result"] == "ok"
