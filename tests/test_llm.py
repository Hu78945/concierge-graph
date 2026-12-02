import anthropic
import httpx
import pytest
from langchain_core.messages import AIMessage

from concierge.config import load_config
from concierge.llm import ModelChain, cost_usd, is_retryable


def api_error(cls, status):
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    return cls("err", response=httpx.Response(status, request=req), body=None)


class Flaky:
    def __init__(self, errors):
        self.errors, self.calls = list(errors), 0

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return AIMessage(content="ok")


def chain(*models, retries=2):
    return ModelChain([(f"m{i}", m) for i, m in enumerate(models)], max_retries=retries, sleep=lambda s: None)


def test_retry_then_succeed_on_same_model():
    a = Flaky([api_error(anthropic.RateLimitError, 429), api_error(anthropic.InternalServerError, 503)])
    r = chain(a, Flaky([])).invoke([], [])
    assert (r.model, r.attempts, r.fallback_used) == ("m0", 3, False)


def test_fallback_after_retries_exhausted():
    a, b = Flaky([TimeoutError()] * 3), Flaky([])
    r = chain(a, b).invoke([], [])
    assert (r.model, a.calls, b.calls, r.fallback_used) == ("m1", 3, 1, True)


def test_non_retryable_error_raises_without_fallback():
    a, b = Flaky([api_error(anthropic.BadRequestError, 400)]), Flaky([])
    with pytest.raises(anthropic.BadRequestError):
        chain(a, b).invoke([], [])
    assert (a.calls, b.calls) == (1, 0)


def test_all_models_down():
    with pytest.raises(RuntimeError, match="all models failed"):
        chain(Flaky([TimeoutError()] * 3), Flaky([TimeoutError()] * 3)).invoke([], [])


def test_retryable_classification():
    assert is_retryable(api_error(anthropic.RateLimitError, 429))
    assert is_retryable(api_error(anthropic.InternalServerError, 529))
    assert is_retryable(anthropic.APITimeoutError(httpx.Request("POST", "https://x")))
    assert not is_retryable(api_error(anthropic.AuthenticationError, 401))
    assert not is_retryable(ValueError("bug"))


def test_cost_prices_cached_tokens_separately():
    pricing = load_config()["pricing"]
    u = {"input_tokens": 3000, "cache_read_tokens": 2000, "cache_write_tokens": 0, "output_tokens": 100}
    # 1000 fresh * 2.00 + 2000 cached * 0.10 + 100 out * 10.00, per million
    assert cost_usd(u, "claude-sonnet-5-5", pricing) == pytest.approx((2000 + 200 + 1000) / 1e6)
    assert cost_usd(u, "fake/claude-sonnet-5-5", pricing) == cost_usd(u, "claude-sonnet-5-5", pricing)
