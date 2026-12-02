"""Provider calls: retry 429/5xx/timeouts only, then fall back to the next model; usage -> cost."""

import os
import time
from dataclasses import dataclass, field

import anthropic

RETRYABLE_STATUS = {429} | set(range(500, 600))


def is_retryable(exc: Exception) -> bool:
    if isinstance(exc, (TimeoutError, anthropic.APITimeoutError)):
        return True
    status = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
    return status in RETRYABLE_STATUS


@dataclass
class CallResult:
    message: object
    model: str
    attempts: int
    fallback_used: bool
    errors: list[str] = field(default_factory=list)


class ModelChain:
    """`models` is [(name, chat_model)], primary first. Non-retryable errors (400, 401, ...) raise immediately:
    a bad request fails the same way on every model."""

    def __init__(self, models, max_retries: int = 2, backoff_s: float = 0.5, sleep=time.sleep):
        self.models, self.max_retries, self.backoff_s, self.sleep = models, max_retries, backoff_s, sleep

    def invoke(self, messages, tools) -> CallResult:
        errors, attempts = [], 0
        for i, (name, model) in enumerate(self.models):
            bound = model.bind_tools(tools)
            for attempt in range(self.max_retries + 1):
                attempts += 1
                try:
                    return CallResult(bound.invoke(messages), name, attempts, i > 0, errors)
                except Exception as e:  # noqa: BLE001 - classified below
                    if not is_retryable(e):
                        raise
                    errors.append(f"{name}: {type(e).__name__}")
                    if attempt < self.max_retries:
                        self.sleep(self.backoff_s * 2**attempt)
        raise RuntimeError(f"all models failed: {errors}")


def build_models(cfg: dict, catalogue: dict):
    """Real Claude models when ANTHROPIC_API_KEY is set, otherwise the deterministic fake."""
    names = [cfg["models"]["primary"], *cfg["models"].get("fallbacks", [])]
    if not os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("CONCIERGE_FAKE_LLM") == "1":
        from .fake_llm import FakeChatModel

        return [(f"fake/{n}", FakeChatModel(plans=catalogue["plans"], model_name=f"fake/{n}")) for n in names], True
    from langchain_anthropic import ChatAnthropic

    m = cfg["models"]
    return [
        (n, ChatAnthropic(model=n, max_tokens=m["max_tokens"], timeout=m["timeout_s"], max_retries=0)) for n in names
    ], False


def usage(msg) -> dict:
    u = getattr(msg, "usage_metadata", None) or {}
    d = u.get("input_token_details") or {}
    return {
        "input_tokens": u.get("input_tokens", 0),
        "output_tokens": u.get("output_tokens", 0),
        "cache_read_tokens": d.get("cache_read", 0) or 0,
        "cache_write_tokens": d.get("cache_creation", 0) or 0,
    }


def cost_usd(u: dict, model: str, pricing: dict) -> float:
    """LangChain's input_tokens includes cached tokens; split them back out to price each part. A fake model
    `fake/<name>` is priced as <name> on its estimated tokens, so cost budgets are exercised offline."""
    p = pricing.get(model.removeprefix("fake/"))
    if not p:
        return 0.0
    fresh = u["input_tokens"] - u["cache_read_tokens"] - u["cache_write_tokens"]
    return (
        fresh * p["input"]
        + u["cache_write_tokens"] * p["input"] * 1.25
        + u["cache_read_tokens"] * p["cache_read"]
        + u["output_tokens"] * p["output"]
    ) / 1e6
