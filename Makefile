UV ?= uv

.PHONY: install test lint gate eval eval-v1 bench report chat

install:  ## .venv with runtime + dev deps
	$(UV) sync --all-groups

lint:
	$(UV) run ruff check .
	$(UV) run ruff format --check .

test: lint  ## offline: deterministic fake model, no API key
	CONCIERGE_FAKE_LLM=1 $(UV) run pytest

gate:  ## release gate vs evals/baseline.json (fake model, no API key)
	CONCIERGE_FAKE_LLM=1 $(UV) run concierge gate

eval:  ## eval set on the configured prompt; real models if ANTHROPIC_API_KEY is set -> evals/results/
	$(UV) run concierge eval

eval-v1:
	$(UV) run concierge eval --prompt v1

bench:  ## model routing benchmark (needs ANTHROPIC_API_KEY) -> reports/bench.json
	$(UV) run concierge bench --models claude-haiku-5-5,claude-sonnet-5-5

report:  ## p50/p95 latency and cost per turn from the chat trace database
	$(UV) run concierge report var/traces.sqlite

chat:
	$(UV) run concierge chat u1
