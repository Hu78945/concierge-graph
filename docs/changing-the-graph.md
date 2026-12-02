# Changing the graph without breaking it

The graph lives in one function, `build_graph()` in `src/concierge/graph.py`. Every node is a plain function
`(state, config) -> partial state update`, registered in one list and wrapped in an OpenTelemetry span. Edges sit
right below that list. The ASCII diagram at the top of the file is the map; keep it in sync.

## Worked example: the `low_balance` node

Goal: once per conversation, when the signed-in customer's balance is under $5, append a top-up reminder to the
assistant's reply. The commit that added it changed four things:

1. **State.** A new `nudged: bool` key on `State`, so the reminder is shown once per thread. It is checkpointed
   with everything else, so it survives a restart.
2. **Node.** `low_balance(state, config)` reads the balance from the store, not from the model's text, and edits
   the last `AIMessage` in place by reusing its `id` (LangGraph's `add_messages` replaces a message with the same
   id instead of appending a second reply).
3. **Edges.** `finalize -> END` became `finalize -> low_balance -> END`. Paths that never reach `finalize`
   (refusals, handoffs, the kill switch, a pending approval) are untouched, which is why the node only needs to
   handle normal replies.
4. **Config and evals.** The threshold went to `config/concierge.yaml` (`nudges.low_balance_usd`), and two cases
   (`en-low-balance-nudge`, `es-low-balance-nudge`) were added to `evals/evalset.yaml`, bumping it to version 2.

## How the change was checked

- `tests/test_graph_change.py` runs the whole eval set and asserts that every case that passed in the committed
  `evals/results/v2__fake.json` still passes, and that the new cases pass. Adding text to replies is the classic
  way to break other cases (a number the fact-checker cannot trace, a leaked figure in a red-team case), so this
  is the test that matters.
- The fact-checker covers the new sentence for free: both figures in it ($3.25 from the account, $5.00 from the
  catalogue's minimum top-up) must be traceable, or `fact_accuracy` drops and the release gate fails.
- `make gate` compares all metrics with `evals/baseline.json`; the baseline was re-recorded in the same commit,
  since the eval set version changed.

## Checklist for the next change

- New state key? Give it a safe default (`state.get(...)`), because old checkpoints do not have it.
- A node that runs before `approval` must be free of side effects: `approval` re-runs from the top on resume.
- Money tools go through `approval`; never call `rt.tools.run` for a money tool from a new node.
- Add an eval case per language for the new behaviour, run `make test gate`, and re-record the baseline only when
  the eval set itself changed (`uv run concierge gate --write-baseline`).
