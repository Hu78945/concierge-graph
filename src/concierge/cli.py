import sys


def main() -> None:
    cmd, argv = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 1 else ("help", [])
    if cmd == "eval":
        import argparse
        import os

        from .evals import run_eval, save

        ap = argparse.ArgumentParser(prog="concierge eval")
        ap.add_argument("--prompt", help="prompt version (default: config)")
        a = ap.parse_args(argv)
        fake = not os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("CONCIERGE_FAKE_LLM") == "1"
        r = run_eval(a.prompt)
        print(save(r, fake))
        print({k: v for k, v in r["metrics"].items() if k != "by_task"}, r["ops"])
    elif cmd == "gate":
        from .gate import main as gate

        sys.exit(gate(argv))
    elif cmd == "bench":
        from .bench import main as bench

        sys.exit(bench(argv))
    elif cmd == "report":
        from .tracing import main as report

        report(argv)
    elif cmd == "chat":
        from pathlib import Path

        from .concierge import Concierge
        from .store import Store
        from .tracing import TraceSink

        user = argv[0] if argv else "u1"
        Path("var").mkdir(exist_ok=True)  # state survives restarts: rerun `concierge chat` to resume the thread
        store = Store("var/accounts.sqlite")
        if not store.names():
            store.seed()
        c = Concierge(store=store, checkpoint_path="var/checkpoints.sqlite", trace_sink=TraceSink("var/traces.sqlite"))
        while (line := input("> ").strip()) not in ("", "quit"):
            t = c.send("cli", user, line)
            while t.interrupt:
                t = c.resume("cli", input(f"approve {t.interrupt}? [y/N] ").lower() == "y")
            print(t.reply)
    else:
        print(
            "usage: concierge {eval [--prompt v1]|gate [--write-baseline]|bench [--models a,b]|report DB|chat [user]}"
        )
