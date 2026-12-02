"""Load versioned config, prompt and catalogue from config/ (all tracked in git)."""

import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "config"


def _yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def load_config(path: Path | None = None) -> dict:
    cfg = _yaml(path or CONFIG_DIR / "concierge.yaml")
    if os.environ.get("CONCIERGE_KILL_SWITCH") == "1":
        cfg["kill_switch"] = True
    if os.environ.get("CONCIERGE_MONEY_ACTIONS") == "0":
        cfg["money_actions_enabled"] = False
    if v := os.environ.get("CONCIERGE_PROMPT_VERSION"):
        cfg["prompt_version"] = v
    return cfg


def load_prompt(version: str) -> dict:
    return _yaml(CONFIG_DIR / "prompts" / f"{version}.yaml")


def load_catalogue(path: Path | None = None) -> dict:
    return _yaml(path or CONFIG_DIR / "catalogue.yaml")
