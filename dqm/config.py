"""Load YAML settings and turn configured paths into absolute paths."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent  # the repo folder


def load_config(name="pipeline.yaml"):
    with open(ROOT / "config" / name, encoding="utf-8") as f:
        return yaml.safe_load(f)


def path(cfg, key):
    return ROOT / cfg["paths"][key]
