"""Command-line interface for the JSON-first training entrypoint."""
from __future__ import annotations

import argparse
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="train.py",
        description="Run a CLEAVE E/P training request or serial scratch matrix from JSON.",
    )
    parser.add_argument("--json", "--config", dest="config", type=Path, required=True,
                        help="Path to a single training request or matrix JSON")
    parser.add_argument("--plan-only", action="store_true", help="Expand JSON without loading models/assets")
    parser.add_argument("--only", nargs="+", help="Run/check selected matrix arm IDs")
    parser.add_argument("--smoke-steps", type=int, help="Use an isolated smoke output tree and this many updates")
    parser.add_argument(
        "--check", action="store_true",
        help="Validate configuration/assets and callable contracts without training",
    )
    return parser
