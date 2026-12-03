"""Render the isolated R6.1 E-factorial continuation Pareto plots."""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eval.reporting.r6_continuation import main


if __name__ == "__main__":
    main()
