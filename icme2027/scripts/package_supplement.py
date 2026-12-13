"""Compatibility entry point for the paper build."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.research_assets.submission import build_package

if __name__ == "__main__":
    build_package()
