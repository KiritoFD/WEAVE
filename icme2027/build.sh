#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python scripts/package_supplement.py
