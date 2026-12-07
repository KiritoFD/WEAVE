#!/bin/bash
set -euo pipefail
exec /opt/conda/envs/cu121/bin/python -u "$(dirname "$0")/python.py" "$@"
