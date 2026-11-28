#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
mkdir -p runs/paper_evidence_r3/s1/logs
if tmux has-session -t cleave-r3-s1b 2>/dev/null; then
    echo 'Existing cleave-r3-s1b session; inspect before starting another.' >&2
    exit 1
fi
if pgrep -f '^python3 .*exp.paper_evidence.(same150|matched_one|stats_s1|scoring|report_s1)' >/dev/null; then
    echo 'Existing evidence worker; refusing duplicate.' >&2
    exit 1
fi
tmux new-session -d -s cleave-r3-s1b -c "$PWD" 'bash exp/paper_evidence/run_s1.sh > runs/paper_evidence_r3/s1/logs/session.log 2>&1; rc=$?; echo "$rc" > runs/paper_evidence_r3/s1/exit_code; exec bash'
tmux list-sessions
