#!/usr/bin/env bash
# Usage: scripts/submit_round.sh N
# Copies rounds/roundN/solution.py to the root solution.py, then runs the
# official test and submits it with submit.py (config.py must be filled in).
set -euo pipefail
cd "$(dirname "$0")/.."
round="${1:?usage: scripts/submit_round.sh ROUND_NUMBER}"
source_file="rounds/round${round}/solution.py"
[ -f "$source_file" ] || { echo "ERROR: $source_file not found" >&2; exit 1; }
cp "$source_file" solution.py
echo "solution.py <- $source_file"
if [ -x .venv/bin/python ]; then
    PYTHONPATH=src .venv/bin/python submit.py
else
    PYTHONPATH=src uv run python submit.py
fi
