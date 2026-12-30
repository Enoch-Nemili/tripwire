#!/usr/bin/env bash
# Sets Tripwire up and runs it.
#   bash run.sh          watch ten live days in a made-up world (about 3 minutes)
#   bash run.sh real     check the learner on 284,807 real payments (downloads about 150 MB)
#   bash run.sh test     the full test on five worlds (an hour or more)
set -euo pipefail
cd "$(dirname "$0")"
PY=""; for p in python3.12 python3.13 python3.11 python3.10 python3; do
  if command -v $p >/dev/null && $p -c 'import sys; sys.exit(sys.version_info < (3, 10))'; then PY=$p; break; fi; done
[[ -n "$PY" ]] || { echo "Python 3.10 or newer is needed. Install it with: brew install python@3.12"; exit 1; }
if [[ "$(uname -s)" == Darwin && ! -e /opt/homebrew/opt/libomp && ! -e /usr/local/opt/libomp ]]; then
  command -v brew >/dev/null || { echo "LightGBM needs one small library. Install Homebrew from brew.sh, then run this again."; exit 1; }
  echo "Installing libomp, which LightGBM needs on a Mac"; brew install -q libomp
fi
if [[ ! -f .venv/ready ]]; then echo "Setting up (once)"; "$PY" -m venv .venv; .venv/bin/pip install -q --upgrade pip; .venv/bin/pip install -q -e .; touch .venv/ready; fi
.venv/bin/tripwire "${1:-watch}"
