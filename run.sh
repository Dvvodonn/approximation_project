#!/usr/bin/env bash
# One-shot launcher: creates a venv, installs deps, and starts the dashboard.
set -e
cd "$(dirname "$0")"

if [ ! -d ".venv" ]; then
  python3 -m venv .venv
fi

# shellcheck disable=SC1091
source .venv/bin/activate
pip install --upgrade pip >/dev/null
pip install -r requirements.txt
streamlit run app.py
