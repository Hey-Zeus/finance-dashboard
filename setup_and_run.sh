#!/bin/bash
# setup_and_run.sh — One-time setup + launcher for finance_dashboard.py
# Usage: bash setup_and_run.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$SCRIPT_DIR/.venv"

echo "💳 Finance Dashboard"
echo "──────────────────────────────────────────"

# ── Create venv if it doesn't exist ─────────────────────────────────────────
if [ ! -d "$VENV_DIR" ]; then
  echo "→ Creating virtual environment..."
  python3 -m venv "$VENV_DIR"
fi

# ── Activate ─────────────────────────────────────────────────────────────────
source "$VENV_DIR/bin/activate"

# ── Install / upgrade dependencies ───────────────────────────────────────────
echo "→ Installing dependencies..."
pip install --quiet --upgrade pip
pip install --quiet \
  "streamlit>=1.35.0" \
  "pandas>=2.0.0" \
  "plotly>=5.20.0" \
  "statsmodels>=0.14.0" \
  "numpy>=1.26.0"

echo "→ Launching dashboard at http://localhost:8501"
echo "   Press Ctrl+C to stop."
echo "──────────────────────────────────────────"

# ── Run ──────────────────────────────────────────────────────────────────────
streamlit run "$SCRIPT_DIR/finance_dashboard.py" \
  --server.headless false \
  --browser.gatherUsageStats false
