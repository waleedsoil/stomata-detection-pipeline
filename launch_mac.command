#!/bin/bash
set -e
cd "$(dirname "$0")"

echo "=================================================="
echo "  Stomata Studio -- macOS Launcher"
echo "=================================================="

if ! command -v python3 >/dev/null 2>&1; then
  echo "[Error] Python 3 was not found. Please install Python 3.9+ from python.org."
  read -p "Press Enter to exit..."
  exit 1
fi

if [ ! -d ".venv" ]; then
  echo "[Setup] Creating virtual environment (.venv)..."
  python3 -m venv .venv
fi

source .venv/bin/activate

if ! python -c "import streamlit, ultralytics" >/dev/null 2>&1; then
  echo "[Setup] Installing required packages from requirements.txt (first run only)..."
  python -m pip install --upgrade pip
  pip install -r requirements.txt
fi

echo "[Launch] Starting Stomata Studio in your browser..."
streamlit run app.py
