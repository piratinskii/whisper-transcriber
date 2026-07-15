#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

if [ ! -d ".venv" ]; then
    echo "❌ Virtual environment not found."
    echo "   Run setup.command first!"
    read -p "Press Enter to exit..."
    exit 1
fi

source .venv/bin/activate
streamlit run app.py --server.headless true --browser.gatherUsageStats false
