#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

echo "========================================"
echo "  Whisper Transcriber — Setup"
echo "========================================"
echo ""

if ! command -v python3 &>/dev/null; then
    echo "❌ python3 not found. Install it via: brew install python"
    read -p "Press Enter to exit..."
    exit 1
fi

if ! command -v ffmpeg &>/dev/null; then
    echo "⚠️  ffmpeg not found. Installing via Homebrew..."
    brew install ffmpeg
fi

echo "📦 Creating virtual environment..."
python3 -m venv .venv

echo "📦 Activating virtual environment..."
source .venv/bin/activate

echo "📦 Upgrading pip..."
pip install --upgrade pip

echo "📦 Installing dependencies (this may take a few minutes)..."
pip install -r requirements.txt

echo ""
echo "========================================"
echo "  ✅ Setup complete!"
echo "  Double-click 'Transcriber.command' to run."
echo "========================================"
echo ""
read -p "Press Enter to close..."
