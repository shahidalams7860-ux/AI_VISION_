#!/usr/bin/env bash
set -e

cd "$(dirname "$0")"

echo "=================================================="
echo "  AI Vision - macOS Setup & Launcher"
echo "=================================================="
echo ""

find_python() {
    for candidate in \
        "python3.12" \
        "/opt/homebrew/bin/python3.12" \
        "/usr/local/bin/python3.12" \
        "/Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12" \
        "python3"; do
        if command -v "$candidate" >/dev/null 2>&1; then
            echo "$candidate"
            return 0
        elif [ -x "$candidate" ]; then
            echo "$candidate"
            return 0
        fi
    done
    return 1
}

if [ ! -x "venv/bin/python" ]; then
    PYTHON_BIN="$(find_python || true)"
    if [ -z "$PYTHON_BIN" ]; then
        echo "[ERROR] Python 3.12 (or python3) not found. Please install Python 3.12 first."
        read -r -p "Press Enter to exit..."
        exit 1
    fi

    echo "[1/3] Virtual environment not found. Creating venv with: $PYTHON_BIN"
    "$PYTHON_BIN" -m venv venv

    echo "[2/3] Upgrading pip..."
    ./venv/bin/python -m pip install --upgrade pip

    echo "[3/3] Installing dependencies from requirements.txt..."
    ./venv/bin/python -m pip install -r requirements.txt
    echo ""
    echo "Setup complete!"
else
    echo "[OK] Existing virtual environment found."
fi

# shellcheck disable=SC1091
source "venv/bin/activate"

echo ""
echo "Starting AI Vision server at http://localhost:8000 ..."
echo "Browser will open automatically once models finish loading."
echo "Press CTRL+C in this window to stop the server."
echo ""

(
    for _ in $(seq 1 90); do
        if curl -sf "http://localhost:8000/health" >/dev/null 2>&1; then
            if [ -d "/Applications/Google Chrome.app" ]; then
                open -a "Google Chrome" "http://localhost:8000" 2>/dev/null || open "http://localhost:8000"
            else
                open "http://localhost:8000"
            fi
            exit 0
        fi
        sleep 1
    done
) &
BROWSER_WAITER_PID=$!

cleanup() {
    kill "$BROWSER_WAITER_PID" >/dev/null 2>&1 || true
}
trap cleanup EXIT INT TERM

python main.py
