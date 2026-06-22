#!/bin/bash
# ============================================================
#   XGBoost Roulette AI Prediction Service - Linux/Mac Start
#   Starting Python server on port 3030...
# ============================================================

echo "============================================================"
echo "  XGBoost Roulette AI Prediction Service"
echo "  Starting Python server on port 3030..."
echo "============================================================"
echo ""

# Check if Python is available
if command -v python3 &>/dev/null; then
    PYTHON=python3
elif command -v python &>/dev/null; then
    PYTHON=python
else
    echo "ERROR: Python not found! Please install Python 3.8+"
    exit 1
fi

echo "Using: $PYTHON"
$PYTHON --version

# Install dependencies (including 'requests' for the Supabase REST client)
echo ""
echo "Installing dependencies..."
$PYTHON -m pip install xgboost flask flask-cors numpy scikit-learn requests --quiet 2>/dev/null

# Load environment variables from the Next.js .env file (if present)
ENV_FILE="/home/z/my-project/.env"
if [ -f "$ENV_FILE" ]; then
    set -a
    # shellcheck disable=SC1090
    source "$ENV_FILE"
    set +a
    echo ""
    echo "Loaded env from $ENV_FILE"
    if [ -n "$NEXT_PUBLIC_SUPABASE_URL" ]; then
        echo "  → NEXT_PUBLIC_SUPABASE_URL is set → will use ONLINE Supabase learning DB"
    else
        echo "  → NEXT_PUBLIC_SUPABASE_URL is empty → will use local SQLite learning DB"
    fi
else
    echo "WARNING: $ENV_FILE not found — using local SQLite"
fi

# Start the server
echo ""
echo "Starting XGBoost Server..."
echo ""
echo "============================================================"
echo "  Server URL: http://localhost:3030"
echo "  Add this URL to Settings → Server URL in the app"
echo "============================================================"
echo ""

cd "$(dirname "$0")"
$PYTHON index.py
