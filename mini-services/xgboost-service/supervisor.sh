#!/bin/bash
# ============================================================
#  XGBoost Service Supervisor — auto-restart on crash
# ============================================================
# Sources the Next.js .env file so the Python service can pick up
# NEXT_PUBLIC_SUPABASE_URL and NEXT_PUBLIC_SUPABASE_ANON_KEY. When both
# are present, the service will record its learning data (miss/hit
# patterns, session summaries, cross-session rules, consecutive miss
# counter) into the ONLINE Supabase database instead of the local
# SQLite file at data/learning.db.
# ============================================================

cd /home/z/my-project/mini-services/xgboost-service

# .env is now loaded by Python itself (index.py has a built-in dotenv
# loader). We no longer source it from bash to avoid issues with passwords
# that contain special shell characters like $ ` " ' \ etc.
ENV_FILE="/home/z/my-project/.env"
if [ -f "$ENV_FILE" ]; then
    echo "[$(date)] .env found at $ENV_FILE (Python will load it automatically)"
else
    echo "[$(date)] WARNING: $ENV_FILE not found — using local SQLite"
fi

# Make sure dependencies are installed (use requirements.txt if present)
# Prefer Python 3.11/3.12/3.13 — avoid 3.14+/beta (no wheels for numpy/xgboost)
PYTHON_BIN="python3"
if command -v python3.12 >/dev/null 2>&1; then
    PYTHON_BIN="python3.12"
elif command -v python3.11 >/dev/null 2>&1; then
    PYTHON_BIN="python3.11"
elif command -v python3.13 >/dev/null 2>&1; then
    PYTHON_BIN="python3.13"
fi

if [ -f "requirements.txt" ]; then
    $PYTHON_BIN -m pip install -r requirements.txt --quiet 2>/dev/null || \
        $PYTHON_BIN -m pip install -r requirements.txt --quiet 2>/dev/null
else
    $PYTHON_BIN -m pip install requests psycopg2-binary --quiet 2>/dev/null
fi

while true; do
    echo "[$(date)] Starting XGBoost service with $PYTHON_BIN..."
    $PYTHON_BIN index.py
    EXIT_CODE=$?
    echo "[$(date)] XGBoost service exited with code $EXIT_CODE, restarting in 2s..."
    sleep 2
done
