#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if [ ! -f .env ]; then
  cp .env.example .env
  echo "Created .env — set TREASURY_WALLET and other keys."
fi

cd backend
python3 -m venv .venv 2>/dev/null || true
# shellcheck disable=SC1091
source .venv/bin/activate
pip install -q -r requirements.txt
echo "Starting RATTLESNAKE API on :8090 ..."
uvicorn main:app --reload --host 0.0.0.0 --port 8090
