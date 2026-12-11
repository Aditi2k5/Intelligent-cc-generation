#!/bin/zsh
set -e
cd "$(dirname "$0")"
if [[ ! -x ".venv/bin/python" ]]; then
  echo "Python environment is missing. Run setup first: ./setup_planetread.command"
  exit 1
fi
source .venv/bin/activate
echo "PlanetRead is starting at http://127.0.0.1:8000"
open "http://127.0.0.1:8000" 2>/dev/null || true
exec python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
