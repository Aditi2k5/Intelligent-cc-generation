#!/bin/zsh
set -e
cd "$(dirname "$0")"
command -v python3 >/dev/null || { echo "Install Python 3.10+ first."; exit 1; }
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -r backend/requirements.txt
if [[ ! -f .env ]]; then cp backend/.env.example .env; echo "Created .env. Add OPENAI_API_KEY and HF_TOKEN, then rerun this setup."; exit 0; fi
echo "PlanetRead setup complete. Run ./run_planetread.command"
