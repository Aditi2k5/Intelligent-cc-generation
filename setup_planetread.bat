@echo off
cd /d "%~dp0"
where python >nul 2>nul || (echo Install Python 3.10+ first.& exit /b 1)
python -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -r backend\requirements.txt
rem requirements.txt installs CPU PyTorch; switch to the CUDA build when an NVIDIA GPU is present.
where nvidia-smi >nul 2>nul && python -m pip install torch==2.4.1+cu121 torchvision==0.19.1+cu121 torchaudio==2.4.1+cu121 --index-url https://download.pytorch.org/whl/cu121
if not exist .env copy backend\.env.example .env
echo Setup complete. Add OPENAI_API_KEY and HF_TOKEN to .env, then run run_planetread.bat
