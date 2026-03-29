@echo off
setlocal enabledelayedexpansion
title AirRAG-V2 Setup

:: ============================================================
:: Config
:: ============================================================
set VENV_NAME=openrag2
set PYTHON_MIN_VER=3.11
set MIN_DISK_GB=15
set OLLAMA_MODEL=qwen3.5:4b
set LOG_FILE=setup.log

:: Clear log
echo AirRAG-V2 Setup Log - %date% %time% > %LOG_FILE%

echo.
echo ============================================================
echo    AirRAG-V2 Setup
echo ============================================================
echo.

:: ============================================================
:: PRE-CHECK 1: Correct directory
:: ============================================================
if not exist "requirements.txt" (
    echo [ERROR] requirements.txt not found.
    echo         Run this script from the AirRag-v2 project folder.
    echo         Example: cd D:\AirRAG-V2 ^&^& setup.bat
    echo [ERROR] Wrong directory >> %LOG_FILE%
    pause
    exit /b 1
)
if not exist "ui\app.py" (
    echo [ERROR] ui\app.py not found. Are you in the AirRag-v2 folder?
    echo [ERROR] Wrong directory >> %LOG_FILE%
    pause
    exit /b 1
)

:: ============================================================
:: PRE-CHECK 2: Python installed
:: ============================================================
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python not found.
    echo         Install Python 3.11+ from https://www.python.org/downloads/
    echo         IMPORTANT: Check "Add Python to PATH" during installation.
    echo [ERROR] Python not found >> %LOG_FILE%
    pause
    exit /b 1
)

:: Get Python version
for /f "tokens=2 delims= " %%v in ('python --version 2^>^&1') do set PYVER=%%v
echo [OK] Python %PYVER% found
echo [OK] Python %PYVER% >> %LOG_FILE%

:: Check Python version >= 3.11
for /f "tokens=1,2 delims=." %%a in ("%PYVER%") do (
    set PY_MAJOR=%%a
    set PY_MINOR=%%b
)
if !PY_MAJOR! LSS 3 (
    echo [ERROR] Python 3.11+ required. You have %PYVER%.
    echo         Download from https://www.python.org/downloads/
    echo [ERROR] Python too old: %PYVER% >> %LOG_FILE%
    pause
    exit /b 1
)
if !PY_MAJOR! EQU 3 if !PY_MINOR! LSS 11 (
    echo [ERROR] Python 3.11+ required. You have %PYVER%.
    echo         Download from https://www.python.org/downloads/
    echo [ERROR] Python too old: %PYVER% >> %LOG_FILE%
    pause
    exit /b 1
)

:: ============================================================
:: PRE-CHECK 3: Disk space
:: ============================================================
for /f "tokens=3" %%a in ('dir /-c "%~dp0" ^| findstr "bytes free"') do set FREE_BYTES=%%a
set /a FREE_GB=!FREE_BYTES:~0,-9! 2>nul
if !FREE_GB! LSS %MIN_DISK_GB% (
    echo [WARNING] Low disk space: ~!FREE_GB! GB free. Need at least %MIN_DISK_GB% GB.
    echo          Setup may fail if space runs out.
    echo [WARNING] Low disk: !FREE_GB! GB >> %LOG_FILE%
) else (
    echo [OK] Disk space: ~!FREE_GB! GB free
    echo [OK] Disk space: !FREE_GB! GB >> %LOG_FILE%
)

:: ============================================================
:: PRE-CHECK 4: NVIDIA GPU
:: ============================================================
set HAS_GPU=0
set CUDA_URL=https://download.pytorch.org/whl/cpu

nvidia-smi >nul 2>&1
if errorlevel 1 (
    echo [WARNING] No NVIDIA GPU detected. Will use CPU-only mode ^(slower^).
    echo          To enable GPU: install NVIDIA drivers from https://www.nvidia.com/drivers
    echo [WARNING] No GPU >> %LOG_FILE%
) else (
    set HAS_GPU=1
    :: Get GPU name
    for /f "tokens=*" %%g in ('nvidia-smi --query-gpu=name --format=csv,noheader 2^>nul') do set GPU_NAME=%%g
    echo [OK] GPU: !GPU_NAME!
    echo [OK] GPU: !GPU_NAME! >> %LOG_FILE%

    :: Detect CUDA version
    set CUDA_VER=unknown
    for /f "tokens=9 delims= " %%c in ('nvidia-smi 2^>nul ^| findstr "CUDA Version"') do set CUDA_VER=%%c

    if "!CUDA_VER!"=="unknown" (
        echo [WARNING] Could not detect CUDA version. Defaulting to CUDA 12.1.
        set CUDA_URL=https://download.pytorch.org/whl/cu121
        echo [WARNING] CUDA version unknown, defaulting cu121 >> %LOG_FILE%
    ) else (
        echo [OK] CUDA Version: !CUDA_VER!
        echo [OK] CUDA: !CUDA_VER! >> %LOG_FILE%

        :: Map CUDA version to PyTorch index URL
        set CUDA_URL=https://download.pytorch.org/whl/cu121

        echo !CUDA_VER! | findstr /b "12.8 12.9 13" >nul 2>&1 && set CUDA_URL=https://download.pytorch.org/whl/cu128
        echo !CUDA_VER! | findstr /b "12.4 12.5 12.6 12.7" >nul 2>&1 && set CUDA_URL=https://download.pytorch.org/whl/cu124
        echo !CUDA_VER! | findstr /b "12.1 12.2 12.3" >nul 2>&1 && set CUDA_URL=https://download.pytorch.org/whl/cu121
        echo !CUDA_VER! | findstr /b "11" >nul 2>&1 && set CUDA_URL=https://download.pytorch.org/whl/cu118

        echo [OK] PyTorch index: !CUDA_URL!
        echo [OK] PyTorch URL: !CUDA_URL! >> %LOG_FILE%
    )
)

:: ============================================================
:: STEP 1: Create virtual environment
:: ============================================================
echo.
if exist "%VENV_NAME%\Scripts\python.exe" (
    :: Venv exists — test if it works
    call %VENV_NAME%\Scripts\activate.bat >nul 2>&1
    python -c "import sys; print(sys.prefix)" >nul 2>&1
    if errorlevel 1 (
        echo [WARNING] Existing venv '%VENV_NAME%' is broken. Recreating...
        rmdir /s /q %VENV_NAME% >nul 2>&1
        echo [WARNING] Broken venv recreated >> %LOG_FILE%
        goto :create_venv
    ) else (
        echo [OK] Virtual environment '%VENV_NAME%' already exists
        echo [OK] Venv exists >> %LOG_FILE%
    )
    goto :skip_venv
)

:create_venv
echo [STEP 1/7] Creating virtual environment '%VENV_NAME%'...
python -m venv %VENV_NAME%
if errorlevel 1 (
    echo [ERROR] Failed to create virtual environment.
    echo [ERROR] Venv creation failed >> %LOG_FILE%
    pause
    exit /b 1
)
echo [OK] Virtual environment created
echo [OK] Venv created >> %LOG_FILE%

:skip_venv

:: Activate
call %VENV_NAME%\Scripts\activate.bat

:: ============================================================
:: STEP 2: Upgrade pip
:: ============================================================
echo.
echo [STEP 2/7] Upgrading pip...
python -m pip install --upgrade pip setuptools wheel --quiet >nul 2>&1
if errorlevel 1 (
    echo [WARNING] pip upgrade had issues. Continuing...
    echo [WARNING] pip upgrade issues >> %LOG_FILE%
) else (
    echo [OK] pip upgraded
    echo [OK] pip upgraded >> %LOG_FILE%
)

:: ============================================================
:: STEP 3: Install PyTorch
:: ============================================================
echo.
echo [STEP 3/7] Installing PyTorch...

:: Check if already installed with CUDA
python -c "import torch; assert torch.cuda.is_available(); print('ok')" >nul 2>&1
if not errorlevel 1 (
    echo [OK] PyTorch already installed with CUDA support
    echo [OK] PyTorch already installed >> %LOG_FILE%
    goto :skip_torch
)

:: Check if installed at all
python -c "import torch" >nul 2>&1
if not errorlevel 1 (
    echo [INFO] PyTorch installed but no CUDA. Reinstalling with GPU support...
    pip uninstall torch torchvision -y --quiet >nul 2>&1
)

echo          Downloading from !CUDA_URL! (this may take a few minutes)...
pip install torch torchvision --index-url !CUDA_URL! 2>>%LOG_FILE%
if errorlevel 1 (
    echo [WARNING] PyTorch install failed. Retrying...
    pip install torch torchvision --index-url !CUDA_URL! 2>>%LOG_FILE%
    if errorlevel 1 (
        echo [ERROR] PyTorch installation failed twice.
        echo         Try manually: pip install torch torchvision --index-url !CUDA_URL!
        echo [ERROR] PyTorch install failed >> %LOG_FILE%
        pause
        exit /b 1
    )
)
echo [OK] PyTorch installed
echo [OK] PyTorch installed >> %LOG_FILE%

:skip_torch

:: ============================================================
:: STEP 4: Verify CUDA
:: ============================================================
echo.
echo [STEP 4/7] Verifying GPU access...
python -c "import torch; gpu=torch.cuda.is_available(); name=torch.cuda.get_device_name(0) if gpu else 'none'; print(f'CUDA={gpu} GPU={name}')" 2>nul
python -c "import torch; exit(0 if torch.cuda.is_available() else 1)" 2>nul
if errorlevel 1 (
    if !HAS_GPU! EQU 1 (
        echo [WARNING] GPU detected by nvidia-smi but PyTorch cannot access it.
        echo          This usually means CUDA version mismatch.
        echo          App will run on CPU ^(slower^).
        echo [WARNING] CUDA mismatch >> %LOG_FILE%
    ) else (
        echo [OK] Running in CPU-only mode
        echo [OK] CPU-only mode >> %LOG_FILE%
    )
) else (
    echo [OK] GPU acceleration active
    echo [OK] GPU active >> %LOG_FILE%
)

:: ============================================================
:: STEP 5: Install dependencies
:: ============================================================
echo.
echo [STEP 5/7] Installing dependencies (this may take 5-10 minutes)...

pip install -r requirements.txt 2>>%LOG_FILE%
if errorlevel 1 (
    echo [WARNING] Some packages failed. Retrying...
    pip install -r requirements.txt 2>>%LOG_FILE%
    if errorlevel 1 (
        echo [ERROR] Dependency installation failed.
        echo         Check %LOG_FILE% for details.
        echo         Common fix: pip install -r requirements.txt --verbose
        echo [ERROR] Deps install failed >> %LOG_FILE%
        pause
        exit /b 1
    )
)
echo [OK] All dependencies installed
echo [OK] Deps installed >> %LOG_FILE%

:: ============================================================
:: STEP 6: Download AI models
:: ============================================================
echo.
echo [STEP 6/7] Downloading AI models (one-time, ~4 GB)...
set HF_HUB_DISABLE_SYMLINKS_WARNING=1

echo          [1/3] Embedder (BAAI/bge-m3)...
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-m3')" >nul 2>&1
if errorlevel 1 (
    echo [WARNING] Embedder download failed.
    echo          Possible fixes:
    echo            - Check internet: python -c "import urllib.request; print(urllib.request.urlopen('https://huggingface.co').status)"
    echo            - Enable Developer Mode: Settings ^> System ^> For developers ^> ON
    echo            - Model will retry download on first app launch.
    echo [WARNING] Embedder download failed >> %LOG_FILE%
) else (
    echo [OK] Embedder model ready
    echo [OK] Embedder downloaded >> %LOG_FILE%
)

echo          [2/3] Reranker (BAAI/bge-reranker-v2-m3)...
python -c "from sentence_transformers import CrossEncoder; CrossEncoder('BAAI/bge-reranker-v2-m3')" >nul 2>&1
if errorlevel 1 (
    echo [WARNING] Reranker download failed. Will retry on first app launch.
    echo [WARNING] Reranker download failed >> %LOG_FILE%
) else (
    echo [OK] Reranker model ready
    echo [OK] Reranker downloaded >> %LOG_FILE%
)

echo          [3/3] Whisper STT (Systran/faster-whisper-small)...
python -c "from faster_whisper.utils import download_model; download_model('small')" >nul 2>&1
if errorlevel 1 (
    echo [WARNING] Whisper model download failed. Will download on first voice message.
    echo [WARNING] Whisper download failed >> %LOG_FILE%
) else (
    echo [OK] Whisper model ready
    echo [OK] Whisper downloaded >> %LOG_FILE%
)

:: ============================================================
:: STEP 7: Check Ollama
:: ============================================================
echo.
echo [STEP 7/7] Checking Ollama...

curl -s http://localhost:11434/api/tags >nul 2>&1
if errorlevel 1 (
    :: Check if ollama command exists but server isn't running
    ollama --version >nul 2>&1
    if errorlevel 1 (
        echo [WARNING] Ollama not installed.
        echo          Download from: https://ollama.com/download
        echo          After install, run: ollama pull %OLLAMA_MODEL%
        echo [WARNING] Ollama not installed >> %LOG_FILE%
    ) else (
        echo [WARNING] Ollama installed but not running.
        echo          Start it with: ollama serve
        echo          Then pull a model: ollama pull %OLLAMA_MODEL%
        echo [WARNING] Ollama not running >> %LOG_FILE%
    )
) else (
    echo [OK] Ollama is running
    echo [OK] Ollama running >> %LOG_FILE%

    :: Check if model is pulled
    ollama list 2>nul | findstr /i "%OLLAMA_MODEL%" >nul 2>&1
    if errorlevel 1 (
        echo          Pulling model %OLLAMA_MODEL%...
        ollama pull %OLLAMA_MODEL%
        if errorlevel 1 (
            echo [WARNING] Failed to pull model. Run manually: ollama pull %OLLAMA_MODEL%
            echo [WARNING] Model pull failed >> %LOG_FILE%
        ) else (
            echo [OK] Model %OLLAMA_MODEL% ready
            echo [OK] Model pulled >> %LOG_FILE%
        )
    ) else (
        echo [OK] Model %OLLAMA_MODEL% available
        echo [OK] Model available >> %LOG_FILE%
    )
)

:: ============================================================
:: Create run.bat
:: ============================================================
echo @echo off > run.bat
echo title AirRAG-V2 >> run.bat
echo call %VENV_NAME%\Scripts\activate.bat >> run.bat
echo set PYTHONPATH=src >> run.bat
echo set HF_HUB_DISABLE_SYMLINKS_WARNING=1 >> run.bat
echo echo Starting AirRAG-V2... >> run.bat
echo echo Open http://localhost:7860 in your browser >> run.bat
echo python ui/app.py >> run.bat
echo pause >> run.bat

:: ============================================================
:: Summary
:: ============================================================
echo.
echo ============================================================
echo    Setup Complete!
echo ============================================================
echo.
echo    To start AirRAG:
echo.
echo       Double-click 'run.bat'
echo       OR
echo       %VENV_NAME%\Scripts\activate
echo       set PYTHONPATH=src
echo       python ui/app.py
echo.
echo    Then open http://localhost:7860 in your browser.
echo.
echo    Full log saved to: %LOG_FILE%
echo ============================================================
echo.
pause
