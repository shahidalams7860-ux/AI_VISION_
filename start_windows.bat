@echo off
setlocal EnableExtensions
cd /d "%~dp0"

title AI Vision Launcher

echo ==================================================
echo   AI Vision - Windows Setup ^& Launcher
echo ==================================================
echo.

if not exist "venv\Scripts\python.exe" (
    echo [1/4] Virtual environment not found. Creating Python 3.12 venv...
    py -3.12 -m venv venv 2>nul
    if errorlevel 1 (
        echo [WARN] "py -3.12" not found. Trying default "python"...
        python -m venv venv
        if errorlevel 1 (
            echo [ERROR] Failed to create virtual environment. Install Python 3.12 64-bit and retry.
            pause
            exit /b 1
        )
    )

    echo [2/4] Upgrading pip...
    venv\Scripts\python.exe -m pip install --upgrade pip

    where nvidia-smi >nul 2>&1
    if not errorlevel 1 (
        echo [3/4] NVIDIA GPU detected. Installing CUDA-enabled PyTorch ^(cu124^)...
        venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
    ) else (
        echo [3/4] No NVIDIA GPU detected via nvidia-smi. Using standard PyTorch wheels...
    )

    echo [4/4] Installing dependencies from requirements.txt...
    venv\Scripts\python.exe -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Dependency installation failed.
        pause
        exit /b 1
    )
    echo.
    echo Setup complete!
) else (
    echo [OK] Existing virtual environment found.
)

call "venv\Scripts\activate.bat"

echo.
echo Starting AI Vision server at http://localhost:8000 ...
echo Browser will open automatically once models finish loading.
echo Press CTRL+C in this window to stop the server.
echo.

start /b "" powershell -NoProfile -WindowStyle Hidden -Command "for ($i=0; $i -lt 90; $i++) { try { $r = Invoke-WebRequest -Uri 'http://localhost:8000/health' -UseBasicParsing -TimeoutSec 2; if ($r.StatusCode -eq 200) { Start-Process 'http://localhost:8000'; break } } catch {}; Start-Sleep -Seconds 1 }"

python main.py
if errorlevel 1 (
    echo.
    echo [ERROR] AI Vision server exited with an error.
    pause
)
