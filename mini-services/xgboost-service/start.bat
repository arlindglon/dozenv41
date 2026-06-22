@echo off
setlocal enabledelayedexpansion
echo ============================================================
echo   XGBoost Roulette AI Prediction Service
echo   Starting Python server on port 3030...
echo ============================================================
echo.

REM ============================================================
REM  FIND A COMPATIBLE PYTHON (3.11 / 3.12 / 3.13 only)
REM ============================================================
REM  Python 3.14+ and beta versions do NOT have pre-built wheels for
REM  numpy / xgboost / scikit-learn. We MUST use a stable version.
REM ============================================================

set "PYTHON="
set "PYTHON_VER="

REM 1) Manual override
if defined PYTHON_PATH (
    if exist "%PYTHON_PATH%" (
        set "PYTHON=%PYTHON_PATH%"
        for /f "tokens=*" %%v in ('"%PYTHON_PATH%" -c "import sys;print('%d.%d'%sys.version_info[:2])" 2^>nul') do set "PYTHON_VER=%%v"
    )
)

REM 2-4) Try py launcher with specific versions
if "%PYTHON%"=="" (
    where py >nul 2>&1
    if !errorlevel! equ 0 (
        for %%V in (3.12 3.11 3.13) do (
            if "!PYTHON!"=="" (
                py -%%V -c "import sys" >nul 2>&1
                if !errorlevel! equ 0 (
                    set "PYTHON=py -%%V"
                    set "PYTHON_VER=%%V"
                )
            )
        )
    )
)

REM 5) Fallback
if "%PYTHON%"=="" (
    where python >nul 2>&1
    if !errorlevel! equ 0 (
        set "PYTHON=python"
        for /f "tokens=*" %%v in ('python -c "import sys;print('%%d.%%d'%%sys.version_info[:2])" 2^>nul') do set "PYTHON_VER=%%v"
    ) else (
        where python3 >nul 2>&1
        if !errorlevel! equ 0 (
            set "PYTHON=python3"
            for /f "tokens=*" %%v in ('python3 -c "import sys;print('%%d.%%d'%%sys.version_info[:2])" 2^>nul') do set "PYTHON_VER=%%v"
        )
    )
)

if "%PYTHON%"=="" (
    echo [ERROR] Python not found!
    echo.
    echo Please install PYTHON 3.12 (stable) from:
    echo   https://www.python.org/downloads/release/python-3120/
    echo.
    echo IMPORTANT: During installation, CHECK:
    echo   [x] "Add Python to PATH"
    echo   [x] "Add Python to environment variables"
    echo.
    echo Python 3.14+ / beta versions do NOT have pre-built wheels for
    echo numpy / xgboost / scikit-learn and will fail to install.
    echo.
    pause
    exit /b 1
)

echo Using: %PYTHON%
%PYTHON% --version
echo.

REM ---- Check version compatibility ----
set "VER_OK=0"
for %%V in (3.11 3.12 3.13) do (
    if "%PYTHON_VER%"=="%%V" set "VER_OK=1"
)

if "%VER_OK%"=="0" (
    echo ============================================================
    echo  [WARNING] Incompatible Python version: %PYTHON_VER%
    echo ============================================================
    echo.
    echo  numpy / xgboost / scikit-learn do NOT have pre-built wheels
    echo  for Python %PYTHON_VER%. Install will likely FAIL.
    echo.
    echo  SOLUTION: Install Python 3.12 (stable) from:
    echo    https://www.python.org/downloads/release/python-3120/
    echo.
    pause
)

REM ---- Install dependencies ----
echo Installing dependencies (using requirements.txt)...
cd /d "%~dp0"
%PYTHON% -m pip install --upgrade pip --quiet
%PYTHON% -m pip install -r requirements.txt --only-binary :all: --quiet
if !errorlevel! neq 0 (
    echo [WARN] --only-binary failed. Retrying with normal install...
    %PYTHON% -m pip install -r requirements.txt --quiet
)
echo.

REM ---- .env is loaded by Python itself (no batch parsing needed) ----
REM  index.py has a built-in dotenv loader that reads ../../.env directly.
REM  This avoids issues with passwords containing special chars like @ ? / +.
set "ENV_FILE=%~dp0..\..\.env"
if exist "%ENV_FILE%" (
    echo .env found at %ENV_FILE% ^(Python will load it automatically^)
) else (
    echo WARNING: %ENV_FILE% not found ^— using local SQLite
)
echo.

REM ---- Start the server ----
echo Starting XGBoost Server...
echo.
echo ============================================================
echo   Server URL: http://localhost:3030
echo   Add this URL to Settings ^> Server URL in the app
echo ============================================================
echo.

%PYTHON% index.py

pause
