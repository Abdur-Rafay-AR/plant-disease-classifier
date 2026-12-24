@echo off
setlocal
cd /d "%~dp0"

set "PY=python"
if exist ".venv\Scripts\python.exe" (
    set "PY=.venv\Scripts\python.exe"
)

set "PYTHONPATH=%CD%\src;%PYTHONPATH%"
if exist "model\Plant_Disease_Detection.h5" (
    "%PY%" -c "import tensorflow" >nul 2>nul
    if %errorlevel%==0 (
        "%PY%" -m plant_classifier serve --open
        goto :eof
    )
    "%PY%" -c "import torch, h5py" >nul 2>nul
    if %errorlevel%==0 (
        "%PY%" -m plant_classifier serve --open
        goto :eof
    )
    echo [Plant Disease Classifier] Model found, but neither TensorFlow nor PyTorch+h5py is available in %PY%.
    echo [Plant Disease Classifier] Launching in --demo preview mode. Install .[torch] or .[tf] for live inference.
) else (
    echo [Plant Disease Classifier] No model weights found. Launching in --demo preview mode.
)
"%PY%" -m plant_classifier serve --demo --open
