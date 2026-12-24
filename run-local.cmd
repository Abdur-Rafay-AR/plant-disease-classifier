@echo off
setlocal
cd /d "%~dp0"

set "PYTHONPATH=%CD%\src;%PYTHONPATH%"
if exist "model\Plant_Disease_Detection.h5" (
    python -c "import tensorflow" >nul 2>nul
    if %errorlevel%==0 (
        python -m plant_classifier serve --open
        goto :eof
    )
    echo [Plant Disease Classifier] Model found, but TensorFlow is not installed in this Python env.
    echo [Plant Disease Classifier] Launching in --demo preview mode. Install .[tf] for live model inference.
) else (
    echo [Plant Disease Classifier] No model weights found. Launching in --demo preview mode.
)
python -m plant_classifier serve --demo --open
