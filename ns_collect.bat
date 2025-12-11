@echo off
SETLOCAL

SET "SCRIPT_DIR=%~dp0"

cd /d "%SCRIPT_DIR%"

SET "NSYS_PATH=C:\Program Files\NVIDIA Corporation\Nsight Systems 2025.6.1\target-windows-x64\nsys.exe"
SET "PYTHON=c:\Users\IHAVE\OneDrive\Documents\Architecture\venv\Scripts\python.exe"

IF NOT EXIST traces mkdir traces

echo ============================================================
echo PROFILING RESNET
echo ============================================================
echo.

"%NSYS_PATH%" profile ^
  --trace=cuda,nvtx ^
  --cuda-memory-usage=true ^
  --output=traces/resnet_nsight ^
  --force-overwrite=true ^
  --export=sqlite ^
  "%PYTHON%" "%SCRIPT_DIR%collect_traces.py" resnet --profiling

echo.
echo ResNet profiling complete!
echo.
timeout /t 3 >nul

echo ============================================================
echo PROFILING TRANSFORMER
echo ============================================================
echo.

"%NSYS_PATH%" profile ^
  --trace=cuda,nvtx ^
  --cuda-memory-usage=true ^
  --output=traces/transformer_nsight ^
  --force-overwrite=true ^
  --export=sqlite ^
  "%PYTHON%" "%SCRIPT_DIR%collect_traces.py" transformer --profiling

echo.
echo ============================================================
echo PROFILING COMPLETE!
echo ============================================================
echo.
echo Output files:
echo   - traces/resnet_nsight.nsys-rep
echo   - traces/resnet_nsight.sqlite
echo   - traces/transformer_nsight.nsys-rep
echo   - traces/transformer_nsight.sqlite
echo.
pause
