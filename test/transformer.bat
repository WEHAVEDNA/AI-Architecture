@echo off
SET NSYS="C:\Program Files\NVIDIA Corporation\Nsight Systems 2025.6.1\target-windows-x64\nsys.exe"
SET PYTHON=c:\Users\IHAVE\OneDrive\Documents\Architecture\venv\Scripts\python.exe

echo Profiling Transformer only...
%NSYS% profile ^
  --trace=cuda,nvtx,osrt,cudnn,cublas ^
  --gpu-metrics-device=all ^
  --cuda-memory-usage=true ^
  --output=transformer_detailed_trace ^
  --force-overwrite=true ^
  --export=sqlite ^
  %PYTHON% benchmark_transformer.py

echo Transformer profiling complete: transformer_detailed_trace.nsys-rep
pause