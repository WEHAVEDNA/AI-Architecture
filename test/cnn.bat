@echo off
SET NSYS="C:\Program Files\NVIDIA Corporation\Nsight Systems 2025.6.1\target-windows-x64\nsys.exe"
SET PYTHON=c:\Users\IHAVE\OneDrive\Documents\Architecture\venv\Scripts\python.exe

echo Profiling CNN only...
%NSYS% profile ^
  --trace=cuda,nvtx,osrt,cudnn,cublas ^
  --gpu-metrics-device=all ^
  --cuda-memory-usage=true ^
  --output=cnn_detailed_trace ^
  --force-overwrite=true ^
  --export=sqlite ^
  %PYTHON% benchmark_cnn.py

echo CNN profiling complete: cnn_detailed_trace.nsys-rep
pause