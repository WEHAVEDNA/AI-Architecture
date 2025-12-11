@echo off
SET NSYS="C:\Program Files\NVIDIA Corporation\Nsight Systems 2025.6.1\target-windows-x64\nsys.exe"
SET PYTHON=c:\Users\IHAVE\OneDrive\Documents\Architecture\venv\Scripts\python.exe

echo Profiling GNN only...
%NSYS% profile ^
  --trace=cuda,nvtx,cuDNN,cublas ^
  --gpu-metrics-device=all ^
  --cuda-memory-usage=true ^
  --output=gnn_detailed_trace ^
  --force-overwrite=true ^
  --export=sqlite ^
  %PYTHON% benchmark_gnn.py

echo GNN profiling complete: gnn_detailed_trace.nsys-rep
pause