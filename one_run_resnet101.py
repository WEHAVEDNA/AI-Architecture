import argparse
import json
import os
from pathlib import Path
import time
import threading

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

try:
    import pynvml
    HAS_PYNVML = True
except Exception:
    HAS_PYNVML = False
    pynvml = None

from models import ResNet101, USE_NVTX

if USE_NVTX:
    import torch.cuda.nvtx as nvtx


class EnhancedMetricsCollector:

    def __init__(self, model_name, device_id=0, device=None):
        self.model_name = model_name
        self.device_id = device_id
        self.device = device or torch.device(f"cuda:{device_id}")
        self.samples = []
        self.kernel_times = []

        self.start_event = torch.cuda.Event(enable_timing=True)
        self.end_event = torch.cuda.Event(enable_timing=True)
        self.current_phase = "idle"

        self.use_nvml = False
        self.nvml_handle = None

        if HAS_PYNVML:
            try:
                pynvml.nvmlInit()
                self.nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(device_id)
                self.use_nvml = True
                print(f"[Metrics] Using NVML for GPU metrics on device {device_id}")
            except Exception as e:
                print(f"[Metrics] NVML init failed: {e}")
        else:
            print("[Metrics] pynvml not available")

        self._stop = False
        self._thread = threading.Thread(target=self._sampling_loop, daemon=True)
        self._thread.start()

    def _sampling_loop(self):
        while not self._stop:
            metrics = self._collect_gpu_metrics()
            if metrics:
                self.samples.append({
                    "timestamp": time.time(),
                    "model": self.model_name,
                    "device_id": self.device_id,
                    "phase": self.current_phase,
                    **metrics,
                })
            time.sleep(0.001)

    def close(self):
        self._stop = True
        self._thread.join()
        if self.use_nvml and pynvml is not None:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass

    def _collect_gpu_metrics(self):
        if not self.use_nvml or self.nvml_handle is None:
            return None

        try:
            util = pynvml.nvmlDeviceGetUtilizationRates(self.nvml_handle)
            mem = pynvml.nvmlDeviceGetMemoryInfo(self.nvml_handle)
            temp = pynvml.nvmlDeviceGetTemperature(
                self.nvml_handle, pynvml.NVML_TEMPERATURE_GPU
            )
            power = pynvml.nvmlDeviceGetPowerUsage(self.nvml_handle) / 1000.0  # W
            sm_clock = pynvml.nvmlDeviceGetClockInfo(
                self.nvml_handle, pynvml.NVML_CLOCK_SM
            )
            mem_clock = pynvml.nvmlDeviceGetClockInfo(
                self.nvml_handle, pynvml.NVML_CLOCK_MEM
            )

            return {
                "sm_util": float(util.gpu),
                "mem_util": float(util.memory),
                "temp": float(temp),
                "power": float(power),
                "mem_used_mb": float(mem.used / 1024**2),
                "mem_total_mb": float(mem.total / 1024**2),
                "sm_clock_mhz": float(sm_clock),
                "mem_clock_mhz": float(mem_clock),
            }
        except Exception as e:
            print(f"failed to collect metrics: {e}")
            return None

    def start_phase(self, phase_name):
        self.current_phase = phase_name
        self.start_event.record()

    def end_phase(self, batch_idx, phase_name):
        self.end_event.record()
        torch.cuda.synchronize()
        elapsed_ms = self.start_event.elapsed_time(self.end_event)

        self.kernel_times.append(
            {
                "timestamp": time.time(),
                "model": self.model_name,
                "device_id": self.device_id,
                "batch_idx": batch_idx,
                "phase": phase_name,
                "duration_ms": elapsed_ms,
            }
        )

        metrics = self._collect_gpu_metrics()
        if metrics:
            sample = {
                "timestamp": time.time(),
                "model": self.model_name,
                "device_id": self.device_id,
                "batch_idx": batch_idx,
                "phase": phase_name,
                "kernel_time_ms": elapsed_ms,
                **metrics,
            }
            self.samples.append(sample)

        return elapsed_ms

    def save(self, filename):
        saved_any = False

        if self.samples:
            df = pd.DataFrame(self.samples)
            df.to_csv(filename, index=False)
            print(f"Saved {len(df)} samples to {filename}")
            saved_any = True

        if self.kernel_times:
            kernel_df = pd.DataFrame(self.kernel_times)
            kernel_file = str(Path(filename).with_name(
                Path(filename).stem + "_kernels.csv"
            ))
            kernel_df.to_csv(kernel_file, index=False)
            print(f"Saved {len(kernel_df)} kernel timings to {kernel_file}")
            saved_any = True

        if not saved_any:
            print(f"No samples collected, nothing saved for {self.model_name}")

        return saved_any


def train_model(
    model,
    data_loader,
    criterion,
    optimizer,
    num_epochs,
    collector: EnhancedMetricsCollector,
    model_name,
):
    print(f"\n{'=' * 60}")
    print(f"Training {model_name}")
    print(f"{'=' * 60}")

    model.train()

    for epoch in range(num_epochs):
        if USE_NVTX:
            nvtx.range_push(f"Epoch_{epoch}")

        epoch_start = time.time()
        epoch_loss = 0.0

        for batch_idx, (inputs, labels) in enumerate(data_loader):
            if USE_NVTX:
                nvtx.range_push(f"Batch_{batch_idx}")

            inputs = inputs.to(collector.device, non_blocking=True)
            labels = labels.to(collector.device, non_blocking=True)

            # FORWARD
            collector.start_phase("forward")
            if USE_NVTX:
                nvtx.range_push("Forward")
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            if USE_NVTX:
                nvtx.range_pop()
            fwd_ms = collector.end_phase(batch_idx, "forward")

            # BACKWARD
            collector.start_phase("backward")
            if USE_NVTX:
                nvtx.range_push("Backward")
            optimizer.zero_grad()
            loss.backward()
            if USE_NVTX:
                nvtx.range_pop()
            bwd_ms = collector.end_phase(batch_idx, "backward")

            # OPTIMIZER
            collector.start_phase("optimizer")
            if USE_NVTX:
                nvtx.range_push("Optimizer")
            optimizer.step()
            if USE_NVTX:
                nvtx.range_pop()
            opt_ms = collector.end_phase(batch_idx, "optimizer")

            if USE_NVTX:
                nvtx.range_pop()

            epoch_loss += loss.item()

            if batch_idx % 10 == 0:
                print(
                    f"  Epoch {epoch + 1}/{num_epochs} "
                    f"Batch {batch_idx}/{len(data_loader)}: "
                    f"Loss={loss.item():.4f} "
                    f"(Fwd={fwd_ms:.2f}ms, Bwd={bwd_ms:.2f}ms, Opt={opt_ms:.2f}ms)"
                )

        epoch_time = time.time() - epoch_start
        avg_loss = epoch_loss / len(data_loader)

        if USE_NVTX:
            nvtx.range_pop()

        print(
            f"  Epoch {epoch + 1} completed in {epoch_time:.2f}s, "
            f"Avg Loss: {avg_loss:.4f}"
        )

    print(f"✓ {model_name} training complete!")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Single-run GPU trace collection for ResNet-101"
    )
    parser.add_argument(
        "--profiling",
        action="store_true",
        help="Enable profiling mode (also enabled if NSYS_PROFILING_SESSION_ID is set)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    is_profiling = (
        "NSYS_PROFILING_SESSION_ID" in os.environ or args.profiling
    )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")

    device_id = 0
    device = torch.device(f"cuda:{device_id}")

    print("torch.__version__:", torch.__version__)
    print("torch.version.cuda:", torch.version.cuda)
    print("cuda.is_available():", torch.cuda.is_available())
    print("cuda.device_count():", torch.cuda.device_count())
    print(f"Device {device_id}:", torch.cuda.get_device_name(device_id))
    print(f"Profiling mode: {is_profiling}")

    base_dir = Path("traces") / "resnet101_test"
    base_dir.mkdir(parents=True, exist_ok=True)

    num_epochs = 5
    batch_size = 12
    num_batches = 20

    print("\n" + "=" * 60)
    print("RESNET-101 TEST TRACE COLLECTION")
    print("=" * 60)

    # Use the ResNet101 variant from models.py
    resnet_model = ResNet101(num_classes=1000).to(device)

    resnet_optimizer = optim.SGD(
        resnet_model.parameters(),
        lr=0.01,
        momentum=0.9,
        weight_decay=1e-4,
    )
    resnet_criterion = nn.CrossEntropyLoss()

    resnet_data = [
        (
            torch.randn(3, 224, 224),
            torch.randint(0, 1000, (1,)).item(),
        )
        for _ in range(batch_size * num_batches)
    ]
    resnet_loader = torch.utils.data.DataLoader(
        resnet_data,
        batch_size=batch_size,
        shuffle=True,
        pin_memory=True,
        num_workers=4,
    )

    resnet_collector = EnhancedMetricsCollector(
        "ResNet-101", device_id=device_id, device=device
    )

    print("\nWarming up ResNet-101...")
    sample_images = torch.randn(
        batch_size, 3, 224, 224, device=device
    )
    for _ in range(10):
        _ = resnet_model(sample_images)
    torch.cuda.synchronize()

    train_model(
        resnet_model,
        resnet_loader,
        resnet_criterion,
        resnet_optimizer,
        num_epochs,
        resnet_collector,
        "ResNet-101",
    )

    resnet_collector.close()

    trace_file = base_dir / "resnet101_trace.csv"
    resnet_collector.save(str(trace_file))

    model_info = {
        "model_name": "ResNet-101",
        "architecture": "ResNet-101 (3, 4, 23, 3 bottleneck blocks)",
        "num_params": sum(p.numel() for p in resnet_model.parameters()),
        "num_trainable_params": sum(
            p.numel()
            for p in resnet_model.parameters()
            if p.requires_grad
        ),
        "batch_size": batch_size,
        "num_epochs": num_epochs,
        "optimizer": "SGD",
        "learning_rate": 0.01,
        "input_shape": "(3, 224, 224)",
    }
    info_file = base_dir / "resnet101_info.json"
    with open(info_file, "w") as f:
        json.dump(model_info, f, indent=2)

    del resnet_model, resnet_optimizer
    torch.cuda.empty_cache()
    time.sleep(3)

    print("\n" + "=" * 60)
    print("RESNET-101 TEST TRACE COLLECTION COMPLETE")
    print("=" * 60)
    print(f"ResNet-101 trace: {trace_file}")
    print(f"ResNet-101 kernels: {trace_file.with_name(trace_file.stem + '_kernels.csv')}")
    print(f"ResNet-101 info: {info_file}")
    if is_profiling:
        print(
            "ResNet-101 Nsight trace: "
            + str(base_dir / "resnet101_nsight.nsys-rep")
        )


if __name__ == "__main__":
    main()
