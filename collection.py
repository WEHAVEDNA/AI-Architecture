import argparse
import json
import os
import time
import threading

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

import pynvml

from models import (
    ResNet,
    Transformer,
    MLPClassifier,
    LSTMSequenceModel,
    GraphNet,
    ViT,
    USE_NVTX,
)

if USE_NVTX:
    import torch.cuda.nvtx as nvtx

try:
    import pynvml
    HAS_PYNVML = True
except Exception:
    HAS_PYNVML = False
    pynvml = None


class EnhancedMetricsCollector:

    def __init__(self, model_name, device_id=0, device=None):
        pynvml.nvmlInit()
        self.nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(device_id)

        self.model_name = model_name
        self.device_id = device_id
        self.device = device or torch.device(f"cuda:{device_id}")
        self.samples = []
        self.kernel_times = []

        self.start_event = torch.cuda.Event(enable_timing=True)
        self.end_event = torch.cuda.Event(enable_timing=True)
        self.current_phase = "idle"

        self._stop = False
        self._thread = threading.Thread(target=self._sampling_loop)
        self._thread.daemon = True
        self._thread.start()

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

    def _collect_gpu_metrics(self):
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
            kernel_file = filename.replace(".csv", "_kernels.csv")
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
        description="GPU trace collection for multiple models"
    )
    parser.add_argument(
        "model",
        nargs="?",
        choices=["resnet", "transformer", "mlp", "lstm", "gnn", "vit", "both", "all"],
        default="all",
    )
    parser.add_argument(
        "--profiling",
        action="store_true",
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

    os.makedirs("traces", exist_ok=True)

    num_epochs = 7
    batch_size = 32
    num_batches = 26

    choice = args.model

    def should_run(name):
        if choice == "all":
            return True
        if choice == "both":
            return name in ("ResNet", "Transformer")
        name_map = {
            "resnet": "ResNet",
            "transformer": "Transformer",
            "mlp": "MLP",
            "lstm": "LSTM",
            "gnn": "GNN",
            "vit": "ViT",
        }
        return name == name_map.get(choice, None)

    if should_run("ResNet"):
        print("\n" + "=" * 60)
        print("RESNET TRACE COLLECTION")
        print("=" * 60)

        resnet_model = ResNet(num_classes=1000).to(device)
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
            "ResNet", device_id=device_id, device=device
        )

        print("\nWarming up ResNet...")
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
            "ResNet",
        )

        resnet_collector.close()
        resnet_collector.save("traces/resnet_trace.csv")

        model_info = {
            "model_name": "ResNet",
            "architecture": "ResNet-50 inspired (no residual connections)",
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
        }
        with open("traces/resnet_info.json", "w") as f:
            json.dump(model_info, f, indent=2)

        del resnet_model, resnet_optimizer
        torch.cuda.empty_cache()
        time.sleep(3)

    if should_run("Transformer"):
        print("\n" + "=" * 60)
        print("TRANSFORMER TRACE COLLECTION")
        print("=" * 60)

        transformer_model = Transformer(
            vocab_size=30522,
            d_model=768,
            nhead=12,
            num_layers=12,
            num_classes=1000,
        ).to(device)
        transformer_optimizer = optim.AdamW(
            transformer_model.parameters(),
            lr=1e-4,
            weight_decay=0.01,
        )
        transformer_criterion = nn.CrossEntropyLoss()

        seq_length = 128
        transformer_data = [
            (
                torch.randint(0, 30522, (seq_length,)),
                torch.randint(0, 1000, (1,)).item(),
            )
            for _ in range(batch_size * num_batches)
        ]
        transformer_loader = torch.utils.data.DataLoader(
            transformer_data,
            batch_size=batch_size,
            shuffle=True,
            pin_memory=True,
            num_workers=4,
        )

        transformer_collector = EnhancedMetricsCollector(
            "Transformer", device_id=device_id, device=device
        )

        print("\nWarming up Transformer...")
        sample_tokens = torch.randint(
            0, 30522, (batch_size, seq_length), device=device
        )
        for _ in range(10):
            _ = transformer_model(sample_tokens)
        torch.cuda.synchronize()

        train_model(
            transformer_model,
            transformer_loader,
            transformer_criterion,
            transformer_optimizer,
            num_epochs,
            transformer_collector,
            "Transformer",
        )

        transformer_collector.close()
        transformer_collector.save("traces/transformer_trace.csv")

        model_info = {
            "model_name": "Transformer",
            "architecture": "BERT-Base inspired",
            "num_params": sum(
                p.numel() for p in transformer_model.parameters()
            ),
            "num_trainable_params": sum(
                p.numel()
                for p in transformer_model.parameters()
                if p.requires_grad
            ),
            "batch_size": batch_size,
            "num_epochs": num_epochs,
            "optimizer": "AdamW",
            "learning_rate": 1e-4,
            "seq_length": seq_length,
        }
        with open("traces/transformer_info.json", "w") as f:
            json.dump(model_info, f, indent=2)

        del transformer_model, transformer_optimizer
        torch.cuda.empty_cache()
        time.sleep(3)

    if should_run("MLP"):
        print("\n" + "=" * 60)
        print("MLP TRACE COLLECTION")
        print("=" * 60)

        input_dim = 1024
        mlp_model = MLPClassifier(input_dim=input_dim, num_classes=1000).to(device)
        mlp_optimizer = optim.AdamW(
            mlp_model.parameters(),
            lr=1e-3,
            weight_decay=1e-4,
        )
        mlp_criterion = nn.CrossEntropyLoss()

        mlp_data = [
            (
                torch.randn(input_dim),
                torch.randint(0, 1000, (1,)).item(),
            )
            for _ in range(batch_size * num_batches)
        ]
        mlp_loader = torch.utils.data.DataLoader(
            mlp_data,
            batch_size=batch_size,
            shuffle=True,
            pin_memory=True,
            num_workers=4,
        )

        mlp_collector = EnhancedMetricsCollector(
            "MLP", device_id=device_id, device=device
        )

        print("\nWarming up MLP...")
        sample_vecs = torch.randn(batch_size, input_dim, device=device)
        for _ in range(10):
            _ = mlp_model(sample_vecs)
        torch.cuda.synchronize()

        train_model(
            mlp_model,
            mlp_loader,
            mlp_criterion,
            mlp_optimizer,
            num_epochs,
            mlp_collector,
            "MLP",
        )

        mlp_collector.close()
        mlp_collector.save("traces/mlp_trace.csv")

        model_info = {
            "model_name": "MLP",
            "architecture": "3-layer MLP",
            "num_params": sum(p.numel() for p in mlp_model.parameters()),
            "num_trainable_params": sum(
                p.numel()
                for p in mlp_model.parameters()
                if p.requires_grad
            ),
            "batch_size": batch_size,
            "num_epochs": num_epochs,
            "optimizer": "AdamW",
            "learning_rate": 1e-3,
            "input_dim": input_dim,
        }
        with open("traces/mlp_info.json", "w") as f:
            json.dump(model_info, f, indent=2)

        del mlp_model, mlp_optimizer
        torch.cuda.empty_cache()
        time.sleep(3)

    if should_run("LSTM"):
        print("\n" + "=" * 60)
        print("LSTM TRACE COLLECTION")
        print("=" * 60)

        input_dim = 64
        seq_len = 128
        lstm_model = LSTMSequenceModel(
            input_dim=input_dim,
            hidden_dim=256,
            num_layers=2,
            num_classes=1000,
        ).to(device)
        lstm_optimizer = optim.AdamW(
            lstm_model.parameters(),
            lr=1e-3,
            weight_decay=1e-4,
        )
        lstm_criterion = nn.CrossEntropyLoss()

        lstm_data = [
            (
                torch.randn(seq_len, input_dim),
                torch.randint(0, 1000, (1,)).item(),
            )
            for _ in range(batch_size * num_batches)
        ]
        lstm_loader = torch.utils.data.DataLoader(
            lstm_data,
            batch_size=batch_size,
            shuffle=True,
            pin_memory=True,
            num_workers=4,
        )

        lstm_collector = EnhancedMetricsCollector(
            "LSTM", device_id=device_id, device=device
        )

        print("\nWarming up LSTM...")
        sample_seq = torch.randn(batch_size, seq_len, input_dim, device=device)
        for _ in range(10):
            _ = lstm_model(sample_seq)
        torch.cuda.synchronize()

        train_model(
            lstm_model,
            lstm_loader,
            lstm_criterion,
            lstm_optimizer,
            num_epochs,
            lstm_collector,
            "LSTM",
        )

        lstm_collector.close()
        lstm_collector.save("traces/lstm_trace.csv")

        model_info = {
            "model_name": "LSTM",
            "architecture": "2-layer LSTM",
            "num_params": sum(p.numel() for p in lstm_model.parameters()),
            "num_trainable_params": sum(
                p.numel()
                for p in lstm_model.parameters()
                if p.requires_grad
            ),
            "batch_size": batch_size,
            "num_epochs": num_epochs,
            "optimizer": "AdamW",
            "learning_rate": 1e-3,
            "seq_length": seq_len,
            "input_dim": input_dim,
        }
        with open("traces/lstm_info.json", "w") as f:
            json.dump(model_info, f, indent=2)

        del lstm_model, lstm_optimizer
        torch.cuda.empty_cache()
        time.sleep(3)

    if should_run("GNN"):
        print("\n" + "=" * 60)
        print("GNN TRACE COLLECTION")
        print("=" * 60)

        num_nodes = 64
        node_dim = 64
        gnn_model = GraphNet(
            num_nodes=num_nodes,
            in_feats=node_dim,
            hidden_dim=128,
            num_layers=3,
            num_classes=1000,
        ).to(device)
        gnn_optimizer = optim.AdamW(
            gnn_model.parameters(),
            lr=1e-3,
            weight_decay=1e-4,
        )
        gnn_criterion = nn.CrossEntropyLoss()

        gnn_data = [
            (
                torch.randn(num_nodes, node_dim),
                torch.randint(0, 1000, (1,)).item(),
            )
            for _ in range(batch_size * num_batches)
        ]
        gnn_loader = torch.utils.data.DataLoader(
            gnn_data,
            batch_size=batch_size,
            shuffle=True,
            pin_memory=True,
            num_workers=4,
        )

        gnn_collector = EnhancedMetricsCollector(
            "GNN", device_id=device_id, device=device
        )

        print("\nWarming up GNN...")
        sample_graph = torch.randn(batch_size, num_nodes, node_dim, device=device)
        for _ in range(10):
            _ = gnn_model(sample_graph)
        torch.cuda.synchronize()

        train_model(
            gnn_model,
            gnn_loader,
            gnn_criterion,
            gnn_optimizer,
            num_epochs,
            gnn_collector,
            "GNN",
        )

        gnn_collector.close()
        gnn_collector.save("traces/gnn_trace.csv")

        model_info = {
            "model_name": "GNN",
            "architecture": "Simple dense GraphConv net",
            "num_params": sum(p.numel() for p in gnn_model.parameters()),
            "num_trainable_params": sum(
                p.numel()
                for p in gnn_model.parameters()
                if p.requires_grad
            ),
            "batch_size": batch_size,
            "num_epochs": num_epochs,
            "optimizer": "AdamW",
            "learning_rate": 1e-3,
            "num_nodes": num_nodes,
            "node_dim": node_dim,
        }
        with open("traces/gnn_info.json", "w") as f:
            json.dump(model_info, f, indent=2)

        del gnn_model, gnn_optimizer
        torch.cuda.empty_cache()
        time.sleep(3)

    if should_run("ViT"):
        print("\n" + "=" * 60)
        print("VIT TRACE COLLECTION")
        print("=" * 60)

        vit_model = ViT(
            img_size=224,
            patch_size=16,
            in_chans=3,
            num_classes=1000,
            d_model=512,
            depth=6,
            nhead=8,
            mlp_ratio=4.0,
        ).to(device)
        vit_optimizer = optim.AdamW(
            vit_model.parameters(),
            lr=1e-4,
            weight_decay=0.01,
        )
        vit_criterion = nn.CrossEntropyLoss()

        vit_data = [
            (
                torch.randn(3, 224, 224),
                torch.randint(0, 1000, (1,)).item(),
            )
            for _ in range(batch_size * num_batches)
        ]
        vit_loader = torch.utils.data.DataLoader(
            vit_data,
            batch_size=batch_size,
            shuffle=True,
            pin_memory=True,
            num_workers=4,
        )

        vit_collector = EnhancedMetricsCollector(
            "ViT", device_id=device_id, device=device
        )

        print("\nWarming up ViT...")
        sample_images = torch.randn(batch_size, 3, 224, 224, device=device)
        for _ in range(10):
            _ = vit_model(sample_images)
        torch.cuda.synchronize()

        train_model(
            vit_model,
            vit_loader,
            vit_criterion,
            vit_optimizer,
            num_epochs,
            vit_collector,
            "ViT",
        )

        vit_collector.close()
        vit_collector.save("traces/vit_trace.csv")

        model_info = {
            "model_name": "ViT",
            "architecture": "Tiny Vision Transformer",
            "num_params": sum(p.numel() for p in vit_model.parameters()),
            "num_trainable_params": sum(
                p.numel()
                for p in vit_model.parameters()
                if p.requires_grad
            ),
            "batch_size": batch_size,
            "num_epochs": num_epochs,
            "optimizer": "AdamW",
            "learning_rate": 1e-4,
        }
        with open("traces/vit_info.json", "w") as f:
            json.dump(model_info, f, indent=2)

        del vit_model, vit_optimizer
        torch.cuda.empty_cache()
        time.sleep(3)

    print("\n" + "=" * 60)
    print("TRACE COLLECTION COMPLETE")
    print("=" * 60)
    for name in ["ResNet", "Transformer", "MLP", "LSTM", "GNN", "ViT"]:
        if should_run(name):
            key = name.lower()
            print(f"{name} trace: traces/{key}_trace.csv")
            print(f"{name} kernels: traces/{key}_trace_kernels.csv")
            print(f"{name} info: traces/{key}_info.json")
            if is_profiling:
                print(f"{name} Nsight trace: traces/{key}_nsight.nsys-rep")


if __name__ == "__main__":
    main()
