import argparse
import json
import os
import subprocess
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

import pynvml
import threading


try:
    import torch.cuda.nvtx as nvtx
    USE_NVTX = True
except Exception:
    USE_NVTX = False
    print("NVTX no")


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
        self.current_phase = None

        self._stop = False
        self._thread = threading.Thread(target=self._sampling_loop)
        self._thread.daemon = True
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
            time.sleep(0.01)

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

class ResNet(nn.Module):
    def __init__(self, num_classes=1000):
        super().__init__()

        self.conv1 = nn.Conv2d(
            3, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(64, 256, 3, stride=1)
        self.layer2 = self._make_layer(256, 512, 4, stride=2)
        self.layer3 = self._make_layer(512, 1024, 6, stride=2)
        self.layer4 = self._make_layer(1024, 2048, 3, stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(2048, num_classes)

    def _make_layer(self, in_channels, out_channels, num_blocks, stride):
        layers = []
        mid_channels = out_channels // 4

        layers.extend(
            [
                nn.Conv2d(in_channels, mid_channels, 1, 1, 0, bias=False),
                nn.BatchNorm2d(mid_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(
                    mid_channels, mid_channels, 3, stride, 1, bias=False
                ),
                nn.BatchNorm2d(mid_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(
                    mid_channels, out_channels, 1, 1, 0, bias=False
                ),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            ]
        )

        for _ in range(num_blocks - 1):
            layers.extend(
                [
                    nn.Conv2d(
                        out_channels, mid_channels, 1, 1, 0, bias=False
                    ),
                    nn.BatchNorm2d(mid_channels),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(
                        mid_channels, mid_channels, 3, 1, 1, bias=False
                    ),
                    nn.BatchNorm2d(mid_channels),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(
                        mid_channels, out_channels, 1, 1, 0, bias=False
                    ),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                ]
            )

        return nn.Sequential(*layers)

    def forward(self, x):
        if USE_NVTX:
            nvtx.range_push("ResNet_Stem")
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        if USE_NVTX:
            nvtx.range_pop()

        if USE_NVTX:
            nvtx.range_push("ResNet_Layer1")
        x = self.layer1(x)
        if USE_NVTX:
            nvtx.range_pop()

        if USE_NVTX:
            nvtx.range_push("ResNet_Layer2")
        x = self.layer2(x)
        if USE_NVTX:
            nvtx.range_pop()

        if USE_NVTX:
            nvtx.range_push("ResNet_Layer3")
        x = self.layer3(x)
        if USE_NVTX:
            nvtx.range_pop()

        if USE_NVTX:
            nvtx.range_push("ResNet_Layer4")
        x = self.layer4(x)
        if USE_NVTX:
            nvtx.range_pop()

        if USE_NVTX:
            nvtx.range_push("ResNet_Classifier")
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        if USE_NVTX:
            nvtx.range_pop()

        return x

class Transformer(nn.Module):
    def __init__(
        self,
        vocab_size=30522,
        d_model=768,
        nhead=12,
        num_layers=12,
        num_classes=1000,
    ):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_embedding = nn.Parameter(torch.randn(1, 512, d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )

        self.layer_norm = nn.LayerNorm(d_model)

        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, x):
        # x: (B, seq_len)
        if USE_NVTX:
            nvtx.range_push("Transformer_Embedding")
        batch_size, seq_len = x.shape
        x = self.embedding(x)
        x = x + self.pos_embedding[:, :seq_len, :]
        if USE_NVTX:
            nvtx.range_pop()

        if USE_NVTX:
            nvtx.range_push("Transformer_Encoder")
        x = self.transformer(x)
        if USE_NVTX:
            nvtx.range_pop()

        if USE_NVTX:
            nvtx.range_push("Transformer_Pooling")
        x = self.layer_norm(x)
        x = x.mean(dim=1)
        if USE_NVTX:
            nvtx.range_pop()

        if USE_NVTX:
            nvtx.range_push("Transformer_Classifier")
        x = self.classifier(x)
        if USE_NVTX:
            nvtx.range_pop()

        return x

class MLPClassifier(nn.Module):
    def __init__(self, input_dim=1024, num_classes=1000):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 2048),
            nn.ReLU(inplace=True),
            nn.Linear(2048, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        # x: (B, input_dim)
        if USE_NVTX:
            nvtx.range_push("MLP")
        out = self.net(x)
        if USE_NVTX:
            nvtx.range_pop()
        return out

class LSTMSequenceModel(nn.Module):
    def __init__(self, input_dim=64, hidden_dim=256, num_layers=2, num_classes=1000):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        # x: (B, seq_len, input_dim)
        if USE_NVTX:
            nvtx.range_push("LSTM")
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = self.fc(out)
        if USE_NVTX:
            nvtx.range_pop()
        return out


class GraphConv(nn.Module):
    def __init__(self, in_feats, out_feats):
        super().__init__()
        self.lin = nn.Linear(in_feats, out_feats)

    def forward(self, x, adj):
        # x: (B, N, F), adj: (N, N)
        h = torch.matmul(adj, x)  # (B, N, F)
        return self.lin(h)


class GraphNet(nn.Module):
    def __init__(self, num_nodes=64, in_feats=64, hidden_dim=128, num_layers=3, num_classes=1000):
        super().__init__()
        self.num_nodes = num_nodes

        adj = torch.ones(num_nodes, num_nodes)
        adj = adj / adj.sum(dim=1, keepdim=True)
        self.register_buffer("adj", adj)

        layers = []
        in_f = in_feats
        for _ in range(num_layers):
            layers.append(GraphConv(in_f, hidden_dim))
            layers.append(nn.ReLU(inplace=True))
            in_f = hidden_dim
        self.gnn = nn.Sequential(*layers)

        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        # x: (B, N, F)
        if USE_NVTX:
            nvtx.range_push("GNN")
        h = x
        for layer in self.gnn:
            if isinstance(layer, GraphConv):
                h = layer(h, self.adj)
            else:
                h = layer(h)
        h = h.mean(dim=1) 
        out = self.classifier(h)
        if USE_NVTX:
            nvtx.range_pop()
        return out


class ViT(nn.Module):
    def __init__(
        self,
        img_size=224,
        patch_size=16,
        in_chans=3,
        num_classes=1000,
        d_model=768,
        depth=6,
        nhead=12,
        mlp_ratio=4.0,
    ):
        super().__init__()
        assert img_size % patch_size == 0
        num_patches = (img_size // patch_size) ** 2
        self.patch_size = patch_size

        self.patch_embed = nn.Conv2d(
            in_chans,
            d_model,
            kernel_size=patch_size,
            stride=patch_size,
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches + 1, d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=int(d_model * mlp_ratio),
            dropout=0.1,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)

        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x):
        # x: (B, 3, H, W)
        if USE_NVTX:
            nvtx.range_push("ViT_PatchEmbed")
        x = self.patch_embed(x)  # (B, d_model, H', W')
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)  # (B, num_patches, d_model)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed[:, : x.size(1), :]
        if USE_NVTX:
            nvtx.range_pop()

        if USE_NVTX:
            nvtx.range_push("ViT_Encoder")
        x = self.transformer(x)
        if USE_NVTX:
            nvtx.range_pop()

        if USE_NVTX:
            nvtx.range_push("ViT_Head")
        x = self.norm(x[:, 0])
        x = self.head(x)
        if USE_NVTX:
            nvtx.range_pop()

        return x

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

    num_epochs = 5
    batch_size = 8
    num_batches = 20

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
