import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

try:
    import torch.cuda.nvtx as nvtx
    USE_NVTX = True
except Exception:
    USE_NVTX = False
    print("NVTX no")

print("torch.__version__:", torch.__version__)
print("torch.version.cuda:", torch.version.cuda)
print("cuda.is_available():", torch.cuda.is_available())
print("cuda.device_count():", torch.cuda.device_count())

if torch.cuda.is_available():
    print("Device 0:", torch.cuda.get_device_name(0))
else:
    print("CUDA NOT AVAILABLE")


class MetricsCollector:
    def __init__(self, model_name, device_id=0):
        self.model_name = model_name
        self.device_id = device_id
        self.samples = []

    def collect(self):
        try:
            cmd = [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,utilization.memory,temperature.gpu,"
                "power.draw,memory.used,memory.total,clocks.sm,clocks.mem",
                "--format=csv,noheader,nounits",
                f"--id={self.device_id}",
            ]

            # shell=False with list of args (correct usage)
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=5,
            )

            if result.returncode != 0:
                print(
                    f"[MetricsCollector] nvidia-smi failed (rc={result.returncode}): "
                    f"{result.stderr.strip()}"
                )
                return None

            stdout = result.stdout.strip()
            if not stdout:
                print("[MetricsCollector] nvidia-smi returned empty output")
                return None

            # Take the first line in case there are multiple
            line = stdout.splitlines()[0]
            parts = [p.strip() for p in line.split(",")]

            if len(parts) != 8:
                print(
                    f"[MetricsCollector] Unexpected nvidia-smi output, "
                    f"expected 8 fields, got {len(parts)}: {line}"
                )
                return None

            try:
                values = [float(v) for v in parts]
            except ValueError as e:
                print(f"[MetricsCollector] Failed to parse nvidia-smi values: {e}")
                return None

            sample = {
                "timestamp": time.time(),
                "sm_util": values[0],
                "mem_util": values[1],
                "temp": values[2],
                "power": values[3],
                "mem_used_mb": values[4],
                "mem_total_mb": values[5],
                "sm_clock_mhz": values[6],
                "mem_clock_mhz": values[7],
            }
            self.samples.append(sample)
            return sample
        except Exception as e:
            print(f"failed to collect metrics: {e}")
            return None

    def save(self, filename):
        if self.samples:
            df = pd.DataFrame(self.samples)
            df.to_csv(filename, index=False)
            print(f"✓ Saved {len(df)} samples to {filename}")
            return df
        return None


# ============ ResNet Model ============
class ResNet(nn.Module):
    def __init__(self, num_classes=1000):
        super().__init__()

        # Initial conv
        self.conv1 = nn.Conv2d(
            3, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # Residual blocks with bottleneck-style channels (no skip connections here)
        self.layer1 = self._make_layer(64, 256, 3, stride=1)
        self.layer2 = self._make_layer(256, 512, 4, stride=2)
        self.layer3 = self._make_layer(512, 1024, 6, stride=2)
        self.layer4 = self._make_layer(1024, 2048, 3, stride=2)

        # Classifier
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(2048, num_classes)

    def _make_layer(self, in_channels, out_channels, num_blocks, stride):
        layers = []

        # Bottleneck: 1x1 -> 3x3 -> 1x1
        mid_channels = out_channels // 4

        # First block with stride
        layers.extend(
            [
                nn.Conv2d(
                    in_channels, mid_channels, 1, 1, 0, bias=False
                ),
                nn.BatchNorm2d(mid_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(
                    mid_channels,
                    mid_channels,
                    3,
                    stride,
                    1,
                    bias=False,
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

        # Remaining blocks
        for _ in range(num_blocks - 1):
            layers.extend(
                [
                    nn.Conv2d(
                        out_channels,
                        mid_channels,
                        1,
                        1,
                        0,
                        bias=False,
                    ),
                    nn.BatchNorm2d(mid_channels),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(
                        mid_channels,
                        mid_channels,
                        3,
                        1,
                        1,
                        bias=False,
                    ),
                    nn.BatchNorm2d(mid_channels),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(
                        mid_channels,
                        out_channels,
                        1,
                        1,
                        0,
                        bias=False,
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


# ============ Transformer Model ============
class Transformer(nn.Module):
    """BERT-Base inspired Transformer"""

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

        # Layer normalization
        self.layer_norm = nn.LayerNorm(d_model)

        # Classifier head
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, x):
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


def train_model(model, data_loader, criterion, optimizer, num_epochs, collector, model_name):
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
            # Collect GPU metrics before batch
            collector.collect()

            if USE_NVTX:
                nvtx.range_push(f"Batch_{batch_idx}")

            inputs, labels = inputs.cuda(), labels.cuda()

            if USE_NVTX:
                nvtx.range_push("Forward")
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            if USE_NVTX:
                nvtx.range_pop()

            if USE_NVTX:
                nvtx.range_push("Backward")
            optimizer.zero_grad()
            loss.backward()
            if USE_NVTX:
                nvtx.range_pop()

            if USE_NVTX:
                nvtx.range_push("Optimizer")
            optimizer.step()
            if USE_NVTX:
                nvtx.range_pop()

            torch.cuda.synchronize()

            if USE_NVTX:
                nvtx.range_pop()

            epoch_loss += loss.item()

            # Collect GPU metrics after batch
            collector.collect()

            if batch_idx % 10 == 0:
                print(
                    f"  Epoch {epoch + 1}/{num_epochs} "
                    f"Batch {batch_idx}/{len(data_loader)}: Loss={loss.item():.4f}"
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
        description="Synthetic training + GPU trace collection for ResNet / Transformer"
    )
    parser.add_argument(
        "model",
        nargs="?",
        choices=["resnet", "transformer", "both"],
        default="both",
        help="Which model to run (default: both)",
    )
    parser.add_argument(
        "--profiling",
        action="store_true",
        help="Enable profiling mode (for Nsight Systems)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    is_profiling = (
        "NSYS_PROFILING_SESSION_ID" in os.environ or args.profiling
    )

    device = torch.device("cuda")
    print(f"Device: {torch.cuda.get_device_name(0)}")
    print(f"CUDA Version: {torch.version.cuda}")
    print(f"Profiling mode: {is_profiling}")

    os.makedirs("traces", exist_ok=True)

    num_epochs = 5
    batch_size = 8
    num_batches = 20

    model_to_run = args.model  # 'resnet', 'transformer', or 'both'

    # ============ ResNet ============
    if model_to_run in ("both", "resnet"):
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
        )

        resnet_collector = MetricsCollector("ResNet")

        print("\nWarming up ResNet...")
        sample_images = torch.randn(
            batch_size, 3, 224, 224
        ).cuda()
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

    # ============ Transformer ============
    if model_to_run in ("both", "transformer"):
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
        )

        transformer_collector = MetricsCollector("Transformer")

        print("\nWarming up Transformer...")
        sample_tokens = torch.randint(
            0, 30522, (batch_size, seq_length)
        ).cuda()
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

    print("\n" + "=" * 60)
    print("TRACE COLLECTION COMPLETE")
    print("=" * 60)
    if model_to_run in ("both", "resnet"):
        print("ResNet trace: traces/resnet_trace.csv")
        print("ResNet info: traces/resnet_info.json")
        if is_profiling:
            print("ResNet Nsight trace: traces/resnet_nsight.nsys-rep")
    if model_to_run in ("both", "transformer"):
        print("Transformer trace: traces/transformer_trace.csv")
        print("Transformer info: traces/transformer_info.json")
        if is_profiling:
            print("Transformer Nsight trace: traces/transformer_nsight.nsys-rep")


if __name__ == "__main__":
    main()
