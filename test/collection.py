
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import json
import time
import subprocess
import os

try:
    import torch.cuda.nvtx as nvtx
    USE_NVTX = True
    print("NVTX")
except:
    USE_NVTX = False
    print("NVTX error")


class MetricsCollector:
    
    def __init__(self, model_name, device_id=0):
        self.model_name = model_name
        self.device_id = device_id
        self.samples = []
        
    def collect(self):
        """GPU metrics via nvidia-smi"""
        try:
            cmd = [
                'nvidia-smi',
                '--query-gpu=utilization.gpu,utilization.memory,temperature.gpu,power.draw,memory.used,clocks.sm,clocks.mem',
                '--format=csv,noheader,nounits',
                f'--id={self.device_id}'
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=5, shell=True)
            values = [float(v.strip()) for v in result.stdout.strip().split(',')]
            
            sample = {
                'timestamp': time.time(),
                'sm_util': values[0],
                'mem_util': values[1],
                'temp': values[2],
                'power': values[3],
                'mem_used_mb': values[4],
                'sm_clock_mhz': values[5],
                'mem_clock_mhz': values[6],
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
            print(f"{len(df)} samples to {filename}")
            return df
        return None


# ResNet Model
class ResNet(nn.Module):
    
    def __init__(self, num_classes=1000):
        super().__init__()
        
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        self.layer1 = self._make_layer(64, 128, 3, stride=1)
        self.layer2 = self._make_layer(128, 256, 4, stride=2)
        self.layer3 = self._make_layer(256, 512, 6, stride=2)
        self.layer4 = self._make_layer(512, 512, 3, stride=2)
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)
        
    def _make_layer(self, in_channels, out_channels, num_blocks, stride):
        layers = []
        layers.append(nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False))
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        
        for _ in range(num_blocks - 1):
            layers.append(nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False))
            layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.ReLU(inplace=True))
        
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


# Transformer Model
class Transformer(nn.Module):
    
    def __init__(self, vocab_size=30522, d_model=768, nhead=12, num_layers=12, num_classes=1000):
        super().__init__()
        
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_embedding = nn.Parameter(torch.randn(1, 512, d_model))
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=0.1,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.classifier = nn.Linear(d_model, num_classes)
        
    def forward(self, x):
        if USE_NVTX:
            nvtx.range_push("Transformer_Embedding")
        x = self.embedding(x)
        seq_len = x.size(1)
        x = x + self.pos_embedding[:, :seq_len, :]
        if USE_NVTX:
            nvtx.range_pop()
        
        if USE_NVTX:
            nvtx.range_push("Transformer_Encoder")
        x = self.transformer(x)
        if USE_NVTX:
            nvtx.range_pop()
        
        if USE_NVTX:
            nvtx.range_push("Transformer_Classifier")
        x = x.mean(dim=1)
        x = self.classifier(x)
        if USE_NVTX:
            nvtx.range_pop()
        
        return x


def train_model(model, data_loader, criterion, optimizer, num_epochs, collector, model_name):
    """Train model and collect metrics"""
    
    print(f"\n{'='*60}")
    print(f"Training {model_name}")
    print(f"{'='*60}")
    
    model.train()
    
    for epoch in range(num_epochs):
        if USE_NVTX:
            nvtx.range_push(f"Epoch_{epoch}")
        
        epoch_start = time.time()
        epoch_loss = 0.0
        
        for batch_idx, (inputs, labels) in enumerate(data_loader):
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
            
            collector.collect()
            
            if batch_idx % 10 == 0:
                print(f"  Epoch {epoch+1}/{num_epochs} Batch {batch_idx}/{len(data_loader)}: Loss={loss.item():.4f}")
        
        epoch_time = time.time() - epoch_start
        avg_loss = epoch_loss / len(data_loader)
        
        if USE_NVTX:
            nvtx.range_pop() 
        
        print(f"  Epoch {epoch+1} completed in {epoch_time:.2f}s, Avg Loss: {avg_loss:.4f}")
    
    print(f"✓ {model_name} training complete!")


def main():
    device = torch.device('cuda')
    print(f"Device: {torch.cuda.get_device_name(0)}")
    print(f"CUDA Version: {torch.version.cuda}")
    
    os.makedirs('traces', exist_ok=True)
    
    num_epochs = 5
    batch_size = 32
    num_batches = 50
    
    print("\n" + "="*60)
    print("RESNET TRACE COLLECTION")
    print("="*60)
    
    resnet_model = ResNet(num_classes=1000).to(device)
    resnet_optimizer = optim.SGD(resnet_model.parameters(), lr=0.01, momentum=0.9)
    resnet_criterion = nn.CrossEntropyLoss()
    
    resnet_data = [
        (torch.randn(3, 224, 224), torch.randint(0, 1000, (1,)).item())
        for _ in range(batch_size * num_batches)
    ]
    resnet_loader = torch.utils.data.DataLoader(resnet_data, batch_size=batch_size, shuffle=True)
    
    resnet_collector = MetricsCollector("ResNet")
    
    print("\nwarming up ResNet...")
    sample_images = torch.randn(batch_size, 3, 224, 224).cuda()
    for _ in range(10):
        _ = resnet_model(sample_images)
    torch.cuda.synchronize()
    
    train_model(resnet_model, resnet_loader, resnet_criterion, resnet_optimizer,
                num_epochs, resnet_collector, "ResNet")
    
    resnet_collector.save('traces/resnet_trace.csv')
    
    del resnet_model, resnet_optimizer
    torch.cuda.empty_cache()
    time.sleep(3)
    
    print("\n" + "="*60)
    print("TRANSFORMER TRACE COLLECTION")
    print("="*60)
    
    transformer_model = Transformer(vocab_size=30522, d_model=768, nhead=12, 
                                   num_layers=12, num_classes=1000).to(device)
    transformer_optimizer = optim.AdamW(transformer_model.parameters(), lr=1e-4)
    transformer_criterion = nn.CrossEntropyLoss()
    
    seq_length = 128
    transformer_data = [
        (torch.randint(0, 30522, (seq_length,)), torch.randint(0, 1000, (1,)).item())
        for _ in range(batch_size * num_batches)
    ]
    transformer_loader = torch.utils.data.DataLoader(transformer_data, batch_size=batch_size, shuffle=True)
    
    transformer_collector = MetricsCollector("Transformer")
    

    print("\nWarming up Transformer...")
    sample_tokens = torch.randint(0, 30522, (batch_size, seq_length)).cuda()
    for _ in range(10):
        _ = transformer_model(sample_tokens)
    torch.cuda.synchronize()
    
    train_model(transformer_model, transformer_loader, transformer_criterion, transformer_optimizer,
                num_epochs, transformer_collector, "Transformer")
    
    transformer_collector.save('traces/transformer_trace.csv')
    
    print("\n" + "="*60)
    print("TRACE COLLECTION COMPLETE")
    print("="*60)
    print(f"ResNet trace: traces/resnet_trace.csv")
    print(f"Transformer trace: traces/transformer_trace.csv")


if __name__ == "__main__":
    main()