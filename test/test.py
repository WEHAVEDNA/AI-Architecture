import torch
import torch.nn as nn
import torch.optim as optim
import pynvml
import time
import json
from datetime import datetime

from torch_geometric.nn import GCNConv
from torch_geometric.data import Data

class GCN(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.conv3 = GCNConv(hidden_channels, out_channels)
        
    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index).relu()
        x = self.conv2(x, edge_index).relu()
        x = self.conv3(x, edge_index)
        return x

def create_graph_data(num_nodes=10000, num_features=128, num_edges=50000):
    """Create synthetic graph data"""
    x = torch.randn(num_nodes, num_features)
    edge_index = torch.randint(0, num_nodes, (2, num_edges))
    y = torch.randint(0, 10, (num_nodes,))
    return Data(x=x, edge_index=edge_index, y=y)

class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        self.layer1 = self._make_layer(64, 128, 3)
        self.layer2 = self._make_layer(128, 256, 4)
        self.layer3 = self._make_layer(256, 512, 6)
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)
        
    def _make_layer(self, in_channels, out_channels, num_blocks):
        layers = []
        layers.append(nn.Conv2d(in_channels, out_channels, 3, stride=2, padding=1))
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        
        for _ in range(num_blocks - 1):
            layers.append(nn.Conv2d(out_channels, out_channels, 3, padding=1))
            layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.ReLU(inplace=True))
        
        return nn.Sequential(*layers)
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

class SimpleTransformer(nn.Module):
    def __init__(self, vocab_size=30000, d_model=768, nhead=12, num_layers=12, num_classes=10):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_embedding = nn.Parameter(torch.randn(1, 512, d_model))
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=nhead, 
            dim_feedforward=d_model*4,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.classifier = nn.Linear(d_model, num_classes)
        
    def forward(self, x):
        x = self.embedding(x)
        x = x + self.pos_embedding[:, :x.size(1), :]
        x = self.transformer(x)
        x = x.mean(dim=1)  # global average pooling
        x = self.classifier(x)
        return x

import subprocess

class GPUMonitor:
    def __init__(self, device_id=0):
        self.device_id = device_id
        self.metrics_history = []
        print("nvidia-smi for GPU monitoring")
        
    def get_metrics(self):
        try:
            cmd = [
                'nvidia-smi',
                '--query-gpu=utilization.gpu,utilization.memory,temperature.gpu,power.draw,memory.used,memory.total',
                '--format=csv,noheader,nounits',
                f'--id={self.device_id}'
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=5, shell=True)
            values = [v.strip() for v in result.stdout.strip().split(',')]
            
            return {
                'timestamp': time.time(),
                'gpu_util': float(values[0]),
                'mem_util': float(values[1]),
                'temp': float(values[2]),
                'power': float(values[3]),
                'mem_used_gb': float(values[4]) / 1024,
                'mem_total_gb': float(values[5]) / 1024
            }
        except Exception as e:
            print(f"nvidia-smi failed: {e}")
            return {
                'timestamp': time.time(),
                'gpu_util': 0,
                'mem_util': 0,
                'temp': 0,
                'power': 0,
                'mem_used_gb': 0,
                'mem_total_gb': 0
            }
    
    def log_metrics(self):
        metrics = self.get_metrics()
        self.metrics_history.append(metrics)
        return metrics
    
    def save_metrics(self, filename):
        with open(filename, 'w') as f:
            json.dump(self.metrics_history, f, indent=2)
    
    def shutdown(self):
        pass

# ============ Training Function ============
def train_model(model, data_loader, criterion, optimizer, num_epochs, monitor, model_name):

    print(f"\n{'='*60}")
    print(f"Training {model_name}")
    print(f"{'='*60}")
    
    model.train()
    epoch_times = []
    
    for epoch in range(num_epochs):
        epoch_start = time.time()
        total_loss = 0
        
        for batch_idx, batch_data in enumerate(data_loader):
            optimizer.zero_grad()
            
            if model_name == "GNN":
                batch_data = batch_data.to('cuda')
                output = model(batch_data.x, batch_data.edge_index)
                loss = criterion(output, batch_data.y)
            elif model_name == "CNN":
                images, labels = batch_data
                images, labels = images.cuda(), labels.cuda()
                output = model(images)
                loss = criterion(output, labels)
            elif model_name == "Transformer":
                inputs, labels = batch_data
                inputs, labels = inputs.cuda(), labels.cuda()
                output = model(inputs)
                loss = criterion(output, labels)
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            # metrics every 10 batches
            if batch_idx % 10 == 0:
                metrics = monitor.log_metrics()
                print(f"Epoch {epoch+1}/{num_epochs} Batch {batch_idx}: "
                      f"Loss={loss.item():.4f} GPU={metrics['gpu_util']}% "
                      f"Temp={metrics['temp']}°C Power={metrics['power']:.1f}W")
        
        epoch_time = time.time() - epoch_start
        epoch_times.append(epoch_time)
        avg_loss = total_loss / len(data_loader)
        
        print(f"Epoch {epoch+1} completed in {epoch_time:.2f}s, Avg Loss: {avg_loss:.4f}")
    
    return epoch_times

def run_benchmark():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    num_epochs = 5
    batch_size = 32
    
    results = {}
    
    print("\n" + "="*60)
    print("Preparing GNN")
    print("="*60)
    
    gnn_model = GCN(in_channels=128, hidden_channels=256, out_channels=10).to(device)
    gnn_optimizer = optim.Adam(gnn_model.parameters(), lr=0.01)
    gnn_criterion = nn.CrossEntropyLoss()
    
    graph_data = [create_graph_data() for _ in range(batch_size * 10)]
    from torch_geometric.loader import DataLoader as GeoDataLoader
    gnn_loader = GeoDataLoader(graph_data, batch_size=batch_size, shuffle=True)
    
    gnn_monitor = GPUMonitor()
    
    print("GNN Warmup...")
    sample_batch = next(iter(gnn_loader)).to(device)
    for _ in range(5):
        _ = gnn_model(sample_batch.x, sample_batch.edge_index)
    torch.cuda.synchronize()
    
    # Training
    gnn_times = train_model(gnn_model, gnn_loader, gnn_criterion, gnn_optimizer, 
                            num_epochs, gnn_monitor, "GNN")
    
    gnn_monitor.save_metrics('gnn_metrics.json')
    results['GNN'] = {
        'epoch_times': gnn_times,
        'avg_time': sum(gnn_times) / len(gnn_times),
        'metrics_file': 'gnn_metrics.json'
    }
    gnn_monitor.shutdown()
    
    # GPU memory
    del gnn_model, gnn_optimizer
    torch.cuda.empty_cache()
    time.sleep(2)
    
    print("\n" + "="*60)
    print("Preparing CNN")
    print("="*60)
    
    cnn_model = SimpleCNN(num_classes=10).to(device)
    cnn_optimizer = optim.Adam(cnn_model.parameters(), lr=0.001)
    cnn_criterion = nn.CrossEntropyLoss()
    
    cnn_data = [(torch.randn(3, 224, 224), torch.randint(0, 10, (1,)).item()) 
                for _ in range(batch_size * 10)]
    cnn_loader = torch.utils.data.DataLoader(cnn_data, batch_size=batch_size, shuffle=True)
    
    cnn_monitor = GPUMonitor()
    
    print("CNN Warmup...")
    sample_images = torch.randn(batch_size, 3, 224, 224).cuda()
    for _ in range(5):
        _ = cnn_model(sample_images)
    torch.cuda.synchronize()
    
    cnn_times = train_model(cnn_model, cnn_loader, cnn_criterion, cnn_optimizer,
                            num_epochs, cnn_monitor, "CNN")
    
    cnn_monitor.save_metrics('cnn_metrics.json')
    results['CNN'] = {
        'epoch_times': cnn_times,
        'avg_time': sum(cnn_times) / len(cnn_times),
        'metrics_file': 'cnn_metrics.json'
    }
    cnn_monitor.shutdown()
    
    del cnn_model, cnn_optimizer
    torch.cuda.empty_cache()
    time.sleep(2)
    
    print("\n" + "="*60)
    print("Preparing Transformer")
    print("="*60)
    
    transformer_model = SimpleTransformer(num_classes=10).to(device)
    transformer_optimizer = optim.Adam(transformer_model.parameters(), lr=0.0001)
    transformer_criterion = nn.CrossEntropyLoss()
    
    seq_length = 128
    transformer_data = [(torch.randint(0, 30000, (seq_length,)), torch.randint(0, 10, (1,)).item())
                        for _ in range(batch_size * 10)]
    transformer_loader = torch.utils.data.DataLoader(transformer_data, batch_size=batch_size, shuffle=True)
    
    transformer_monitor = GPUMonitor()
    
    print("Transformer Warmup...")
    sample_seq = torch.randint(0, 30000, (batch_size, seq_length)).cuda()
    for _ in range(5):
        _ = transformer_model(sample_seq)
    torch.cuda.synchronize()
    
    transformer_times = train_model(transformer_model, transformer_loader, transformer_criterion,
                                   transformer_optimizer, num_epochs, transformer_monitor, "Transformer")
    
    transformer_monitor.save_metrics('transformer_metrics.json')
    results['Transformer'] = {
        'epoch_times': transformer_times,
        'avg_time': sum(transformer_times) / len(transformer_times),
        'metrics_file': 'transformer_metrics.json'
    }
    transformer_monitor.shutdown()
    
    print("\n" + "="*60)
    print("BENCHMARK SUMMARY")
    print("="*60)
    for model_name, data in results.items():
        print(f"\n{model_name}:")
        print(f"  Average epoch time: {data['avg_time']:.2f}s")
        print(f"  Metrics saved to: {data['metrics_file']}")
    
    # overall results
    with open('benchmark_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print("\nAll results saved tojson")

if __name__ == "__main__":
    run_benchmark()