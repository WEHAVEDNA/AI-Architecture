import torch
import torch.nn as nn
import torch.optim as optim
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader as GeoDataLoader
import time

try:
    import torch.cuda.nvtx as nvtx
    USE_NVTX = True
except:
    USE_NVTX = False

class GCN(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.conv3 = GCNConv(hidden_channels, out_channels)
        
    def forward(self, x, edge_index):
        if USE_NVTX:
            nvtx.range_push("GCN_Layer1")
        x = self.conv1(x, edge_index).relu()
        if USE_NVTX:
            nvtx.range_pop()
            nvtx.range_push("GCN_Layer2")
        x = self.conv2(x, edge_index).relu()
        if USE_NVTX:
            nvtx.range_pop()
            nvtx.range_push("GCN_Layer3")
        x = self.conv3(x, edge_index)
        if USE_NVTX:
            nvtx.range_pop()
        return x

def create_graph_data(num_nodes=10000, num_features=128, num_edges=50000):
    x = torch.randn(num_nodes, num_features)
    edge_index = torch.randint(0, num_nodes, (2, num_edges))
    y = torch.randint(0, 10, (num_nodes,))
    return Data(x=x, edge_index=edge_index, y=y)

def main():
    device = torch.device('cuda')
    print(f"Profiling GNN on {torch.cuda.get_device_name(0)}")
    
    model = GCN(in_channels=128, hidden_channels=256, out_channels=10).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()
    
    graph_data = [create_graph_data() for _ in range(320)]  # 10 epochs * 32 batches
    loader = GeoDataLoader(graph_data, batch_size=32, shuffle=True)
    
    print("Warmup...")
    sample = next(iter(loader)).to(device)
    for _ in range(10):
        _ = model(sample.x, sample.edge_index)
    torch.cuda.synchronize()
    
    print("Starting profiled training...")
    model.train()
    
    for epoch in range(10):
        if USE_NVTX:
            nvtx.range_push(f"Epoch_{epoch}")
        
        epoch_start = time.time()
        
        for batch_idx, batch in enumerate(loader):
            if USE_NVTX:
                nvtx.range_push(f"Batch_{batch_idx}")
            
            batch = batch.to(device)
            
            if USE_NVTX:
                nvtx.range_push("Forward")
            output = model(batch.x, batch.edge_index)
            loss = criterion(output, batch.y)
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
            
            if USE_NVTX:
                nvtx.range_pop()
        
        torch.cuda.synchronize()
        epoch_time = time.time() - epoch_start
        print(f"Epoch {epoch+1}/10: {epoch_time:.2f}s")
        
        if USE_NVTX:
            nvtx.range_pop()
    
    print("GNN profiling complete!")

if __name__ == "__main__":
    main()