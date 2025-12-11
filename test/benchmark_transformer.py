import torch
import torch.nn as nn
import torch.optim as optim
import time

try:
    import torch.cuda.nvtx as nvtx
    USE_NVTX = True
except:
    USE_NVTX = False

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
        if USE_NVTX:
            nvtx.range_push("Transformer_Embedding")
        x = self.embedding(x)
        x = x + self.pos_embedding[:, :x.size(1), :]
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

def main():
    device = torch.device('cuda')
    print(f"Profiling Transformer on {torch.cuda.get_device_name(0)}")
    
    model = SimpleTransformer(num_classes=10).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.0001)
    criterion = nn.CrossEntropyLoss()
    
    # Data
    seq_length = 128
    data = [(torch.randint(0, 30000, (seq_length,)), torch.randint(0, 10, (1,)).item())
            for _ in range(320)]
    loader = torch.utils.data.DataLoader(data, batch_size=32, shuffle=True)
    
    print("Warmup...")
    sample = torch.randint(0, 30000, (32, seq_length)).cuda()
    for _ in range(10):
        _ = model(sample)
    torch.cuda.synchronize()
    
    print("Starting profiled training...")
    model.train()
    
    for epoch in range(10):
        if USE_NVTX:
            nvtx.range_push(f"Epoch_{epoch}")
        
        epoch_start = time.time()
        
        for batch_idx, (inputs, labels) in enumerate(loader):
            if USE_NVTX:
                nvtx.range_push(f"Batch_{batch_idx}")
            
            inputs, labels = inputs.cuda(), labels.cuda()
            
            if USE_NVTX:
                nvtx.range_push("Forward")
            output = model(inputs)
            loss = criterion(output, labels)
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
                nvtx.range_pop()  # Batch
        
        torch.cuda.synchronize()
        epoch_time = time.time() - epoch_start
        print(f"Epoch {epoch+1}/10: {epoch_time:.2f}s")
        
        if USE_NVTX:
            nvtx.range_pop()  # Epoch
    
    print("Transformer profiling complete!")

if __name__ == "__main__":
    main()