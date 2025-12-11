import torch
import torch.nn as nn
import torch.optim as optim
import time

try:
    import torch.cuda.nvtx as nvtx
    USE_NVTX = True
except:
    USE_NVTX = False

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
        if USE_NVTX:
            nvtx.range_push("CNN_Stem")
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        if USE_NVTX:
            nvtx.range_pop()
        
        if USE_NVTX:
            nvtx.range_push("CNN_Layer1")
        x = self.layer1(x)
        if USE_NVTX:
            nvtx.range_pop()
        
        if USE_NVTX:
            nvtx.range_push("CNN_Layer2")
        x = self.layer2(x)
        if USE_NVTX:
            nvtx.range_pop()
        
        if USE_NVTX:
            nvtx.range_push("CNN_Layer3")
        x = self.layer3(x)
        if USE_NVTX:
            nvtx.range_pop()
        
        if USE_NVTX:
            nvtx.range_push("CNN_Classifier")
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        if USE_NVTX:
            nvtx.range_pop()
        
        return x

def main():
    device = torch.device('cuda')
    print(f"Profiling CNN on {torch.cuda.get_device_name(0)}")
    
    model = SimpleCNN(num_classes=10).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    data = [(torch.randn(3, 224, 224), torch.randint(0, 10, (1,)).item()) 
            for _ in range(320)]
    loader = torch.utils.data.DataLoader(data, batch_size=32, shuffle=True)
    

    print("Warmup...")
    sample = torch.randn(32, 3, 224, 224).cuda()
    for _ in range(10):
        _ = model(sample)
    torch.cuda.synchronize()
    

    print("Starting profiled training...")
    model.train()
    
    for epoch in range(10):
        if USE_NVTX:
            nvtx.range_push(f"Epoch_{epoch}")
        
        epoch_start = time.time()
        
        for batch_idx, (images, labels) in enumerate(loader):
            if USE_NVTX:
                nvtx.range_push(f"Batch_{batch_idx}")
            
            images, labels = images.cuda(), labels.cuda()
            
            if USE_NVTX:
                nvtx.range_push("Forward")
            output = model(images)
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
                nvtx.range_pop()
        
        torch.cuda.synchronize()
        epoch_time = time.time() - epoch_start
        print(f"Epoch {epoch+1}/10: {epoch_time:.2f}s")
        
        if USE_NVTX:
            nvtx.range_pop() 
    
    print("CNN profiling complete!")

if __name__ == "__main__":
    main()