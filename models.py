import torch
import torch.nn as nn

try:
    import torch.cuda.nvtx as nvtx
    USE_NVTX = True
except Exception:
    USE_NVTX = False
    nvtx = None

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

class ResNet101(nn.Module):
    def __init__(self, num_classes=1000):
        super().__init__()

        self.conv1 = nn.Conv2d(
            3, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # ResNet101 uses (3, 4, 23, 3) block configuration
        self.layer1 = self._make_layer(64, 256, 3, stride=1)
        self.layer2 = self._make_layer(256, 512, 4, stride=2)
        self.layer3 = self._make_layer(512, 1024, 23, stride=2)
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
            nvtx.range_push("ResNet101_Stem")
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        if USE_NVTX:
            nvtx.range_pop()

        if USE_NVTX:
            nvtx.range_push("ResNet101_Layer1")
        x = self.layer1(x)
        if USE_NVTX:
            nvtx.range_pop()

        if USE_NVTX:
            nvtx.range_push("ResNet101_Layer2")
        x = self.layer2(x)
        if USE_NVTX:
            nvtx.range_pop()

        if USE_NVTX:
            nvtx.range_push("ResNet101_Layer3")
        x = self.layer3(x)
        if USE_NVTX:
            nvtx.range_pop()

        if USE_NVTX:
            nvtx.range_push("ResNet101_Layer4")
        x = self.layer4(x)
        if USE_NVTX:
            nvtx.range_pop()

        if USE_NVTX:
            nvtx.range_push("ResNet101_Classifier")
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
