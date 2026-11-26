import torch
from torch import nn


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, tokens, return_attn=False):
        batch, count, dim = tokens.shape
        qkv = self.qkv(tokens).reshape(batch, count, 3, self.heads, self.head_dim)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind()
        weights = ((query @ key.transpose(-2, -1)) * self.head_dim**-0.5).softmax(-1)
        output = (weights @ value).transpose(1, 2).reshape(batch, count, dim)
        output = self.proj(output)
        return (output, weights) if return_attn else output


class Block(nn.Module):
    def __init__(self, dim, heads, mlp_ratio):
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads)
        self.n2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * mlp_ratio), nn.GELU(), nn.Linear(dim * mlp_ratio, dim))

    def forward(self, tokens, return_attn=False):
        attention = self.attn(self.n1(tokens), return_attn)
        update, weights = attention if return_attn else (attention, None)
        tokens = tokens + update
        tokens = tokens + self.mlp(self.n2(tokens))
        return (tokens, weights) if return_attn else tokens


class ViT(nn.Module):
    def __init__(self, dim=192, depth=6, heads=4, mlp_ratio=4, patch=4, num_classes=10, use_pos=True):
        super().__init__()
        patches = (32 // patch) ** 2
        self.patch_embed = nn.Conv2d(3, dim, patch, patch)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.zeros(1, patches + 1, dim))
        self.use_pos = use_pos
        self.blocks = nn.ModuleList(Block(dim, heads, mlp_ratio) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)
        self.apply(self._init)

    @staticmethod
    def _init(module):
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            nn.init.zeros_(module.bias)

    def forward(self, images, return_attn=False):
        tokens = self.patch_embed(images).flatten(2).transpose(1, 2)
        tokens = torch.cat((self.cls.expand(len(images), -1, -1), tokens), dim=1)
        if self.use_pos:
            tokens = tokens + self.pos
        attention = []
        for block in self.blocks:
            if return_attn:
                tokens, weights = block(tokens, return_attn=True)
                attention.append(weights)
            else:
                tokens = block(tokens)
        logits = self.head(self.norm(tokens)[:, 0])
        return (logits, attention) if return_attn else logits


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, images):
        features = self.relu(self.bn1(self.conv1(images)))
        features = self.bn2(self.conv2(features))
        return self.relu(features + self.shortcut(images))


class ResNet18(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.stages = nn.Sequential(
            self._stage(32, 32, 1),
            self._stage(32, 64, 2),
            self._stage(64, 128, 2),
            self._stage(128, 256, 2),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(256, num_classes)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")

    @staticmethod
    def _stage(in_channels, out_channels, stride):
        return nn.Sequential(ResidualBlock(in_channels, out_channels, stride), ResidualBlock(out_channels, out_channels, 1))

    def forward(self, images):
        features = self.stages(self.stem(images))
        return self.head(self.pool(features).flatten(1))


MODELS = {"vit": ViT, "resnet18": ResNet18}


def build_model(name, use_pos=True):
    return ViT(use_pos=use_pos) if name == "vit" else MODELS[name]()
