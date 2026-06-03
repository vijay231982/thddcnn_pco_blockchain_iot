import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, dilation=1):
        super().__init__()
        padding = dilation
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size, padding=padding, dilation=dilation),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)
        )

    def forward(self, x):
        return self.block(x)

class DepthwiseSeparableBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.depthwise = nn.Conv2d(in_ch, in_ch, 3, padding=1, groups=in_ch)
        self.pointwise = nn.Conv2d(in_ch, out_ch, 1)
        self.bn = nn.BatchNorm2d(out_ch)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        x = F.relu(x)
        return F.max_pool2d(x, 2)

class AttentionFusion(nn.Module):
    def __init__(self, feature_dim):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(feature_dim * 3, feature_dim),
            nn.ReLU(),
            nn.Linear(feature_dim, 3),
            nn.Softmax(dim=1)
        )

    def forward(self, f1, f2, f3):
        concat = torch.cat([f1, f2, f3], dim=1)
        weights = self.attn(concat)
        fused = (
            weights[:, 0:1] * f1 +
            weights[:, 1:2] * f2 +
            weights[:, 2:3] * f3
        )
        return fused

class THDDCNN(nn.Module):
    def __init__(self, num_classes=12, dropout=0.3, dilation_rate=2):
        super().__init__()

        self.branch1 = nn.Sequential(
            ConvBlock(3, 32, dilation=1),
            ConvBlock(32, 64, dilation=1),
            ConvBlock(64, 128, dilation=1)
        )

        self.branch2 = nn.Sequential(
            ConvBlock(3, 32, dilation=dilation_rate),
            ConvBlock(32, 64, dilation=dilation_rate),
            ConvBlock(64, 128, dilation=dilation_rate)
        )

        self.branch3 = nn.Sequential(
            DepthwiseSeparableBlock(3, 32),
            DepthwiseSeparableBlock(32, 64),
            DepthwiseSeparableBlock(64, 128)
        )

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fusion = AttentionFusion(128)

        self.classifier = nn.Sequential(
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )

    def extract_features(self, branch, x):
        x = branch(x)
        x = self.pool(x)
        return x.flatten(1)

    def forward(self, x):
        f1 = self.extract_features(self.branch1, x)
        f2 = self.extract_features(self.branch2, x)
        f3 = self.extract_features(self.branch3, x)
        fused = self.fusion(f1, f2, f3)
        return self.classifier(fused)
