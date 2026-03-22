# model.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_ch)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x, inplace=True)
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x, inplace=True)
        return x


class Down(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = ConvBlock(in_ch, out_ch)

    def forward(self, x):
        x = self.pool(x)
        x = self.conv(x)
        return x


class Up(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
        self.conv = ConvBlock(in_ch, out_ch)

    def forward(self, x1, x2):
        # x1: from deeper layer, x2: skip connection
        x1 = self.up(x1)
        # pad if needed (in case H/W are not powers of 2)
        diff_y = x2.size(2) - x1.size(2)
        diff_x = x2.size(3) - x1.size(3)
        x1 = F.pad(x1, [diff_x // 2, diff_x - diff_x // 2,
                        diff_y // 2, diff_y - diff_y // 2])
        x = torch.cat([x2, x1], dim=1)
        x = self.conv(x)
        return x


class UNetPP_Classifier(nn.Module):
    """
    Simple UNet-like architecture with:
      - segmentation head -> 1-channel mask
      - classification head -> 1 scalar probability
    The name is UNetPP_Classifier to match your import:
        from model import UNetPP_Classifier
    """
    def __init__(self, in_channels=1, base_ch=32):
        super().__init__()

        # Encoder
        self.inc = ConvBlock(in_channels, base_ch)         # 32
        self.down1 = Down(base_ch, base_ch * 2)            # 64
        self.down2 = Down(base_ch * 2, base_ch * 4)        # 128
        self.down3 = Down(base_ch * 4, base_ch * 8)        # 256
        self.down4 = Down(base_ch * 8, base_ch * 8)        # 256

        # Decoder (U-Net style, not full nested UNet++)
        self.up1 = Up(base_ch * 16, base_ch * 4)           # (256+256) -> 128
        self.up2 = Up(base_ch * 8, base_ch * 2)            # (128+128) -> 64
        self.up3 = Up(base_ch * 4, base_ch)                # (64+64)   -> 32
        self.up4 = Up(base_ch * 2, base_ch)                # (32+32)   -> 32

        # Segmentation head
        self.seg_out = nn.Conv2d(base_ch, 1, kernel_size=1)

        # Classification head (global average pooling + FC)
        self.cls_gap = nn.AdaptiveAvgPool2d((1, 1))
        self.cls_fc1 = nn.Linear(base_ch * 8, base_ch * 4)
        self.cls_fc2 = nn.Linear(base_ch * 4, 1)
        self.cls_dropout = nn.Dropout(0.5)

    def forward(self, x):
        # Encoder
        x1 = self.inc(x)        # (B, 32, H, W)
        x2 = self.down1(x1)     # (B, 64, H/2, W/2)
        x3 = self.down2(x2)     # (B, 128, H/4, W/4)
        x4 = self.down3(x3)     # (B, 256, H/8, W/8)
        x5 = self.down4(x4)     # (B, 256, H/16, W/16)

        # Classification branch from the bottleneck
        cls_feat = self.cls_gap(x5)         # (B, 256, 1, 1)
        cls_feat = cls_feat.view(x.size(0), -1)  # (B, 256)
        cls_feat = F.relu(self.cls_fc1(cls_feat), inplace=True)
        cls_feat = self.cls_dropout(cls_feat)
        cls_logit = self.cls_fc2(cls_feat)       # (B, 1)
        cls_prob = torch.sigmoid(cls_logit)

        # Decoder for segmentation
        d1 = self.up1(x5, x4)   # -> 128 channels
        d2 = self.up2(d1, x3)   # -> 64
        d3 = self.up3(d2, x2)   # -> 32
        d4 = self.up4(d3, x1)   # -> 32

        seg_logit = self.seg_out(d4)            # (B, 1, H, W)
        seg_prob = torch.sigmoid(seg_logit)

        # return (classification, segmentation) to match typical usage:
        # cls_pred, mask_pred = model(x)
        return cls_prob, seg_prob
