import torch
import torch.nn as nn
import torch.nn.functional as F



class Decoder(nn.Module):
    def __init__(self, in_channels=None, embed_dim=256, Ncls=150):
        super(Decoder, self).__init__()

        if in_channels is None:
            in_channels = [64, 128, 256, 512]
        c1, c2, c3, c4 = in_channels

        # 1x1 Convolutions to unify channels to embed_dim across all 4 stages(Like MLP)
        self.c1 = nn.Conv2d(c1, embed_dim, kernel_size=1)
        self.c2 = nn.Conv2d(c2, embed_dim, kernel_size=1)
        self.c3 = nn.Conv2d(c3, embed_dim, kernel_size=1)
        self.c4 = nn.Conv2d(c4, embed_dim, kernel_size=1)

        # 4D Channel Fusion: uses Conv2d and BatchNorm2d (NOT BatchNorm1d)
        self.fusion = nn.Sequential(
            nn.Conv2d(4 * embed_dim, embed_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True)
        )

        self.classifier = nn.Conv2d(embed_dim, Ncls, kernel_size=1)

    def forward(self, features):
        c1, c2, c3, c4 = features

        # Project channel dimensions: [B, C_i, H_i, W_i] -> [B, embed_dim, H_i, W_i]
        c1_ = self.c1(c1)
        c2_ = self.c2(c2)
        c3_ = self.c3(c3)
        c4_ = self.c4(c4)

        # Bilinearly upsample stages 2, 3, and 4 to match Stage 1's spatial shape (H/4, W/4)
        target_size = c1_.shape[2:]
        c2_ = F.interpolate(c2_, size=target_size, mode='bilinear', align_corners=False)
        c3_ = F.interpolate(c3_, size=target_size, mode='bilinear', align_corners=False)
        c4_ = F.interpolate(c4_, size=target_size, mode='bilinear', align_corners=False)

        # Concatenate along channel dimension: [B, 4 * embed_dim, H/4, W/4]
        fused = torch.cat([c1_, c2_, c3_, c4_], dim=1)

        # 4D feature fusion
        fused = self.fusion(fused)

        # Predict class logits: [B, Ncls, H/4, W/4]
        logits = self.classifier(fused)

        return logits