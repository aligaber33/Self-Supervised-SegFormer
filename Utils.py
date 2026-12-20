import torch
import torch.nn as nn
import torch.nn.functional as F



class Mix_FFN(nn.Module):
    def __init__(self, in_dim, hidden_dim = 512, kernel_size = 3):
        super(Mix_FFN, self).__init__()

        self.fc1 = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.conv = nn.Conv2d(in_channels = hidden_dim, out_channels = hidden_dim, kernel_size = kernel_size, padding=1, groups= hidden_dim)

        self.activation = nn.GELU()

        self.fc2 = nn.Linear(hidden_dim, in_dim)
        self.norm = nn.LayerNorm(in_dim)


    def forward(self, x, H, W):
        B, N, C = x.shape

        X = x.clone()

        x = self.fc1(x)
        x = x.transpose(1,2).reshape(B,-1,H, W)

        x = self.conv(x)
        x = x.flatten(2).transpose(1,2) # Size [B, H*W, C]
        x = self.activation(x)

        x = self.fc2(x)
        x = self.norm(x)

        return x + X




class OverLappedPatchMerging(nn.Module):
    def __init__(self, K, S, P, in_ch, embed_dim):
        super(OverLappedPatchMerging, self).__init__()

        self.merge = nn.Conv2d(in_ch, embed_dim,
                    kernel_size = K,
                    stride = S,
                    padding= P
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x): # Size [B, C, H, W]
        x = self.merge(x) # Size [B, C, H/S, W/S]

        H, W = x.shape[2:]

        x = x.flatten(2).transpose(1,2) # Size [B, N, C]
        x = self.norm(x)
        return x, H, W


class MLP(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(MLP, self).__init__()

        self.proj = nn.Conv2d(in_ch, out_ch, kernel_size = 1)
        self.act = nn.GELU()
        self.norm = nn.LayerNorm(out_ch)

    def forward(self, x):
        B, N, C = x.shape
        H = W =(N ** 0.5)
        x = self.proj(x)
        x = self.act(x)
        x = self.norm(x)

        x = x.reshape(B,-1,H,W)

        return x






class FastDiceLoss(nn.Module):
    """Multiclass Dice, equivalent in intent to smp.losses.DiceLoss(from_logits=True).

    Avoids the one-hot mask and GPU-CPU syncs. Classes absent from the batch
    are excluded from the average.
    """

    def __init__(self, num_classes=150, ignore_index=255, smooth=1e-6):
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.smooth = smooth

    def forward(self, logits, target):
        B, C, H, W = logits.shape

        probs = logits.float().softmax(dim=1).reshape(B, C, -1)
        t = target.reshape(B, -1)

        valid = t != self.ignore_index
        vf = valid.to(probs.dtype)
        t = t.masked_fill(~valid, 0)

        p_sum = torch.einsum("bcn,bn->c", probs, vf)

        p_true = probs.gather(1, t.unsqueeze(1)).squeeze(1) * vf

        flat_t = t.flatten()
        inter = torch.zeros(C, device=logits.device, dtype=probs.dtype)
        inter.index_add_(0, flat_t, p_true.flatten())

        t_sum = torch.zeros(C, device=logits.device, dtype=probs.dtype)
        t_sum.index_add_(0, flat_t, vf.flatten())

        denom = (p_sum + t_sum + self.smooth).clamp_min(1e-7)
        dice = (2 * inter + self.smooth) / denom

        present = (t_sum > 0).to(dice.dtype)
        return 1 - (dice * present).sum() / present.sum().clamp_min(1)

MEAN = torch.tensor([123.675, 116.280, 103.530]).view(3, 1, 1)
STD = torch.tensor([58.395, 57.120, 57.375]).view(3, 1, 1)
def normalize(img):
    return (img * 255 - MEAN) / STD


def denormalize(img):
    return (img * STD + MEAN) / 255

