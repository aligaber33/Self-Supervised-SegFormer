import torch.nn as nn
import torch

class EfficientSelfAttention(nn.Module):
    def __init__(self, dim, R,num_head = 6):
        super(EfficientSelfAttention, self).__init__()

        self.num_head = num_head
        self.R = R
        self.head_dim = dim // num_head

        self.scale = (dim // num_head) ** -0.5

        self.Q = nn.Linear(dim,  dim)
        self.K = nn.Linear(dim, dim)
        self.V = nn.Linear(dim, dim)

        self.proj = nn.Linear(dim, dim)

        if R > 1:
            self.reduction = nn.Conv2d(
                dim,
                dim,
                kernel_size= R,
                stride= R
            )
            self.norm = nn.LayerNorm(dim)

    def forward(self, x, H, W): # Size [B, N, C]
        B, N, C = x.shape

        Q = self.Q(x) # Size [B, N, C]

        Q = Q.reshape(B, N, self.num_head, self.head_dim).permute(0, 2, 1, 3) # Size [B, Heads, N, C/Heads]

        if self.R > 1:
            X = x.transpose(1, 2).reshape(B, C, H, W)

            X = self.reduction(X) # Size [B, C, H/R, W/R]
            X = X.flatten(2).transpose(1, 2) # Size [B, C, W*H] -> [B, H*W, C]
            X = self.norm(X)

            K = self.K(X)
            V = self.V(X)
        else:
            K = self.K(x)
            V = self.V(x)

        K = K.reshape(B, -1, self.num_head, self.head_dim).permute(0, 2, 1, 3)
        V = V.reshape(B, -1, self.num_head, self.head_dim).permute(0, 2, 1, 3)

        attention = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        attention = attention.softmax(dim=-1)

        out = torch.matmul(attention, V)  # Size [B, Heads, N, C/Heads]

        out = out.transpose(1, 2).reshape(B, N, C)
        out = self.proj(out)

        return out






