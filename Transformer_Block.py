from Utils import *
from Efficient_self_attention import *




class TransformerBlock(nn.Module):
    def __init__(self, dim, R, num_heads):
        super(TransformerBlock, self).__init__()


        self.SelfAttention = EfficientSelfAttention(dim = dim, R=R, num_head=num_heads)
        self.MixFNN = Mix_FFN(dim)


        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x, H, W):
        x = x + self.SelfAttention(self.norm1(x), H, W) # Size [B, N, C]

        x = x + self.MixFNN(self.norm2(x), H, W)

        return x



