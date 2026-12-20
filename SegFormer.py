from Encoder import *
from Decoder import *
from myBlock import *



class SegFormer(nn.Module):
    def __init__(self, in_channel = 3, Ncls = 150, embed_dim = 256):
        super(SegFormer, self).__init__()

        self.encoder = Encoder(in_channel)
        self.decoder = Decoder(in_channels=[64,128,256,512], embed_dim=embed_dim, Ncls=Ncls)

    def forward(self, x):
        H, W = x.shape[2:]
        x = self.encoder(x)

        logits = self.decoder(x)

        out = F.interpolate(logits, size=(H, W), mode='bilinear', align_corners=True)

        return out