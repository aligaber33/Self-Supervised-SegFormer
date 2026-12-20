from Transformer_Block import *
from Utils import *

class Encoder(nn.Module):
    def __init__(self, in_channel):
        super(Encoder, self).__init__()
        # First Input Size [B, 3, 512, 512]

        self.embedding = OverLappedPatchMerging(7, 4, 3, in_channel, 64)# --> Size [B , 128*128, 64]

        self.block1 = TransformerBlock(64, 8, 1)

        self.overlapPatch1 = OverLappedPatchMerging(3, 2, 1, 64, 128)# Size [B, 64*64, 128]

        self.block2 = TransformerBlock(128, 4, 2)

        self.overlapPatch2 = OverLappedPatchMerging(3, 2, 1, 128, 256)# Size [B, 32*32, 256]

        self.block3 = TransformerBlock(256, 2, 4)

        self.overlapPatch3 = OverLappedPatchMerging(3, 2, 1, 256, 512)# Size [B, 16*16, 512]

        self.block4 = TransformerBlock(512, 1, 8)



    def forward(self, x):
        B = x.shape[0]
        x, H, W = self.embedding(x)

        x = self.block1(x, H, W)
        F1 = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()

        x, H, W = self.overlapPatch1(F1)
        x = self.block2(x, H, W)
        F2 = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()

        x, H, W = self.overlapPatch2(F2)
        x = self.block3(x, H, W)
        F3 = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()

        x, H, W = self.overlapPatch3(F3)
        x = self.block4(x, H, W)
        F4 = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()

        return [F1, F2, F3, F4]
