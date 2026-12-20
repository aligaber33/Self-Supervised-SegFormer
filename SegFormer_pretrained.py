
import torch

from Encoder import *
from Decoder import *
from transformers import SegformerModel

model_weights = r"D:\MLprojects\Latest_work\SemanticSegmentation\SegFomer\pretraind"



class SegFormerPreTrained(nn.Module):
    def __init__(self, in_channel = 3, Ncls = 150, embed_dim = 256):
        super(SegFormerPreTrained, self).__init__()

        self.encoder = SegformerModel.from_pretrained(model_weights, local_files_only=True)
        for param in self.encoder.parameters():
            param.requires_grad = False

        self.decoder = Decoder(in_channels=[64,128,320,512], embed_dim=embed_dim, Ncls=Ncls)




    def forward(self, x):
        H, W = x.shape[2:]
        outputs = self.encoder(x, output_hidden_states=True)
        features = list(outputs.hidden_states)

        logits = self.decoder(features)
        out = F.interpolate(logits, size=(H, W), mode='bilinear', align_corners=True)

        return out
