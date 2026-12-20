
import numpy as np
from DataSet import *
from torchmetrics.segmentation import MeanIoU
from torch.utils.data import DataLoader
import torch
from SegFormer import *
from Taecher_training import *


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = r"D:\datasets\ADE20K\ADEChallengeData2016"
    weights = r"D:\Weights\SegFormer\Teacher\last.pth"
    batch = 1

    dataset = SegmentationDataSet(data_root, "validation")
    print(dataset[0][0].shape, dataset[0][1].shape)
    dataloader = DataLoader(dataset, batch_size=batch, shuffle=False)

    model = deeplabv3_resnet50(weights=None, weights_backbone=None,
                               num_classes=151, aux_loss=True)
    checkpoint = torch.load(weights, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])

    metric = MeanIoU(num_classes=151).to(device)

    model.to(device)
    model.eval()
    print("\nTesting...")
    with torch.no_grad():
        metric.reset()
        for inputs, targets in dataloader:
            inputs, targets = inputs.to(device), targets.to(device)

            logits = model(inputs)["out"]  # shape: (N, num_classes, H, W)
            preds = logits.argmax(dim=1)

            metric.update(preds, targets)

        print("\nComputing MIoU........")
        miou = metric.compute()
        print(f"\nMean IoU: {miou*100}")