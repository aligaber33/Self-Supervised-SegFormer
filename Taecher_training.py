


import os
import torch
import random
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, ConcatDataset
from torchvision.models.segmentation import deeplabv3_resnet50, DeepLabV3_ResNet50_Weights
from torchvision.transforms import ColorJitter
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
from DataSet import SegmentationDataSet
from Utils import FastDiceLoss


def main():
    data_root = r"D:\datasets\ADE20K\ADEChallengeData2016"
    checkpoint_dir = r"D:\Weights\SegFormer\Teacher"
    os.makedirs(checkpoint_dir, exist_ok=True)
    last_path = os.path.join(checkpoint_dir, "last.pth")
    periodic_ckpt = os.path.join(checkpoint_dir, "periodic.pth")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    epochs = 100
    batch_size = 6

    model = deeplabv3_resnet50(weights=DeepLabV3_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1)
    model.classifier[4] = nn.Conv2d(256, 151, kernel_size=1)
    if model.aux_classifier is not None:
        model.aux_classifier[4] = nn.Conv2d(256, 151, kernel_size=1)
    model = model.to(device)

    unfreeze = ("layer4",)
    for name, p in model.backbone.named_parameters():
        p.requires_grad = name.startswith(unfreeze)


    dataset = SegmentationDataSet(data_root, ratio_range=(0.5, 2.0),
                                  color_jitter=ColorJitter(0.2, 0.2, 0.2))

    total_steps = epochs * len(dataset)
    warmup_steps = int(0.05 * total_steps)
    random.seed(42)

    all_images = list(dataset.samples)

    selected = random.sample(
        all_images,
        13000
    )
    subset1 = Subset(dataset,[dataset.samples.index(x) for x in selected])
    subset2 = Subset(dataset, range(11000, len(dataset)))
    combined_dataset = ConcatDataset([subset1, subset2])
    loader = DataLoader(subset1, batch_size=batch_size, shuffle=True,
                        num_workers=4, pin_memory=True, drop_last=True,
                        persistent_workers=True)

    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    head_params = list(model.classifier.parameters())
    if model.aux_classifier is not None:
        head_params += list(model.aux_classifier.parameters())

    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": 1e-4},
        {"params": head_params, "lr": 1e-3},
    ], weight_decay=0.01)

    warmup_scheduler = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_steps)
    cosine_scheduler = CosineAnnealingLR(optimizer, T_max=total_steps - warmup_steps, eta_min=1e-6)
    scheduler = SequentialLR(optimizer, schedulers=[warmup_scheduler, cosine_scheduler],
                             milestones=[warmup_steps])

    criterion = nn.CrossEntropyLoss(ignore_index=255)
    Dice = FastDiceLoss(151, 255).to(device)

    start_epoch = 0
    resume_path = last_path if os.path.exists(last_path) else None
    if resume_path is not None:
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        missing, unexpected = model.load_state_dict(ckpt["model_state_dict"], strict=False)
        print("Missing keys:", len(missing), missing[:5])
        print("Unexpected keys:", unexpected)

        saved_opt = ckpt.get("optimizer_state_dict")
        same_layout = (
                saved_opt is not None
                and len(saved_opt["param_groups"]) == len(optimizer.param_groups)
                and all(len(s["params"]) == len(c["params"])
                        for s, c in zip(saved_opt["param_groups"], optimizer.param_groups))
        )
        if same_layout:
            optimizer.load_state_dict(saved_opt)
            if "scheduler_state_dict" in ckpt:
                scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            print("Restored optimizer and scheduler state")
        else:
            print("Optimizer layout differs from checkpoint; optimizer and scheduler start fresh")

        start_epoch = ckpt["epoch"] + 1
        print(f"Resuming from {resume_path}, epoch {start_epoch}")
    else:
        print("No checkpoint found. Starting from the default COCO weights.")

    print(f"There are {len(dataset)} images in total")
    print("Start training")
    for epoch in range(start_epoch, epochs):
        model.train()
        model.backbone.eval()
        total_loss = 0.0
        for batch, (img, mask) in enumerate(loader):
            print(f"Batch {batch}")
            img, mask = img.to(device), mask.to(device)
            optimizer.zero_grad()

            out = model(img)
            loss = criterion(out["out"], mask) + Dice(out["out"], mask)
            if "aux" in out:
                    loss = loss + 0.4 * criterion(out["aux"], mask)

            loss.backward()
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()
            if batch % 100 == 0:
                print(f"Batch {batch}, Loss {loss.item():.4f}")

            if batch % 1000 == 0 and batch > 0:
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "epoch": epoch,
                }, periodic_ckpt)
                print("Periodic checkpoint saved")

        print(f"Epoch {epoch}, Loss {total_loss / len(loader):.4f}")
        torch.save({
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "epoch": epoch,
        }, last_path)


if __name__ == "__main__":
    main()