import os

import math
from torchvision.transforms import ColorJitter
from SegFormer import *
from SelfSupervised_stage import *
import torch.optim as optim
from DataSet import *
from torch.utils.data import DataLoader
import torch
from torch.optim.lr_scheduler import LinearLR, PolynomialLR, SequentialLR
from torch.utils.tensorboard import SummaryWriter
from torchmetrics.segmentation import MeanIoU
from torch.utils.data import Subset
from SegFormer_pretrained import *


def find_nan_weights(model):
    """Return the names of parameters that contain NaN or Inf."""
    return [name for name, p in model.named_parameters() if not torch.isfinite(p).all()]


def report_nan(epoch, bad_layers, reason):
    print("\n" + "!" * 70)
    print(f"WARNING: {reason} (epoch {epoch})")
    if bad_layers:
        print(f"NaN/Inf found in {len(bad_layers)} weight tensor(s):")
        for name in bad_layers[:20]:
            print(f"   - {name}")
        if len(bad_layers) > 20:
            print(f"   ... and {len(bad_layers) - 20} more")
    print("Stopping training. No checkpoint will be saved for this epoch.")
    print("!" * 70 + "\n")


if __name__ == "__main__":

    writer = SummaryWriter(log_dir="runsV3/segformerV2")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    batch_size = 10
    learning_rate = 6e-5
    Epochs = 160
    start_epoch = 0
    save_every = 5
    data_root = r"D:\datasets\ADE20K\ADEChallengeData2016"
    checkpoint_root = r"D:\Weights\SegFormer\checkpoint.pth"
    checkpoint_dir = r"D:\Weights\SegFormer"
    best_checkpoint_root = r"D:\Weights\SegFormer\best_checkpoint.pth"
    teacher_path = r"D:\Weights\SegFormer\Teacher\last.pth"
    best_loss = float('inf')

    dataset = SegmentationDataSet(data_root, ratio_range=(0.5, 2.0), color_jitter=ColorJitter(0.2, 0.2, 0.2))
    subset = Subset(dataset, range(len(dataset)-6000, len(dataset)))

    dataLoader = DataLoader(subset, batch_size=batch_size, shuffle=True)
    real_image, _ = dataset[4]

    sample_input = real_image.unsqueeze(0).to(device)
    model = SegFormerPreTrained(Ncls=151).to(device)
    teacher = TeacherModel(teacher_path).to(device)
    #writer.add_graph(model, sample_input)

    optimizer = optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=learning_rate)
    total_steps = Epochs * len(dataLoader)

    warmup_steps = int(0.05 * total_steps)
    warmup_scheduler = LinearLR(
        optimizer,
        start_factor=0.1,
        end_factor=1.0,
        total_iters=warmup_steps
    )
    decay_scheduler = PolynomialLR(
        optimizer,
        total_iters=total_steps - warmup_steps,
        power=1.0
    )
    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, decay_scheduler],
        milestones=[warmup_steps]
    )

    criterion1 = nn.CrossEntropyLoss(ignore_index=255)
    criterion2 = FastDiceLoss(num_classes=151, ignore_index=255).to(device)
    metric = MeanIoU(num_classes=151).to(device)

    if os.path.exists(checkpoint_root):
        print("\nLoading checkpoint...")
        try:
            checkpoint = torch.load(checkpoint_root, map_location=device, weights_only=False)
            model.load_state_dict(checkpoint["model_state_dict"])
            saved_lr = checkpoint["optimizer_state_dict"]["param_groups"][0]["lr"]
            if saved_lr >= 1.7e-6:
                optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
                if "scheduler_state_dict" in checkpoint:
                    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            start_epoch = checkpoint["epoch"] + 1
            best_loss = checkpoint.get("best_loss", float('inf'))

            print(f"Resuming from epoch {start_epoch}")

        except Exception as e:
            print("\n CHECKPOINT COULD NOT BE LOADED")
            print(e)
            raise
    else:
        print("\nNo checkpoint found. Starting training from scratch.")

    print(f"Dataset loaded successfully with {len(subset)} samples")
    for name, param in model.named_parameters():
        if not torch.isfinite(param).all():
            print(f"corrupted weights: {name}")

    print("Start training......")
    epoch = start_epoch
    try:
        for epoch in range(start_epoch, Epochs):
            model.train()
            teacher.eval()
            total_loss = 0.0
            metric.reset()
            nan_detected = False

            for batch, (img, mask) in enumerate(dataLoader):
                img, mask = img.to(device), mask.to(device)
                optimizer.zero_grad()
                output1 = model(img)
                output2 = teacher(img)
                print("output1:", tuple(output1.shape), "output2:", tuple(output2.shape))
                preds = torch.argmax(output1, dim=1)

                _,dl = DistillationLoss(output2, output1)

                ce = criterion1(output1, mask)
                dice = criterion2(output1, mask)
                loss = ce + dice + dl
                metric.update(preds, mask)

                loss.backward()
                #nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                scheduler.step()
                print(f"B {batch}")

                loss_value = loss.item()
                if not math.isfinite(loss_value):
                    nan_detected = True
                    report_nan(epoch, find_nan_weights(model), f"Loss is {loss_value} at batch {batch}")
                    break
                total_loss += loss_value
                if(batch % 100 == 0):
                    print(f"Batch {batch}/{len(subset) / batch_size}")

            # Check every weight once per epoch, before anything is saved
            if not nan_detected:
                bad_layers = find_nan_weights(model)
                if bad_layers:
                    nan_detected = True
                    report_nan(epoch, bad_layers, "NaN/Inf in model weights")

            if nan_detected:
                break  # leave the epoch loop: nothing from this epoch is saved

            miou = metric.compute()
            epoch_loss = total_loss / len(dataLoader)
            print(f"lr: {optimizer.param_groups[0]['lr']:.2e}")
            print(f"Epoch {epoch} | Loss {epoch_loss:.3f} --- mIoU : {miou*100}")
            writer.add_scalar("Loss/epoch", epoch_loss, epoch)

            is_best = epoch_loss < best_loss
            if is_best:
                best_loss = epoch_loss

            checkpoint = {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "epoch": epoch,
                "best_loss": best_loss,
            }
            if is_best:
                torch.save(checkpoint, best_checkpoint_root)
                print(f"Best checkpoint saved to {best_checkpoint_root}")
            torch.save(checkpoint, checkpoint_root)

            if (epoch + 1) % save_every == 0:
                periodic_path = os.path.join(checkpoint_dir, f"checkpoint_epoch{epoch + 1}.pth")
                torch.save(checkpoint, periodic_path)
                print(f"Periodic checkpoint saved to {periodic_path}")

            torch.cuda.empty_cache()

    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user!")
        bad_layers = find_nan_weights(model)
        if bad_layers:
            report_nan(epoch, bad_layers, "Interrupted, and weights contain NaN/Inf")
        else:
            checkpoint = {
                # The interrupted epoch is incomplete, so resume will run it again
                "epoch": epoch - 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_loss": best_loss,
            }
            torch.save(checkpoint, checkpoint_root)
            print(f"Checkpoint saved to {checkpoint_root}")

    finally:
        writer.close()