import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from Utils import normalize
from PIL import Image
from torchvision import transforms
from torchvision.models.segmentation import deeplabv3_resnet50


n = 255
val_img_dir = r"D:\datasets\ADE20K\ADEChallengeData2016\images\validation"
val_ann_dir = r"D:\datasets\ADE20K\ADEChallengeData2016\annotations\validation"
ckpt_path = r"D:\Weights\SegFormer\Teacher\last.pth"
out_path = r"D:\Weights\SegFormer\Teacher\val_predictions.png"
num_images = 6
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

model = deeplabv3_resnet50(weights=None, weights_backbone=None, num_classes=151, aux_loss=True)
ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
model.load_state_dict(ckpt["model_state_dict"])
model.to(device).eval()

to_tensor = transforms.ToTensor()
#normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

# One fixed color per class; class 0 (background/unlabeled) is black
cmap = plt.get_cmap("nipy_spectral")
palette = (cmap(np.linspace(0, 1, 151))[:, :3] * 255).astype(np.uint8)
palette[0] = 0  # background/unlabeled stays black

names = sorted(os.listdir(val_img_dir))[n:num_images+n]
fig, axes = plt.subplots(num_images, 3, figsize=(12, 4 * num_images))

for row, name in enumerate(names):
    img = Image.open(os.path.join(val_img_dir, name)).convert("RGB")
    gt = np.array(Image.open(os.path.join(val_ann_dir, os.path.splitext(name)[0] + ".png")))

    x = normalize(to_tensor(img)).unsqueeze(0).to(device)
    with torch.no_grad():
        pred = model(x)["out"].argmax(dim=1)[0].cpu().numpy()
    valid = gt > 0
    acc_raw = (pred[valid] == gt[valid]).mean()
    acc_shift = (pred[valid] == (gt[valid] - 1)).mean()
    print(f"{name}: raw {acc_raw:.3f}, shifted {acc_shift:.3f}")



    axes[row, 0].imshow(img)
    axes[row, 0].set_title("Image")
    gt_shifted = np.where(gt > 0, gt - 1, 0)
    gt_colored = palette[gt_shifted]
    gt_colored[gt == 0] = 0
    axes[row, 1].imshow(gt_colored)
    axes[row, 1].set_title("Ground truth")
    axes[row, 2].imshow(palette[pred])
    axes[row, 2].set_title("Teacher prediction")
    for ax in axes[row]:
        ax.axis("off")

plt.tight_layout()
plt.savefig(out_path, dpi=120)
plt.show()
print(f"Saved to {out_path}")


# import numpy as np
# import matplotlib.pyplot as plt
# from torchvision.transforms import ColorJitter
# from DataSet import SegmentationDataSet
#
# data_root = r"D:\datasets\ADE20K\ADEChallengeData2016"
# dataset = SegmentationDataSet(data_root, ratio_range=(0.75, 1.25),
#                               color_jitter=None)
#
# cmap = plt.get_cmap("nipy_spectral")
# palette = (cmap(np.linspace(0, 1, 151))[:, :3] * 255).astype(np.uint8)
#
# num_samples = 4
# indices = np.random.choice(len(dataset), num_samples, replace=False)
#
# fig, axes = plt.subplots(num_samples, 2, figsize=(8, 4 * num_samples))
# for row, idx in enumerate(indices):
#     img, mask = dataset[idx]
#     img_np = img.permute(1, 2, 0).numpy()
#     mask_np = mask.numpy()
#
#     colored = np.zeros((*mask_np.shape, 3), dtype=np.uint8)
#     valid = mask_np != 255           # 255 = ignored pixels, shown black
#     colored[valid] = palette[mask_np[valid]]
#
#     axes[row, 0].imshow(np.clip(img_np, 0, 1))
#     axes[row, 0].set_title(f"Augmented image {idx}")
#     axes[row, 1].imshow(colored)
#     axes[row, 1].set_title("Augmented mask")
#     for ax in axes[row]:
#         ax.axis("off")
#
# plt.tight_layout()
# plt.show()