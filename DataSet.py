import random
from pathlib import Path
from torchvision.transforms import ColorJitter
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision.io import read_image, ImageReadMode


class SegmentationDataSet(Dataset):

    MEAN = torch.tensor([123.675, 116.280, 103.530]).view(3, 1, 1)
    STD = torch.tensor([58.395, 57.120, 57.375]).view(3, 1, 1)

    def __init__(self, root, split="training", crop_size=512,
                 base_scale=(2048, 512), ratio_range=(0.5, 2.0), color_jitter = None, aug_prob = 0.8):
        self.img_dir = Path(root) / "images" / split
        self.ann_dir = Path(root) / "annotations" / split
        self.crop_size = crop_size
        self.base_scale = base_scale
        self.ratio_range = ratio_range
        self.color_jitter = color_jitter
        self.aug_prob = aug_prob
        self.train = split == "training"

        self.samples = []
        for img_path in sorted(self.img_dir.glob("*.jpg")):
            ann_path = self.ann_dir / (img_path.stem + ".png")
            if ann_path.exists():
                self.samples.append((img_path, ann_path))

    def __len__(self):
        return len(self.samples)

    def _rescale(self, img, lbl, scale_w, scale_h):
        img = F.interpolate(img[None], (scale_h, scale_w), mode="bilinear",
                            align_corners=False)[0]
        lbl = F.interpolate(lbl[None], (scale_h, scale_w), mode="nearest")[0]
        return img, lbl

    def _color_jitter(self, img):
        # img is normalized; ColorJitter needs RGB in [0, 1]
        rgb = img * self.STD + self.MEAN          # back to 0-255
        rgb = self.color_jitter(rgb / 255.0) * 255.0
        return (rgb - self.MEAN) / self.STD

    def __getitem__(self, idx):
        img_path, ann_path = self.samples[idx]
        img = read_image(str(img_path), ImageReadMode.RGB).float()   # [3, H, W], 0-255
        lbl = read_image(str(ann_path), ImageReadMode.GRAY).float()  # [1, H, W]

        # reduce_zero_label: 0 ("other") -> ignore (255), classes 1..150 -> 0..149
        lbl = lbl - 1
        lbl[lbl < 0] = 255

        h, w = img.shape[1:]
        if self.train:
            r = random.uniform(*self.ratio_range)
            long_t, short_t = self.base_scale[0] * r, self.base_scale[1] * r
            s = min(long_t / max(h, w), short_t / min(h, w))
        else:
            s = min(self.base_scale[0] / max(h, w), self.base_scale[1] / min(h, w))
        nh, nw = int(h * s + 0.5), int(w * s + 0.5)
        img, lbl = self._rescale(img, lbl, nw, nh)

        img = (img - self.MEAN) / self.STD

        if self.train:
            img, lbl = self._pad(img, lbl)
            _, H, W = img.shape
            top = random.randint(0, H - self.crop_size)
            left = random.randint(0, W - self.crop_size)
            img = img[:, top:top + self.crop_size, left:left + self.crop_size]
            lbl = lbl[:, top:top + self.crop_size, left:left + self.crop_size]

            if random.random() < 0.5:
                img = img.flip(-1)
                lbl = lbl.flip(-1)

            if self.color_jitter is not None and torch.rand(1).item() < self.aug_prob:
                img = self.color_jitter(img)

        return img, lbl.squeeze(0).long()

    def _pad(self, img, lbl):
        _, H, W = img.shape
        ph = max(self.crop_size - H, 0)
        pw = max(self.crop_size - W, 0)
        if ph or pw:
            img = F.pad(img, (0, pw, 0, ph), value=0.0)
            lbl = F.pad(lbl, (0, pw, 0, ph), value=255)
        return img, lbl