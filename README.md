# Semantic Segmentation on ADE20K: SegFormer with Teacher Distillation

PyTorch implementation of a SegFormer-style semantic segmentation model, trained on the ADE20K scene-parsing benchmark (150 classes). The project includes a from-scratch SegFormer, a SegFormer with a pretrained encoder, and a teacher-student (self-supervised) training stage that distills a DeepLabV3-ResNet50 teacher into the student.

**Goal:** exceed 52% mIoU on the ADE20K validation split while keeping the gap between training loss and validation loss small.

---

## Features

- **Hierarchical transformer encoder** with four stages, overlapped patch merging, and efficient spatial-reduction self-attention.
- **Mix-FFN** blocks with a depthwise 3×3 convolution, so positional information comes from the convolution instead of positional embeddings.
- **All-MLP decoder** that projects all four stage outputs to a shared width, upsamples them, fuses them, and predicts per-pixel logits.
- **Two model variants:**
  - `SegFormer`: encoder and decoder trained from scratch.
  - `SegFormerPreTrained`: a local Hugging Face SegFormer encoder (frozen) with the same decoder.
- **Teacher-student distillation** from a DeepLabV3-ResNet50 teacher, using a temperature-scaled KL divergence loss.
- **Combined loss:** cross-entropy and a multiclass Dice loss, with the ignore label (255) excluded from both.
- **Data pipeline** with random rescaling, random crop, horizontal flip, and color jitter for training, and resize-only evaluation.
- **Training safeguards:** checkpoint resume, a learning-rate warmup followed by decay, periodic and best-loss checkpoints, and NaN/Inf detection that stops training before a bad checkpoint is saved.
- **Logging and visualization:** TensorBoard scalars, per-epoch mIoU, and a grid of teacher predictions against ground truth.

---

## Results

| Model | Training | Val mIoU | Notes |
|---|---|---|---|
| DeepLabV3-ResNet50 (teacher) | Supervised, CE + Dice | _TBD_ | COCO→VOC weights, layer4 fine-tuned |
| SegFormer (student) | Normal, CE + Dice | _TBD_ | |
| SegFormer (student) | Self-supervised, CE + Dice + distillation | _TBD_ | Frozen pretrained encoder, decoder trained |

---

## Repository structure

| File | Purpose |
|---|---|
| `DataSet.py` | `SegmentationDataSet`: loads image/annotation pairs, applies augmentation, and remaps labels (0 → ignore, 1–150 → 0–149). |
| `Utils.py` | `FastDiceLoss`, `OverLappedPatchMerging`, `Mix_FFN`, and image normalization helpers. |
| `Efficient_self_attention.py` | `EfficientSelfAttention`: attention with spatial reduction of keys and values by ratio `R`. |
| `Transformer_Block.py` | `TransformerBlock`: pre-norm attention and Mix-FFN with residual connections. |
| `Encoder.py` | `Encoder`: four-stage hierarchical encoder, returns `[F1, F2, F3, F4]`. |
| `Decoder.py` | `Decoder`: all-MLP decoder that fuses the four stages. |
| `SegFormer.py` | `SegFormer`: full model trained from scratch. |
| `SegFormer_pretrained.py` | `SegFormerPreTrained`: frozen Hugging Face encoder with the custom decoder. |
| `myBlock.py` | Sanity check that a local Hugging Face SegFormer checkpoint loads. |
| `SelfSupervised_stage.py` | `TeacherModel` wrapper, `DistillationLoss`, and `confidenceMask` (helper, not used by default). |
| `Taecher_training.py` | Trains the DeepLabV3-ResNet50 teacher. |
| `Train.py` | Trains the student with the combined loss and distillation. |
| `Test.py` | Computes mIoU on the validation split. |
| `Visualize_teacher.py` | Saves a grid of image, ground truth, and prediction for validation samples. |

---

## Architecture

**Encoder (from scratch)**

| Stage | Output channels | Heads | Spatial reduction R | Output stride |
|---|---|---|---|---|
| 1 | 64 | 1 | 8 | 4 |
| 2 | 128 | 2 | 4 | 8 |
| 3 | 256 | 4 | 2 | 16 |
| 4 | 512 | 8 | 1 | 32 |

Each stage has one transformer block. Overlapped patch merging downsamples between stages.

**Decoder:** each stage is projected to `embed_dim` (256) with a 1×1 convolution, upsampled to stage 1 resolution, concatenated, fused with a 1×1 convolution, batch norm, and ReLU, then classified with a 1×1 convolution. The logits are bilinearly upsampled to the input size.

**Pretrained variant:** the Hugging Face encoder is loaded from a local directory with `local_files_only=True`. All encoder parameters are frozen, so only the decoder is trained. The decoder uses input channels `[64, 128, 320, 512]`.

---

## Training modes

### Normal (supervised) version

The student is trained only on ground-truth labels:

```
loss = CrossEntropy(logits, mask, ignore_index=255) + FastDiceLoss(logits, mask)
```

### Self-supervised version (teacher distillation)

The student also learns from a teacher's soft predictions. The teacher is a DeepLabV3-ResNet50 checkpoint produced by `Taecher_training.py`. It runs under `torch.no_grad()` and is set to eval mode.

```
loss = CE + Dice + DistillationLoss(teacher_logits, student_logits, T=4)
```

`DistillationLoss` computes the KL divergence between temperature-softened distributions and scales it by `T²`:

```
KL( softmax(student / T) || softmax(teacher / T) ) × T²
```

`confidenceMask(teacher_logits, threshold=0.7)` is included as a helper for keeping only pixels where the teacher is confident. It is not wired into the training loop yet.

**Pipeline:**

1. Run `Taecher_training.py` to train the teacher. Its checkpoint is saved to `Teacher/last.pth`.
2. Run `Train.py` to train the student against that checkpoint.
3. Run `Test.py` to evaluate on the validation split.

---

## Data

Download [ADE20K (ADEChallengeData2016)](http://sceneparsing.csail.mit.edu/) and arrange it as:

```
ADEChallengeData2016/
├── images/
│   ├── training/        *.jpg
│   └── validation/      *.jpg
└── annotations/
    ├── training/        *.png
    └── validation/      *.png
```

Labels are remapped with reduce-zero-label: class 0 ("other") becomes the ignore index 255, and classes 1–150 become 0–149.

**Augmentation (training only):**

| Step | Setting |
|---|---|
| Random rescale | Ratio in [0.5, 2.0] of base scale (2048, 512) |
| Random crop | 512 × 512, padded with value 0 (image) and 255 (label) |
| Horizontal flip | p = 0.5 |
| Color jitter | brightness, contrast, saturation = 0.2, applied with p = 0.8 |

Evaluation uses only the resize step.

---

## Installation

```bash
pip install torch torchvision transformers torchmetrics tensorboard matplotlib pillow numpy
```

A CUDA-capable GPU is recommended. The scripts fall back to CPU when CUDA is unavailable.

---

## Usage

Paths are set near the top of each script (`data_root`, `checkpoint_dir`, `teacher_path`, and so on). The current values are Windows paths, so update them for your machine.

**1. Train the teacher**

```bash
python Taecher_training.py
```

- Initializes from COCO-with-VOC-labels weights, replaces the classifier with a 151-class head, and fine-tunes `layer4` of the backbone.
- 100 epochs, batch size 6, random 13,000-image subset (seed 42).
- AdamW with learning rate 1e-4 (backbone) and 1e-3 (head), weight decay 0.01, 5% linear warmup, then cosine decay to 1e-6.

**2. Train the student**

```bash
python Train.py
```

- Trains `SegFormerPreTrained` on the last 6,000 training images.
- 160 epochs, batch size 10, AdamW with learning rate 6e-5 and weight decay 0.01.
- 5% linear warmup, then linear (polynomial, power 1) decay.
- Writes TensorBoard logs to `runsV3/segformerV2`.
- Saves `checkpoint.pth` every epoch, `best_checkpoint.pth` when training loss improves, and `checkpoint_epoch{N}.pth` every 5 epochs.
- Resumes automatically from `checkpoint.pth` if it exists.
- Stops without saving if any loss or weight is NaN/Inf.

**3. Evaluate**

```bash
python Test.py
```

Computes mIoU on the validation split with `torchmetrics.segmentation.MeanIoU`. The script currently loads the teacher checkpoint.

**4. Visualize predictions**

```bash
python Visualize_teacher.py
```

Saves a grid of image, ground truth, and prediction to `val_predictions.png`.

**TensorBoard**

```bash
tensorboard --logdir runsV3
```

---

## Key hyperparameters

| Parameter | Teacher | Student |
|---|---|---|
| Model | DeepLabV3-ResNet50 | SegFormerPreTrained |
| Classes | 151 | 151 |
| Batch size | 6 | 10 |
| Epochs | 100 | 160 |
| Optimizer | AdamW | AdamW |
| Learning rate | 1e-4 backbone / 1e-3 head | 6e-5 |
| Weight decay | 0.01 | 0.01 |
| Warmup | 5% of steps | 5% of steps |
| Decay | Cosine to 1e-6 | Linear |
| Loss | CE + Dice | CE + Dice + KL distillation (T = 4) |

---

## Requirements

- Python 3.9+
- PyTorch with torchvision
- transformers (Hugging Face)
- torchmetrics
- tensorboard
- matplotlib, Pillow, NumPy

---

## Acknowledgements

- [SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers](https://arxiv.org/abs/2105.15203) (Xie et al., NeurIPS 2021)
- [ADE20K / ADEChallengeData2016](http://sceneparsing.csail.mit.edu/) scene parsing benchmark
- [DeepLabV3](https://arxiv.org/abs/1706.05587) (torchvision implementation) used as the teacher
- [Hugging Face Transformers](https://github.com/huggingface/transformers) for the pretrained SegFormer encoder
