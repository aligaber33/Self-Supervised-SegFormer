import torch.nn as nn
import torch
import torch.nn.functional as F
from torchvision.models.segmentation import deeplabv3_resnet50


class TeacherModel(nn.Module):
    def __init__(self, weights_file):
        super(TeacherModel, self).__init__()

        self.Teacher = deeplabv3_resnet50(weights=None, num_classes=151, aux_loss = True)
        ckpt = torch.load(weights_file, map_location=torch.device('cpu'))
        self.Teacher.load_state_dict(ckpt["model_state_dict"])
        self.Teacher.eval()

        for param in self.Teacher.backbone.parameters():
            param.requires_grad = False


    @torch.no_grad()
    def forward(self, x):

        out = self.Teacher(x)

        return out["out"]



def DistillationLoss(teacher_logits, student_logits, temp = 4.0):
    if student_logits.shape[-2: ] != teacher_logits.shape[-2:]:
        student_logits = F.interpolate(
                            student_logits,
                            size=student_logits.shape[-2:],
                            mode="bilinear",
                            align_corners=False
                           )

    teacher_probs = F.log_softmax(teacher_logits/temp, dim=1)
    student_probs = F.log_softmax(student_logits / temp, dim=1)

    loss = F.kl_div(student_probs, teacher_probs, reduction="none", log_target=True)

    loss = loss.sum(dim=1).mean()
    return loss, loss * (temp ** 2)


def confidenceMask(teacher_logits, threshold = 0.7):

    confidence = F.softmax(teacher_logits, dim=1).max(dim=1).values

    mask = (confidence>= threshold).float()

    return mask


