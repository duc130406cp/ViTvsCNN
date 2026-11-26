import torch
from torch import nn

from src.models import ViT


class DistilledViT(ViT):
    def __init__(self):
        super().__init__()
        dim = self.cls.shape[-1]
        self.dist_token = nn.Parameter(torch.empty_like(self.cls))
        self.dist_pos = nn.Parameter(torch.empty_like(self.cls))
        self.dist_head = nn.Linear(dim, self.head.out_features)
        nn.init.trunc_normal_(self.dist_token, std=0.02)
        nn.init.trunc_normal_(self.dist_pos, std=0.02)
        self._init(self.dist_head)

    def forward(self, images):
        patches = self.patch_embed(images).flatten(2).transpose(1, 2)
        cls = self.cls.expand(len(images), -1, -1)
        dist = self.dist_token.expand_as(cls)
        tokens = torch.cat((cls, dist, patches), dim=1)
        tokens = tokens + torch.cat((self.pos[:, :1], self.dist_pos, self.pos[:, 1:]), dim=1)
        for block in self.blocks:
            tokens = block(tokens)
        cls, dist = self.norm(tokens)[:, :2].unbind(dim=1)
        return self.head(cls), self.dist_head(dist)

    def predict_proba(self, images):
        cls, dist = self(images)
        return (cls.softmax(dim=-1) + dist.softmax(dim=-1)) / 2


class HardDistillationLoss(nn.Module):
    def __init__(self, teacher):
        super().__init__()
        self.teacher = teacher.requires_grad_(False).eval()

    def forward(self, outputs, images, labels):
        cls_logits, dist_logits = outputs
        with torch.no_grad():
            teacher_labels = self.teacher.eval()(images).argmax(dim=-1)
        cls_loss = nn.functional.cross_entropy(cls_logits.float(), labels)
        dist_loss = nn.functional.cross_entropy(dist_logits.float(), teacher_labels)
        return (cls_loss + dist_loss) / 2, cls_loss, dist_loss
