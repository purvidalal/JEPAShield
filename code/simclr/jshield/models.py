"""ViT-Tiny encoder + SimCLR model.

TEAM-AGREED CONFIG (same for SimCLR, MAE, I-JEPA): 32x32 input, patch 4 -> 64 tokens, dim 192, depth 12, 3 heads,
~5.36M params, MEAN-POOLED patch tokens as the feature for probe / k-NN / RankMe.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.vision_transformer import VisionTransformer

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)


def vit_tiny_cifar(**overrides):
    cfg = dict(img_size=32, patch_size=4, embed_dim=192, depth=12, num_heads=3, mlp_ratio=4,
               num_classes=0, global_pool="avg")  # avg = mean over patch tokens (team decision)
    cfg.update(overrides)
    return VisionTransformer(**cfg)


class Normalize(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.tensor(CIFAR_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(CIFAR_STD).view(1, 3, 1, 1))

    def forward(self, x):
        return (x - self.mean) / self.std


try:  # proposal lists lightly-ai/lightly (MIT) as the SimCLR source
    from lightly.loss import NTXentLoss
    from lightly.models.modules import SimCLRProjectionHead
    HAVE_LIGHTLY = True
except Exception:  # identical maths, used only if lightly is not installed (e.g. quick local test)
    HAVE_LIGHTLY = False

    class SimCLRProjectionHead(nn.Sequential):
        def __init__(self, input_dim, hidden_dim, output_dim):
            super().__init__(nn.Linear(input_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU(inplace=True),
                             nn.Linear(hidden_dim, output_dim))

    class NTXentLoss(nn.Module):
        def __init__(self, temperature=0.5):
            super().__init__()
            self.t = temperature

        def forward(self, z0, z1):
            z = F.normalize(torch.cat([z0, z1]), dim=1)
            n = z0.shape[0]
            sim = z @ z.t() / self.t
            sim.fill_diagonal_(float("-inf"))
            target = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
            return F.cross_entropy(sim, target)


class SimCLR(nn.Module):
    def __init__(self, backbone=None, proj_hidden=512, proj_out=128, temperature=0.5):
        super().__init__()
        self.norm = Normalize()
        self.backbone = backbone if backbone is not None else vit_tiny_cifar()
        self.head = SimCLRProjectionHead(self.backbone.num_features, proj_hidden, proj_out)
        self.criterion = NTXentLoss(temperature=temperature)

    def features(self, x01):
        """Frozen-encoder features used by linear probe / k-NN / RankMe. x01 in [0,1]."""
        return self.backbone(self.norm(x01))

    def loss(self, v0, v1):
        """v0, v1: two augmented views in [0,1]. Differentiable w.r.t. the views (used by the noise loop)."""
        z0 = self.head(self.backbone(self.norm(v0)))
        z1 = self.head(self.backbone(self.norm(v1)))
        return self.criterion(z0.float(), z1.float())
