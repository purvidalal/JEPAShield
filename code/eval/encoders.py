"""Load any JEPA-Shield encoder checkpoint and return a frozen feature function.

The three teammates saved their encoders with different code, so the weights have
different names. This file rebuilds each one and gives back a single function:

    encode_fn(images_uint8_NHWC) -> features [N, 192]   (mean-pooled patch tokens)

Supported files
  * SimCLR  runs/simclr/*/encoder.pt  (timm VisionTransformer keys: cls_token, blocks.N.attn.qkv ...)
  * MAE     runs/mae/*/encoder.pt     (nn.TransformerEncoderLayer keys: transformer_blocks.N.self_attn ...)
  * I-JEPA  results/ijepa/*/ckpt.pt or runs/ijepa/*/encoder.pt (custom keys: patch, pos, blocks.N.n1/qkv/mlp).
          Uses the TARGET (EMA) encoder, as Rakshita's ijepa.py does for its own evaluation.
"""
import importlib.util
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)

# Pixel normalisation each method used in training. Set by reproducing each
# teammate's own reported probe accuracy (see README, "loader check").
NORMALIZATION = {"simclr": "cifar", "mae": "builtin", "ijepa": "cifar"}


def _normalize(x, how):
    if how == "cifar":
        m = torch.tensor(CIFAR_MEAN, device=x.device).view(1, 3, 1, 1)
        s = torch.tensor(CIFAR_STD, device=x.device).view(1, 3, 1, 1)
        return (x - m) / s
    if how == "half":                      # maps [0,1] -> [-1,1]
        return (x - 0.5) / 0.5
    return x                               # "none" / "builtin"


# ---------------------------------------------------------------- SimCLR (timm)
def _build_simclr(sd, cfg):
    import timm
    model = timm.models.vision_transformer.VisionTransformer(
        img_size=cfg["img_size"], patch_size=cfg["patch_size"], embed_dim=cfg["embed_dim"],
        depth=cfg["depth"], num_heads=cfg["num_heads"], mlp_ratio=cfg["mlp_ratio"],
        num_classes=0, global_pool=cfg.get("global_pool", "avg"))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not unexpected and all(k.startswith("head") for k in missing), (missing, unexpected)
    return model


# ---------------------------------------------------------------- MAE (Aditya)
def _load_mae_class():
    """Import ViTTinyEncoder from code/mae/train_mae.py without running its training script."""
    here = os.path.dirname(os.path.abspath(__file__))
    src = open(os.path.join(here, "mae_encoder_def.py")).read()
    ns = {}
    exec(compile(src, "mae_encoder_def.py", "exec"), ns)
    return ns["ViTTinyEncoder"]


def _build_mae(sd, cfg):
    model = _load_mae_class()(depth=cfg["depth"], num_heads=cfg["num_heads"])
    model.load_state_dict(sd, strict=True)
    return model


# ---------------------------------------------------------------- I-JEPA (Rakshita)
class _IJBlock(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=4):
        super().__init__()
        self.heads = heads
        self.n1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.n2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * mlp_ratio), nn.GELU(), nn.Linear(dim * mlp_ratio, dim))

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = self.qkv(self.n1(x)).reshape(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, d)
        x = x + self.proj(a)
        return x + self.mlp(self.n2(x))


class _IJEncoder(nn.Module):
    def __init__(self, dim=192, depth=12, heads=3, patch=4, tokens=64):
        super().__init__()
        self.patch = nn.Conv2d(3, dim, patch, patch)
        self.pos = nn.Parameter(torch.zeros(1, tokens, dim))
        self.blocks = nn.ModuleList([_IJBlock(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        x = self.patch(x).flatten(2).transpose(1, 2) + self.pos
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x).mean(1)


def _build_ijepa(sd):
    depth = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("blocks."))
    model = _IJEncoder(depth=depth)
    model.load_state_dict(sd, strict=True)
    return model


# ---------------------------------------------------------------- public API
def load_encoder(path, device="cpu", normalization=None):
    """Returns (encode_fn, info dict)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if "encoder" not in ck and "patch.weight" in ck:         # bare I-JEPA state_dict (runs/ijepa/*/encoder.pt)
        ck = {"encoder": ck, "method": "ijepa"}
    if "target_encoder" in ck:                       # I-JEPA training checkpoint
        method = "ijepa"
        args = ck.get("args", {})
        info = {"method": method, "dataset": args.get("condition"), "seed": args.get("seed"),
                "epochs_completed": ck.get("epoch")}
        model = _build_ijepa(ck["target_encoder"])
    else:
        method = ck["method"]
        info = {"method": method, "dataset": ck.get("dataset"), "seed": ck.get("seed"),
                "epochs_completed": ck.get("epochs_completed", ck.get("epochs"))}
        sd = ck["encoder"]
        if method == "ijepa" or "patch.weight" in sd:          # I-JEPA weights saved in the team encoder.pt format
            method = info["method"] = "ijepa"
            model = _build_ijepa(sd)
        elif method == "simclr":
            model = _build_simclr(sd, ck["config"])
        else:
            model = _build_mae(sd, ck["config"])
    model.eval().to(device)
    how = normalization or NORMALIZATION[method]

    @torch.no_grad()
    def encode_fn(x):
        # team convention: x is [N, 32, 32, 3] float in [0, 1] (see team_evaluate.extract)
        if x.shape[-1] == 3:
            x = x.permute(0, 3, 1, 2).contiguous()
        return model(_normalize(x.to(device), how))

    return encode_fn, info
