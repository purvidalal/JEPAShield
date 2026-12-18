"""SimCLR augmentations for CIFAR-10, done on the GPU, per sample, and DIFFERENTIABLE w.r.t. the input image.

Why custom instead of torchvision transforms:
  1. Speed: the L4 VM has 4 vCPUs; CPU augmentation would starve the GPU.
  2. The noise loop needs d(SimCLR loss)/d(image) *through* the augmentations (expectation over transforms),
     which torchvision's PIL pipeline cannot give.

Pipeline (SimCLR CIFAR recipe): RandomResizedCrop(32, scale=(0.08,1)) -> HorizontalFlip(0.5)
  -> ColorJitter(0.4,0.4,0.4,0.1) with p=0.8 -> Grayscale p=0.2.  (No blur for 32x32, as in the SimCLR paper.)
"""
import math
import torch
import torch.nn.functional as F

_GRAY = torch.tensor([0.299, 0.587, 0.114])


def _gray(x):
    return (x * _GRAY.to(x).view(1, 3, 1, 1)).sum(1, keepdim=True)


def random_resized_crop_flip(x, scale=(0.08, 1.0), ratio=(3 / 4, 4 / 3), out_size=32):
    B = x.shape[0]
    dev = x.device
    area = torch.empty(B, device=dev).uniform_(*scale)
    logr = torch.empty(B, device=dev).uniform_(math.log(ratio[0]), math.log(ratio[1]))
    r = torch.exp(logr)
    w = torch.sqrt(area * r).clamp(max=1.0)  # crop width as a fraction of the image
    h = torch.sqrt(area / r).clamp(max=1.0)
    cx = (torch.rand(B, device=dev) * 2 - 1) * (1 - w)  # crop centre in [-1,1] coords, crop stays inside image
    cy = (torch.rand(B, device=dev) * 2 - 1) * (1 - h)
    flip = torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0)
    theta = torch.zeros(B, 2, 3, device=dev, dtype=x.dtype)
    theta[:, 0, 0] = w * flip
    theta[:, 0, 2] = cx
    theta[:, 1, 1] = h
    theta[:, 1, 2] = cy
    grid = F.affine_grid(theta, (B, 3, out_size, out_size), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)


def _rgb_to_yiq(x):
    m = torch.tensor([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]], device=x.device, dtype=x.dtype)
    return torch.einsum("ij,bjhw->bihw", m, x)


def _yiq_to_rgb(x):
    m = torch.tensor([[1.0, 0.956, 0.621], [1.0, -0.272, -0.647], [1.0, -1.106, 1.703]], device=x.device, dtype=x.dtype)
    return torch.einsum("ij,bjhw->bihw", m, x)


def color_jitter(x, b=0.4, c=0.4, s=0.4, h=0.1, p=0.8):
    B = x.shape[0]
    dev = x.device
    apply = (torch.rand(B, 1, 1, 1, device=dev) < p).to(x.dtype)

    def u(lo, hi):
        return torch.empty(B, 1, 1, 1, device=dev, dtype=x.dtype).uniform_(lo, hi)

    y = x * u(1 - b, 1 + b)  # brightness
    m = _gray(y).mean(dim=(2, 3), keepdim=True)
    y = ((y - m) * u(1 - c, 1 + c) + m).clamp(0, 1)  # contrast
    g = _gray(y)
    y = ((y - g) * u(1 - s, 1 + s) + g).clamp(0, 1)  # saturation
    ang = u(-h, h).view(B) * 2 * math.pi  # hue: rotate chroma plane in YIQ space
    yiq = _rgb_to_yiq(y)
    cos, sin = torch.cos(ang).view(B, 1, 1), torch.sin(ang).view(B, 1, 1)
    i2 = cos * yiq[:, 1] - sin * yiq[:, 2]
    q2 = sin * yiq[:, 1] + cos * yiq[:, 2]
    y = _yiq_to_rgb(torch.stack([yiq[:, 0], i2, q2], 1)).clamp(0, 1)
    return apply * y + (1 - apply) * x


def random_grayscale(x, p=0.2):
    apply = (torch.rand(x.shape[0], 1, 1, 1, device=x.device) < p).to(x.dtype)
    return apply * _gray(x).expand_as(x) + (1 - apply) * x


def simclr_augment(x):
    """x: float (B,3,32,32) in [0,1]. Returns one random view per image (call twice for two views)."""
    x = random_resized_crop_flip(x)
    x = color_jitter(x)
    x = random_grayscale(x)
    return x
