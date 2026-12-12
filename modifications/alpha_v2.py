"""Bounded, learnable quality weighting (alpha) + training-time degradations.
Put this file in ~/PETALface (next to train_iqa.py). It does not change any author file.

Original rule (authors):  alpha = 0.5 + (q - tau)         -> not bounded, tau chosen by hand
Our rule:                 alpha = sigmoid(a * (q - tau))  -> always in (0, 1), a and tau are learned
Initial a=4 gives the same slope as the original rule at q = tau.
"""
import os
import atexit
import json
import random

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms.functional as TF


class QualityAlpha(nn.Module):
    def __init__(self, a=4.0, tau=0.5, learnable=True):
        super().__init__()
        self.a = nn.Parameter(torch.tensor(float(a)), requires_grad=learnable)
        self.tau = nn.Parameter(torch.tensor(float(tau)), requires_grad=learnable)

    def forward(self, q):
        q = q.float().view(-1)
        return torch.sigmoid(self.a * (q - self.tau)).unsqueeze(1)


def degrade_batch(img, p_noise=0.3, p_blur=0.3, p_jpeg=0.2,
                  sigma_max=25.0, blur_max=3.0, jpeg_q=(30, 90)):
    """img: (B,3,H,W), normalized to [-1,1] (x*0.5+0.5 -> [0,1]).
    Adds random Gaussian noise, Gaussian blur and JPEG compression (each with its own probability)."""
    x = img.float() * 0.5 + 0.5
    B, _, H, W = x.shape
    dev = x.device
    # 1) Gaussian noise (sigma in 0..sigma_max on the 0-255 scale)
    m = (torch.rand(B, 1, 1, 1, device=dev) < p_noise).float()
    s = torch.rand(B, 1, 1, 1, device=dev) * sigma_max / 255.0
    x = x + m * s * torch.randn_like(x)
    # 2) Gaussian blur (sigma in 0.5..blur_max)
    for i in range(B):
        if torch.rand(()).item() < p_blur:
            sig = 0.5 + torch.rand(()).item() * (blur_max - 0.5)
            k = 2 * int(torch.ceil(torch.tensor(2.0 * sig)).item()) + 1
            k = min(k, 2 * (min(H, W) // 2) - 1)
            x[i] = TF.gaussian_blur(x[i:i + 1], [k, k], [sig, sig])[0]
    # 3) JPEG compression
    for i in range(B):
        if torch.rand(()).item() < p_jpeg:
            q = int(random.uniform(*jpeg_q))
            u8 = (x[i].clamp(0, 1) * 255).round().to(torch.uint8).cpu()
            dec = torchvision.io.decode_jpeg(torchvision.io.encode_jpeg(u8, quality=q))
            x[i] = dec.to(dev).float() / 255.0
    x = x.clamp(0, 1)
    return ((x - 0.5) / 0.5).to(img.dtype)


# ---------------- evaluation side ----------------
# The validation copies call generate_alpha(img, iqa, thresh) with the same signature as the authors' function.
#   ALPHA_V2_PARAMS = path to alpha_params.pt written by training
#   ALPHA_V2_FIXED  = e.g. 0.5 -> use constant alpha (ablation)
#   ALPHA_V2_STATS  = path of a .json file where quality/alpha statistics are saved at exit
_state = {"net": None, "n": 0, "q": [0.0, 0.0, 1e9, -1e9], "al": [0.0, 0.0, 1e9, -1e9], "hist": [0] * 10}


def _net():
    if _state["net"] is None:
        net = QualityAlpha(learnable=False)
        p = os.environ.get("ALPHA_V2_PARAMS")
        if p:
            net.load_state_dict(torch.load(p, map_location="cpu"))
        _state["net"] = net.cuda().eval()
    return _state["net"]


def _upd(acc, v):
    acc[0] += v.sum().item()
    acc[1] += (v ** 2).sum().item()
    acc[2] = min(acc[2], v.min().item())
    acc[3] = max(acc[3], v.max().item())


def generate_alpha(img, iqa, thresh):
    fixed = os.environ.get("ALPHA_V2_FIXED")
    with torch.no_grad():
        if fixed is not None:
            # constant alpha: the quality network is not needed (faster)
            alpha = torch.full((img.shape[0], 1), float(fixed), dtype=torch.float32, device=img.device)
            q = alpha.view(-1)
        else:
            q = iqa(img).view(-1).float()
            alpha = _net()(q)
        _state["n"] += q.numel()
        _upd(_state["q"], q)
        _upd(_state["al"], alpha.view(-1))
        h = torch.histc(alpha.view(-1).clamp(0, 1), bins=10, min=0, max=1).long().tolist()
        _state["hist"] = [a + b for a, b in zip(_state["hist"], h)]
    return alpha


def _dump():
    path = os.environ.get("ALPHA_V2_STATS")
    n = _state["n"]
    if not path or n == 0:
        return
    def pack(a):
        mean = a[0] / n
        return {"mean": mean, "std": max(a[1] / n - mean ** 2, 0) ** 0.5, "min": a[2], "max": a[3]}
    with open(path, "w") as f:
        json.dump({"n": n, "quality": pack(_state["q"]), "alpha": pack(_state["al"]),
                   "alpha_hist_10bins_0_to_1": _state["hist"]}, f, indent=1)


atexit.register(_dump)
