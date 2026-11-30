"""In-RAM Nutrition5k RGB-D cache (from sota/build_cache.py) and GPU-side augmentation."""
from __future__ import annotations

import math
import queue
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F

from nutrition5k.config import CACHE_DIR, IMAGENET_MEAN, IMAGENET_STD

MEAN = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
STD = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)


def hw(s: str):
    """Parse "HxW", e.g. "336x448" -> (336, 448)."""
    h, w = s.lower().split("x")
    return int(h), int(w)


class Data:
    def __init__(self, cache_size: str, height_kind: str = "height"):
        """height_kind: "height" (sensor) or "height_pred" (predicted from RGB)."""
        meta = np.load(CACHE_DIR / "meta.npz")
        self.ids = meta["dish_ids"]
        self.y = meta["targets"].astype(np.float32)
        self.split = meta["split"]
        self.ingr = meta["ingr_mass"].astype(np.float32)
        self.density = meta["ingr_density"].astype(np.float32)
        self.rgb = np.load(CACHE_DIR / f"rgb_{cache_size}.npy", mmap_mode="r")
        self.hgt = np.load(CACHE_DIR / f"{height_kind}_{cache_size}.npy", mmap_mode="r")
        # pull into RAM once (3 GB) - way faster than mmap random access
        t = time.time()
        self.rgb = np.ascontiguousarray(self.rgb)
        self.hgt = np.ascontiguousarray(self.hgt)
        print(f"cache loaded in {time.time() - t:.1f}s: {len(self.ids)} dishes")

    def batch(self, idx: np.ndarray):
        idx = np.sort(idx)
        rgb = torch.from_numpy(self.rgb[idx]).pin_memory()
        hgt = torch.from_numpy(self.hgt[idx]).pin_memory()
        y = torch.from_numpy(self.y[idx]).pin_memory()
        g = torch.from_numpy(self.ingr[idx]).pin_memory()
        return rgb, hgt, y, g, idx


def prefetch(data: Data, batches, depth: int = 3):
    """Background thread that slices + pins batches while the GPU works."""
    q: queue.Queue = queue.Queue(depth)

    def worker():
        for b in batches:
            q.put(data.batch(b))
        q.put(None)

    threading.Thread(target=worker, daemon=True).start()
    while (item := q.get()) is not None:
        yield item


def to_gpu(rgb_u8, hgt_f16, dev):
    rgb = rgb_u8.to(dev, non_blocking=True).permute(0, 3, 1, 2).float().div_(255)
    h = hgt_f16.to(dev, non_blocking=True).float().unsqueeze(1)
    valid = torch.isfinite(h).float()
    h = torch.nan_to_num(h, nan=0.0)
    return rgb, h, valid


def gpu_augment(rgb, h, valid, out_hw, train: bool, flip: tuple[bool, bool] = (False, False),
                height_jitter: float = 0.2):
    """Crop to out_hw with random translation/rotation/flips (train) or center crop (eval).

    No scale jitter on purpose: the camera is fixed, apparent size == portion size.
    """
    b, _, H, W = rgb.shape
    oh, ow = out_hw
    dev = rgb.device
    sx, sy = ow / W, oh / H
    if train:
        ang = (torch.rand(b, device=dev) * 2 - 1) * math.radians(12)
        tx = (torch.rand(b, device=dev) * 2 - 1) * (1 - sx)
        ty = (torch.rand(b, device=dev) * 2 - 1) * (1 - sy)
        fx = torch.where(torch.rand(b, device=dev) < 0.5, -1.0, 1.0)
        fy = torch.where(torch.rand(b, device=dev) < 0.5, -1.0, 1.0)
    else:
        ang = torch.zeros(b, device=dev)
        tx = ty = torch.zeros(b, device=dev)
        fx = torch.full((b,), -1.0 if flip[0] else 1.0, device=dev)
        fy = torch.full((b,), -1.0 if flip[1] else 1.0, device=dev)
    cos, sin = torch.cos(ang), torch.sin(ang)
    # rotation in pixel space (aspect-correct), expressed in normalised coords
    ar = W / H
    theta = torch.zeros(b, 2, 3, device=dev)
    theta[:, 0, 0] = cos * sx * fx
    theta[:, 0, 1] = -sin * sy / ar * fy
    theta[:, 1, 0] = sin * sx * ar * fx
    theta[:, 1, 1] = cos * sy * fy
    theta[:, 0, 2] = tx
    theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, (b, 1, oh, ow), align_corners=False)
    rgb = F.grid_sample(rgb, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    hv = F.grid_sample(torch.cat([h * valid, valid], 1), grid, mode="bilinear",
                       padding_mode="zeros", align_corners=False)
    valid = (hv[:, 1:] > 0.5).float()
    h = hv[:, :1] / hv[:, 1:].clamp(min=1e-6) * valid

    if train:  # photometric jitter
        br = 1 + (torch.rand(b, 1, 1, 1, device=dev) * 2 - 1) * 0.2
        co = 1 + (torch.rand(b, 1, 1, 1, device=dev) * 2 - 1) * 0.2
        sa = 1 + (torch.rand(b, 1, 1, 1, device=dev) * 2 - 1) * 0.2
        rgb = rgb * br
        m = rgb.mean((1, 2, 3), keepdim=True)
        rgb = (rgb - m) * co + m
        g = rgb.mean(1, keepdim=True)
        rgb = ((rgb - g) * sa + g).clamp(0, 1)
        h = h + torch.randn(b, 1, 1, 1, device=dev) * height_jitter * valid  # table-level jitter (cm)
    rgb = (rgb - MEAN.to(dev)) / STD.to(dev)
    return rgb, h, valid
