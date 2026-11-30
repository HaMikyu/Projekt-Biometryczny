"""Predict the overhead height map (cm above the table) from RGB alone.

Trains DINOv3 ViT + a light multi-level conv decoder on the Nutrition5k sensor depth and
writes data/nutrition5k/cache/height_pred_{H}x{W}.npy in the same layout as height_*.npy, so

    python sota/train.py --depth-source pred

can be compared with real depth (default) and with RGB only (--no-depth).

Train dishes get out-of-fold predictions (from a model that never saw that dish), otherwise
the nutrition model would learn on unrealistically good depth. Val/test predictions come
from a model trained on the whole train split.

    python sota/depth_from_rgb.py                 # 4 folds + full model, ViT-B
    python sota/depth_from_rgb.py --limit-steps 3 --epochs 1 --folds 2   # smoke test
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nutrition5k import gpu  # noqa: E402
from nutrition5k.config import CACHE_DIR, RUNS_DIR  # noqa: E402
from sota.data import Data, gpu_augment, hw, prefetch, to_gpu  # noqa: E402
from sota.model import param_groups  # noqa: E402


class DepthNet(nn.Module):
    """ViT features from 4 depths -> 1x1 proj -> fuse -> 2x(up + conv) -> height in cm."""

    def __init__(self, backbone: str, pretrained: bool = True, dec: int = 128, drop_path: float = 0.1):
        super().__init__()
        self.vit = timm.create_model(backbone, pretrained=pretrained, num_classes=0,
                                     dynamic_img_size=True, drop_path_rate=drop_path)
        dim = self.vit.num_features
        self.proj = nn.ModuleList([nn.Conv2d(dim, dec, 1) for _ in range(4)])
        self.fuse = nn.Sequential(nn.Conv2d(4 * dec, dec, 3, padding=1), nn.GELU())
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(dec, dec // 2, 3, padding=1), nn.GELU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(dec // 2, dec // 4, 3, padding=1), nn.GELU(),
            nn.Conv2d(dec // 4, 1, 3, padding=1),
        )

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        feats = self.vit.forward_intermediates(rgb, indices=4, output_fmt="NCHW", intermediates_only=True)
        x = self.fuse(torch.cat([p(f) for p, f in zip(self.proj, feats)], 1))
        x = self.up(x).float() * 5.0  # heights are a few cm
        return F.interpolate(x, size=rgb.shape[-2:], mode="bilinear", align_corners=False)


def masked_l1(pred, h, valid):
    return ((pred - h).abs() * valid).sum() / valid.sum().clamp(min=1)


def train_one(data: Data, idx: np.ndarray, args, dev, tag: str) -> DepthNet:
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = DepthNet(args.backbone).to(dev)
    opt = torch.optim.AdamW(param_groups(model, args.lr, args.head_lr, args.weight_decay, args.layer_decay),
                            fused=True)
    steps_per_epoch = len(idx) // args.batch_size
    if args.limit_steps:
        steps_per_epoch = min(steps_per_epoch, args.limit_steps)
    total, warm, step = steps_per_epoch * args.epochs, steps_per_epoch, 0
    out_hw = hw(args.input_size)
    for epoch in range(args.epochs):
        model.train()
        t0, run = time.time(), 0.0
        batches = rng.permutation(idx)[: steps_per_epoch * args.batch_size].reshape(steps_per_epoch, -1)
        for rgb_u8, h16, _, _, _ in prefetch(data, batches):
            scale = step / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(total - warm, 1)))
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * scale
            rgb, h, v = to_gpu(rgb_u8, h16, dev)
            rgb, h, v = gpu_augment(rgb, h, v, out_hw, train=True, height_jitter=0.0)
            opt.zero_grad(set_to_none=True)
            micro = args.batch_size // args.accum
            for c in range(args.accum):  # gradient accumulation keeps VRAM under the limit
                sl = slice(c * micro, (c + 1) * micro)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred = model(rgb[sl])
                loss = masked_l1(pred, h[sl], v[sl]) / args.accum
                loss.backward()
                run += loss.item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
        print(f"[{tag}] ep {epoch:2d}  L1 {run / steps_per_epoch:.3f} cm  {time.time() - t0:.0f}s", flush=True)
    return model.eval()


@torch.no_grad()
def predict(model: DepthNet, data: Data, idx: np.ndarray, dev) -> tuple[np.ndarray, np.ndarray]:
    """Full-frame height maps [N, H, W] (float16) with horizontal-flip TTA, plus the sorted idx."""
    full_hw = data.rgb.shape[1:3]
    out, order = [], []
    for rgb_u8, h16, _, _, bidx in prefetch(data, [idx[i:i + 16] for i in range(0, len(idx), 16)]):
        rgb, h, v = to_gpu(rgb_u8, h16, dev)
        rgb, _, _ = gpu_augment(rgb, h, v, full_hw, train=False)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = model(rgb) + model(rgb.flip(3)).flip(3)
        out.append((p / 2)[:, 0].half().cpu().numpy())
        order.append(bidx)
        gpu.tick()
    return np.concatenate(out), np.concatenate(order)


def depth_metrics(pred: np.ndarray, real: np.ndarray) -> dict:
    """Pixel MAE (all valid / food pixels) and how well per-dish volume is preserved."""
    s_all = n_all = s_food = n_food = 0.0
    vol_r, vol_p = [], []
    for p, r in zip(pred, real):  # per dish: the whole split as float32 would need several GB
        p, r = p.astype(np.float32), r.astype(np.float32)
        valid = np.isfinite(r)
        r = np.nan_to_num(r)
        food = valid & (r > 1.0)
        err = np.abs(p - r)
        s_all, n_all = s_all + err[valid].sum(), n_all + valid.sum()
        s_food, n_food = s_food + err[food].sum(), n_food + food.sum()
        vol_r.append(r.clip(0).sum())
        vol_p.append((p * valid).clip(0).sum())
    vol_r, vol_p = np.array(vol_r), np.array(vol_p)
    return {
        "mae_cm_all": float(s_all / n_all),
        "mae_cm_food": float(s_food / max(n_food, 1)),
        "volume_corr": float(np.corrcoef(vol_r, vol_p)[0, 1]),
        "volume_rel_err": float(np.mean(np.abs(vol_p - vol_r) / np.maximum(vol_r, 1e-6))),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backbone", default="vit_base_patch16_dinov3.lvd1689m")
    p.add_argument("--cache-size", default="384x512")
    p.add_argument("--input-size", default="336x448")
    p.add_argument("--folds", type=int, default=4, help="out-of-fold models for the train split")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=16, help="effective batch (per optimizer step)")
    p.add_argument("--accum", type=int, default=2, help="micro-batches per step (VRAM limit, docs/gpu.md)")
    p.add_argument("--lr", type=float, default=1e-4, help="LR of the last ViT block")
    p.add_argument("--head-lr", type=float, default=1e-3)
    p.add_argument("--layer-decay", type=float, default=0.8)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit-steps", type=int, default=0)
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda")

    data = Data(args.cache_size)
    tr = np.where(data.split == 0)[0]
    rest = np.where(data.split != 0)[0]  # val + test
    pred = np.full(data.hgt.shape, np.nan, np.float16)

    folds = np.array_split(np.random.default_rng(args.seed).permutation(tr), args.folds)
    for k, held in enumerate(folds):
        model = train_one(data, np.setdiff1d(tr, held), args, dev, f"fold {k + 1}/{args.folds}")
        p_k, order = predict(model, data, held, dev)
        pred[order] = p_k
        del model
        torch.cuda.empty_cache()

    model = train_one(data, tr, args, dev, "full")
    p_r, order = predict(model, data, rest, dev)
    pred[order] = p_r
    assert np.isfinite(pred).all()

    out = CACHE_DIR / f"height_pred_{args.cache_size}.npy"
    np.save(out, pred)
    report = {"args": vars(args)}
    for name, s in (("train_oof", 0), ("val", 1), ("test", 2)):
        i = np.where(data.split == s)[0]
        report[name] = depth_metrics(pred[i], data.hgt[i])
        print(f"{name:>9}: " + "  ".join(f"{k} {v:.3f}" for k, v in report[name].items()))
    run_dir = RUNS_DIR / "depth_from_rgb"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    torch.save({"model": model.state_dict(), "args": vars(args)}, run_dir / "full.pt")
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
