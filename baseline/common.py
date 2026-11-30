"""Shared paths, CLI arguments and the fit -> test -> export routine of the baseline scripts."""
from __future__ import annotations

import argparse
from pathlib import Path

from nutrition5k.config import RUNS_DIR

BASELINE_DIR = Path(__file__).resolve().parent
BEST_DIR = BASELINE_DIR / "best"


def config_name(prefix: str, **parts: object) -> str:
    """config_name("macros", head="mlp") -> "macros_head-mlp" (run dir / exported weights name)."""
    return "_".join([prefix, *(f"{k}-{v}" for k, v in parts.items())])


def common_parser(max_epochs: int) -> argparse.ArgumentParser:
    from baseline.dinov3_backbone import DEFAULT_MODEL_NAME

    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, default=None)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--max-epochs", type=int, default=max_epochs)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--accelerator", type=str, default="auto")
    p.add_argument("--devices", type=str, default="auto")
    p.add_argument("--precision", type=str, default="32-true")
    p.add_argument("--dino-model-id", type=str, default=DEFAULT_MODEL_NAME)
    p.add_argument("--dino-local-dir", type=str, default=None)
    p.add_argument("--seed", type=int, default=42)
    return p


def backbone_kwargs(args) -> dict:
    from baseline.dinov3_backbone import resolve_local_dino_dir

    return {
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "dino_model_id": args.dino_model_id,
        "dino_local_dir": resolve_local_dino_dir(args.dino_local_dir),
    }


def fit_and_export(model, dm, args, name: str, patience: int):
    """Train with early stopping on val_mae, test the best checkpoint, export its head weights."""
    import lightning as L
    from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint

    from baseline.export_best import export_best_weights

    run_dir = RUNS_DIR / name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_cb = ModelCheckpoint(
        dirpath=str(run_dir / "checkpoints"),
        filename="best",
        monitor="val_mae",
        mode="min",
        save_top_k=1,
        save_weights_only=True,
    )
    trainer = L.Trainer(
        default_root_dir=str(run_dir),
        max_epochs=args.max_epochs,
        accelerator=args.accelerator,
        devices=args.devices,
        precision=args.precision,
        callbacks=[ckpt_cb, EarlyStopping(monitor="val_mae", mode="min", patience=patience)],
        log_every_n_steps=10,
    )
    trainer.fit(model, datamodule=dm)
    trainer.test(model, datamodule=dm, ckpt_path="best")

    if ckpt_cb.best_model_path:
        out = export_best_weights(ckpt_cb.best_model_path, BEST_DIR / f"{name}.pt")
        print(f"config={name}")
        print(f"best_ckpt={ckpt_cb.best_model_path}")
        print(f"exported={out}")
        print(f"best_val_mae={ckpt_cb.best_model_score}")
