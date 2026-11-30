"""Frozen DINOv3 + depth encoder + MLP / CNN / Transformer head: RGB-D -> fat, carb, protein."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import lightning as L  # noqa: E402

from baseline.common import backbone_kwargs, common_parser, config_name, fit_and_export  # noqa: E402
from baseline.heads import HEADS  # noqa: E402
from baseline.macros_model import MacrosLitModule, infer_num_classes  # noqa: E402
from nutrition5k.rgbd_macros_datamodule import Nutrition5kRgbDepthMacrosDataModule  # noqa: E402


def parse_args():
    p = common_parser(max_epochs=30)
    p.add_argument("--head", type=str, choices=sorted(HEADS), default="mlp")
    p.add_argument("--task", type=str, choices=["regression", "classification"], default="regression")
    p.add_argument("--bin-size", type=float, default=10.0)
    return p.parse_args()


def main():
    args = parse_args()
    L.seed_everything(args.seed, workers=True)

    dm = Nutrition5kRgbDepthMacrosDataModule(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        image_size=args.image_size,
        predict_mass=False,
    )
    dm.setup("fit")
    num_classes = infer_num_classes(dm.macro_max(), args.bin_size)
    print(f"num_classes={num_classes}")

    model = MacrosLitModule(
        head=args.head,
        task=args.task,
        bin_size=args.bin_size,
        num_classes=num_classes,
        num_outputs=3,
        **backbone_kwargs(args),
    )
    name = config_name(
        "macros",
        head=args.head,
        task=args.task,
        bin=int(args.bin_size) if args.task == "classification" else "na",
    )
    fit_and_export(model, dm, args, name, patience=7)


if __name__ == "__main__":
    main()
