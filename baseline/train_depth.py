"""Frozen DINOv3 + CNN decoder: RGB -> depth map."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import lightning as L  # noqa: E402

from baseline.common import backbone_kwargs, common_parser, config_name, fit_and_export  # noqa: E402
from baseline.depth_model import DepthLitModule  # noqa: E402
from nutrition5k.depth_datamodule import Nutrition5kDepthDataModule  # noqa: E402


def main():
    args = common_parser(max_epochs=20).parse_args()
    L.seed_everything(args.seed, workers=True)

    dm = Nutrition5kDepthDataModule(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        image_size=args.image_size,
    )
    model = DepthLitModule(**backbone_kwargs(args))
    fit_and_export(model, dm, args, config_name("depth", head="cnn_decoder"), patience=5)


if __name__ == "__main__":
    main()
